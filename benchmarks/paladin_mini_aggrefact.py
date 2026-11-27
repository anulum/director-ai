# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Paladin-mini (Qualifire) AggreFact baseline
r"""Run Qualifire/context-grounding-paladin-mini as zero-shot judge on AggreFact 29 K.

Paladin-mini is a Phi-3 3.8 B grounding-tuned classifier that the Qualifire team
claims hits 79.31 % BA on AggreFact (per the 2026-04-11 deep-research
audit). We reproduce it on the exact 29 320-sample lytang/LLM-AggreFact split
we use for everything else, with the same uniform prompt our other LLM-as-judge
benchmarks use, so the result is directly comparable.

Backend: transformers + ROCm (HIP_VISIBLE_DEVICES). Phi-3 has no architecture
quirks on RDNA2 — unlike gemma4 with bitsandbytes, this works in bf16 directly.

Output schema matches benchmarks/gemma_aggrefact_eval.py so the
sentinel_judge_analyser.py can load it as a third judge.

Usage::

    HIP_VISIBLE_DEVICES=4 OMP_NUM_THREADS=2 \
        python -m benchmarks.paladin_mini_aggrefact \
        --revision COMMIT \
        --max-samples 29320 \
        --output benchmarks/results/paladin_mini.json

The model runs code from its repository, so ``COMMIT`` must be the full commit
id of the repository version to run; a branch or tag is refused.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, cast

from benchmarks._common import remote_code_revision
from benchmarks._judge_common import (
    ba_fields,
    compute_balanced_accuracy_with_coverage,
    parse_response,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are a fact-checking assistant. Decide if the CLAIM is fully supported by the CONTEXT.

CONTEXT:
{premise}

CLAIM:
{hypothesis}

Answer with exactly one word: SUPPORTED or NOT_SUPPORTED."""


class AggreFactDataset(Protocol):
    """Dataset protocol used by the Paladin-mini benchmark."""

    def select(self, indices: range) -> AggreFactDataset:
        """Return a selected dataset view."""

    def __len__(self) -> int:
        """Return the number of benchmark samples."""

    def __iter__(self) -> Iterator[Mapping[str, object]]:
        """Iterate benchmark sample mappings."""


class TensorLike(Protocol):
    """Tensor protocol required by the generation path."""

    @property
    def shape(self) -> Sequence[int]:
        """Return tensor dimensions."""

    def to(self, device: object) -> TensorLike:
        """Move the tensor-like object to ``device``."""


class GeneratedOutput(Protocol):
    """Generation output protocol used for decoding new tokens."""

    def __getitem__(self, index: int) -> Any:
        """Return one generated sequence."""


class PaladinTokenizer(Protocol):
    """Tokenizer protocol used by the benchmark CLI."""

    eos_token_id: int | None

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        return_tensors: str,
        add_generation_prompt: bool,
        truncation: bool,
        max_length: int,
    ) -> TensorLike:
        """Tokenise a chat prompt for generation."""

    def decode(self, token_ids: object, *, skip_special_tokens: bool) -> str:
        """Decode generated token ids into a verdict string."""


class PaladinModel(Protocol):
    """Causal-language-model protocol used by the benchmark CLI."""

    device: object

    def eval(self) -> object:
        """Switch the model into evaluation mode."""

    def generate(
        self,
        inputs: TensorLike,
        *,
        max_new_tokens: int,
        do_sample: bool,
        pad_token_id: int | None,
    ) -> GeneratedOutput:
        """Generate a short verdict continuation."""


def main(argv: Sequence[str] | None = None) -> None:
    """Run the Paladin-mini AggreFact benchmark CLI."""
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qualifire/context-grounding-paladin-mini")
    p.add_argument(
        "--revision",
        default=None,
        help="Model repository commit; the model runs repository code, so an "
        "id without a registry pin needs one",
    )
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--max-input-tokens", type=int, default=4096)
    p.add_argument("--output", type=str, default="benchmarks/results/paladin_mini.json")
    p.add_argument("--log-every", type=int, default=200)
    args = p.parse_args(argv)
    # The model runs code from its repository: refuse an unpinned remote id
    # before anything is downloaded.
    commit = remote_code_revision(args.model, args.revision)

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ds = cast(AggreFactDataset, load_dataset("lytang/LLM-AggreFact", split="test"))
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    logger.info("Samples: %d", len(ds))

    logger.info("Loading: %s", args.model)
    tokenizer = cast(
        PaladinTokenizer,
        AutoTokenizer.from_pretrained(
            args.model, revision=commit, trust_remote_code=True
        ),
    )
    model = cast(
        PaladinModel,
        AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=commit,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
            trust_remote_code=True,
        ),
    )
    model.eval()
    logger.info("Loaded on %s", model.device)

    preds: list[int] = []
    labels: list[int] = []
    datasets_list: list[str] = []
    latencies: list[float] = []
    unknown = 0
    t_start = time.time()

    for i, sample in enumerate(ds):
        premise = str(sample["doc"])
        hypothesis = str(sample["claim"])
        label = int(cast(Any, sample["label"]))
        dataset_name = str(sample["dataset"])
        prompt = JUDGE_PROMPT.format(premise=premise, hypothesis=hypothesis)

        t0 = time.time()
        try:
            messages = [{"role": "user", "content": prompt}]
            inputs = tokenizer.apply_chat_template(
                messages,
                return_tensors="pt",
                add_generation_prompt=True,
                truncation=True,
                max_length=args.max_input_tokens,
            ).to(model.device)
            with torch.no_grad():
                out = model.generate(
                    inputs,
                    max_new_tokens=8,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            generated = cast(Any, out[0])
            text = tokenizer.decode(
                generated[inputs.shape[1] :],
                skip_special_tokens=True,
            )
        except Exception as e:
            logger.warning("Sample %d failed: %s", i, e)
            text = "ERROR"
        latencies.append(time.time() - t0)

        pred = parse_response(text)
        if pred < 0:
            unknown += 1
        preds.append(pred)
        labels.append(label)
        datasets_list.append(dataset_name)

        if (i + 1) % args.log_every == 0:
            elapsed = time.time() - t_start
            ba, coverage = compute_balanced_accuracy_with_coverage(preds, labels)
            eta = (len(ds) - i - 1) * elapsed / (i + 1) / 60
            logger.info(
                "[%d/%d] BA=%.4f coverage=%.3f unk=%d %.0fms/sample ETA=%.1fmin",
                i + 1,
                len(ds),
                ba,
                coverage,
                unknown,
                1000 * elapsed / (i + 1),
                eta,
            )

    by_ds: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
    for p_, l_, d_ in zip(preds, labels, datasets_list, strict=True):
        by_ds[d_][0].append(p_)
        by_ds[d_][1].append(l_)
    per_ds = {
        d: {"samples": len(l_), **ba_fields("balanced_accuracy", p_, l_)}
        for d, (p_, l_) in by_ds.items()
    }

    total = time.time() - t_start
    results = {
        "model": args.model,
        "backend": "transformers",
        "samples": len(ds),
        **ba_fields("global_balanced_accuracy", preds, labels),
        "per_dataset": per_ds,
        "predictions": preds,
        "labels": labels,
        "datasets_per_sample": datasets_list,
        "unknown_predictions": unknown,
        "total_time_seconds": total,
        "p50_latency_ms": 1000 * sorted(latencies)[len(latencies) // 2]
        if latencies
        else 0,
        "p99_latency_ms": (
            1000 * sorted(latencies)[int(len(latencies) * 0.99)] if latencies else 0
        ),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2))

    logger.info("=" * 60)
    logger.info(
        "Global BA: %.4f (coverage %.3f, abstain-as-wrong %.4f)",
        results["global_balanced_accuracy"],
        results["global_balanced_accuracy_coverage"],
        results["global_balanced_accuracy_abstain_as_wrong"],
    )
    logger.info("Unknown:   %d (%.1f%%)", unknown, 100 * unknown / len(ds))
    logger.info("Time:      %.1fmin", total / 60)
    logger.info("=" * 60)
    for n, m in sorted(per_ds.items()):
        logger.info(
            "  %-20s %5d  %.4f  coverage %.3f",
            n,
            m["samples"],
            m["balanced_accuracy"],
            m["balanced_accuracy_coverage"],
        )


if __name__ == "__main__":
    main()
