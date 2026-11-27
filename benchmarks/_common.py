# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Shared Benchmark Utilities

"""Shared model loading, prediction, and metrics for NLI benchmarks."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger("DirectorAI.Benchmark")

CACHE_DIR = Path(__file__).parent / ".cache"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_ENV = "DIRECTOR_BENCHMARK_RESULTS_DIR"
COMMIT_REVISION = re.compile(r"[0-9a-f]{40}")
"""A full Git commit id: the only revision at which repository code may run."""
"""Environment variable naming another directory for saved benchmark results."""
LABEL_NAMES = ["entailment", "neutral", "contradiction"]

# Sentence splitting for passage-level grounding. The whole-document premise
# truncates long contexts and dilutes the contradiction signal; splitting the
# document into sentence passages and scoring the claim against the most
# relevant ones mirrors the production halt, which scores a claim against each
# retrieved fact and takes the strongest contradiction.
# "no"/"fig"/"al" are deliberately excluded: "No." commonly starts a sentence
# and merging it with the next sentence loses a passage boundary.
_ABBREV_RE = re.compile(
    r"\b(mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|inc|ltd|co|u\.s|u\.k|e\.g|i\.e)\.",
    re.IGNORECASE,
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def split_passages(text: str, *, min_words: int = 3) -> list[str]:
    """Split *text* into sentence passages, preferring the Rust splitter.

    Uses ``backfire_kernel.rust_split_sentences`` when the compiled kernel is
    importable, otherwise an abbreviation- and decimal-aware regex fallback so
    the benchmark runs with or without the Rust extension built. Passages with
    fewer than *min_words* words are dropped — too short to ground a claim.
    """
    try:
        from backfire_kernel import rust_split_sentences

        sents = [s.strip() for s in rust_split_sentences(text) if s.strip()]
    except ImportError:
        protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\x00"), text)
        protected = re.sub(
            r"(\d)\.(\d)", lambda m: m.group(1) + "\x00" + m.group(2), protected
        )
        sents = [
            s.replace("\x00", ".").strip()
            for s in _SENT_SPLIT.split(protected)
            if s.strip()
        ]
    return [s for s in sents if len(s.split()) >= min_words]


def _lexical_tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


def select_relevant_passages(
    doc: str, claim: str, *, top_k: int = 5, min_words: int = 3
) -> list[str]:
    """Return the *top_k* document passages most lexically relevant to *claim*.

    Ranks sentence passages by token-overlap count with the claim — a cheap,
    deterministic stand-in for the production retriever's top-k facts — so the
    contradiction scorer sees focused grounding instead of a truncated whole
    document. Returns every passage when there are *top_k* or fewer.
    """
    passages = split_passages(doc, min_words=min_words)
    if len(passages) <= top_k:
        return passages
    claim_tokens = _lexical_tokens(claim)
    ranked = sorted(
        passages, key=lambda p: len(_lexical_tokens(p) & claim_tokens), reverse=True
    )
    return ranked[:top_k]


def _ratio(numerator: int, denominator: int) -> float:
    """Return ``numerator / denominator``, or 0.0 when the denominator is 0."""
    return numerator / denominator if denominator else 0.0


@dataclass
class NLIMetrics:
    """3-class NLI classification metrics."""

    y_true: list[int] = field(default_factory=list, repr=False)
    y_pred: list[int] = field(default_factory=list, repr=False)
    inference_times: list[float] = field(default_factory=list, repr=False)

    @property
    def total(self) -> int:
        return len(self.y_true)

    @property
    def accuracy(self) -> float:
        if not self.y_true:
            return 0.0
        return sum(
            t == p for t, p in zip(self.y_true, self.y_pred, strict=False)
        ) / len(self.y_true)

    def _counts(self) -> tuple[list[int], list[int], list[int]]:
        """Return per-class true positives, false positives and false negatives.

        Classes are the labels 0, 1 and 2, as scikit-learn counts them with
        ``labels=[0, 1, 2]``: a prediction outside them (such as -1) is a false
        negative for its true class and a false positive for none.

        Returns
        -------
        tuple[list[int], list[int], list[int]]
            ``(tp, fp, fn)``, each indexed by class.

        Raises
        ------
        ValueError
            If there are no predictions, or ``y_true`` and ``y_pred`` differ in
            length, as scikit-learn refused both.
        """
        if not self.y_true and not self.y_pred:
            raise ValueError("no predictions to score")
        tp, fp, fn = [0, 0, 0], [0, 0, 0], [0, 0, 0]
        for true, pred in zip(self.y_true, self.y_pred, strict=True):
            for label in range(len(LABEL_NAMES)):
                if pred == label and true == label:
                    tp[label] += 1
                elif pred == label:
                    fp[label] += 1
                elif true == label:
                    fn[label] += 1
        return tp, fp, fn

    def f1_per_class(self) -> dict[str, float]:
        """Return each class's F1, ``2tp / (2tp + fp + fn)``; 0.0 when undefined."""
        tp, fp, fn = self._counts()
        return {
            name: _ratio(2 * tp[i], 2 * tp[i] + fp[i] + fn[i])
            for i, name in enumerate(LABEL_NAMES)
        }

    def macro_f1(self) -> float:
        """Return the mean of the three classes' F1."""
        f1s = self.f1_per_class()
        return sum(f1s.values()) / len(f1s)

    def precision_recall_per_class(self) -> dict[str, dict[str, float]]:
        """Return each class's precision and recall; 0.0 when undefined."""
        tp, fp, fn = self._counts()
        return {
            name: {
                "precision": _ratio(tp[i], tp[i] + fp[i]),
                "recall": _ratio(tp[i], tp[i] + fn[i]),
            }
            for i, name in enumerate(LABEL_NAMES)
        }

    @property
    def avg_latency_ms(self) -> float:
        if not self.inference_times:
            return 0.0
        return float(np.mean(self.inference_times)) * 1000

    @property
    def p95_latency_ms(self) -> float:
        if not self.inference_times:
            return 0.0
        return float(np.percentile(self.inference_times, 95)) * 1000

    def to_dict(self) -> dict[str, object]:
        """Return the metrics as JSON-safe data."""
        per_class = self.f1_per_class()
        pr = self.precision_recall_per_class()
        return {
            "total": self.total,
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1(), 4),
            "per_class": {
                name: {
                    "f1": round(per_class[name], 4),
                    "precision": round(pr[name]["precision"], 4),
                    "recall": round(pr[name]["recall"], 4),
                }
                for name in LABEL_NAMES
            },
            "latency_ms_avg": round(self.avg_latency_ms, 2),
            "latency_ms_p95": round(self.p95_latency_ms, 2),
        }


class NLIPredictor:
    """Direct 3-class NLI predictor wrapping a HuggingFace model.

    Unlike NLIScorer (which maps to a [0,1] divergence float), this
    returns raw class predictions for standard NLI benchmark evaluation.
    """

    def __init__(self, model_name: str | None = None, max_length: int = 512):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name or os.environ.get(
            "DIRECTOR_NLI_MODEL",
            "yaxili96/FactCG-DeBERTa-v3-Large",
        )
        logger.info("Loading NLI model: %s", self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.eval()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.max_length = max_length
        logger.info("Model loaded on %s", self.device)

    def predict(self, premise: str, hypothesis: str) -> int:
        """Return predicted label: 0=entailment, 1=neutral, 2=contradiction."""
        import torch

        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        return int(logits.argmax(dim=1).item())

    def predict_with_probs(
        self,
        premise: str,
        hypothesis: str,
    ) -> tuple[int, np.ndarray]:
        """Return (predicted_label, probability_array[3])."""
        import torch

        inputs = self.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return int(logits.argmax(dim=1).item()), probs


def print_nli_metrics(metrics: NLIMetrics, benchmark_name: str) -> None:
    print(f"\n{'=' * 65}")
    print(f"  {benchmark_name}")
    print(f"{'=' * 65}")
    print(f"  Samples:    {metrics.total}")
    print(f"  Accuracy:   {metrics.accuracy:.1%}")
    print(f"  Macro F1:   {metrics.macro_f1():.4f}")
    per_class = metrics.f1_per_class()
    pr = metrics.precision_recall_per_class()
    for name in LABEL_NAMES:
        p, r = pr[name]["precision"], pr[name]["recall"]
        print(f"    {name:15s}  F1={per_class[name]:.4f}  P={p:.4f}  R={r:.4f}")
    if metrics.inference_times:
        print(
            f"  Latency:    {metrics.avg_latency_ms:.1f} ms avg, {metrics.p95_latency_ms:.1f} ms p95",
        )
    print(f"{'=' * 65}")


def results_dir() -> Path:
    """Return the directory results are saved in.

    That is ``DIRECTOR_BENCHMARK_RESULTS_DIR`` when it is set and not empty, so
    a test or a sandboxed run keeps its output out of the source tree, and
    ``benchmarks/results`` otherwise.
    """
    override = os.environ.get(RESULTS_ENV)
    return Path(override) if override else RESULTS_DIR


def save_results(data: Mapping[str, object], filename: str) -> Path:
    """Write ``data`` as JSON in :func:`results_dir` and return the path."""
    directory = results_dir()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    # Trailing newline so committed artefacts satisfy the end-of-file-fixer
    # pre-commit hook (json.dumps emits none, which failed CI on the RAGTruth
    # artefact 2026-07-18).
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"\nResults saved to {path}")
    return path


def remote_code_revision(model_id: str, revision: str | None = None) -> str | None:
    """Return the commit a model load that runs repository code must use.

    Loading with ``trust_remote_code=True`` runs Python from the model
    repository, and a branch or tag can move to other code. Such a load is
    therefore allowed only at a full commit id: ``revision`` when given, else
    the pin of ``model_id`` in the package's model revision registry.

    Parameters
    ----------
    model_id : str
        A Hugging Face repository id, or a local path.
    revision : str or None
        The commit the caller asks for, or None to use the registry's pin.

    Returns
    -------
    str or None
        The commit id, or None for a local path, whose code is the caller's
        own files.

    Raises
    ------
    ValueError
        If a remote id has no pin and no revision was given, or the revision
        is not a full lowercase commit id.
    """
    from director_ai.core.model_revisions import resolve_model_revision

    resolved = resolve_model_revision(model_id, revision)
    if resolved is not None and not COMMIT_REVISION.fullmatch(resolved):
        raise ValueError(
            f"remote code of {model_id!r} runs only at a full commit id, "
            f"not at {resolved!r}"
        )
    return resolved


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add the optional positional ``max_samples`` and ``--model`` to ``parser``."""
    parser.add_argument(
        "max_samples",
        nargs="?",
        type=int,
        default=None,
        help="Limit evaluation samples (default: all)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HuggingFace model ID or local path",
    )
