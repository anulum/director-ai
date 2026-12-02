# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Distillation reproducibility real-surface tests
"""Real subprocess coverage for the Lite Scorer v2 distillation CLI."""

from __future__ import annotations

import hashlib
import json
import random
import runpy
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from tools.test_surface_policy_manifest import KNOWN_TEST_SURFACE_CLASSIFICATIONS

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT / "training" / "train_distillation.py"


def _run_training_cli(*argv: str) -> subprocess.CompletedProcess[str]:
    """Run the production distillation CLI with the provided arguments."""
    return subprocess.run(
        [sys.executable, str(TRAINER), *argv],
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_train_distillation_reproducibility_unit_guard_has_real_cli_companion() -> None:
    """The reproducibility unit guard should be backed by CLI coverage."""
    classification, category = KNOWN_TEST_SURFACE_CLASSIFICATIONS[
        "tests/test_train_distillation_reproducibility.py"
    ]

    assert classification == "unit-guard-with-companion"
    assert "tests/test_train_distillation_reproducibility_real_surface.py" in category


def test_train_distillation_cli_rejects_reproducibility_config_before_io(
    tmp_path: Path,
) -> None:
    """Invalid deterministic-run flags should fail before model or data writes."""
    output_dir = tmp_path / "student"

    result = _run_training_cli(
        "--teacher",
        "training/output/deberta-v3-base-hallucination",
        "--student",
        "microsoft/MiniLM-L6-H384-uncased",
        "--output-dir",
        str(output_dir),
        "--epochs",
        "0",
        "--alpha",
        "1.5",
        "--seed",
        "-1",
        "--eval-limit",
        "0",
        "--num-workers",
        "-1",
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "epochs must be positive",
        "alpha must be in (0, 1]",
        "seed must be non-negative",
        "eval_limit must be positive",
        "num_workers must be non-negative",
    ]
    assert not output_dir.exists()


@pytest.mark.parametrize("teacher_segments", [True, False])
def test_distillation_cli_retains_tokenizer_model_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    teacher_segments: bool,
) -> None:
    """Exercise real teacher, student and evaluation forwards on the CPU CLI."""
    import numpy as np
    import torch
    from datasets import Dataset, DatasetDict
    from torch.nn.modules.module import register_module_forward_hook
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "alice",
        "owns",
        "a",
        "car",
        "bob",
        "has",
        "bicycle",
        "does",
        "not",
    ]
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    # PyTorch does not annotate the public CUDA initialisation predicate.
    cuda_is_initialised = cast("Callable[[], bool]", torch.cuda.is_initialized)
    cuda_states = torch.cuda.get_rng_state_all() if cuda_is_initialised() else []

    def restore_rng() -> None:
        """Restore the random state shared with other tests."""
        random.setstate(random_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_states:
            torch.cuda.set_rng_state_all(cuda_states)

    request.addfinalizer(restore_rng)
    config = BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
    )
    config.num_labels = 3
    segment_inputs = {"teacher": teacher_segments, "student": not teacher_segments}
    for role, include_segments in segment_inputs.items():
        folder = tmp_path / role
        names = ["input_ids", "attention_mask"]
        if include_segments:
            names.append("token_type_ids")
        tokenizer = BertTokenizer(
            vocab={word: index for index, word in enumerate(vocabulary)},
            model_input_names=names,
        )
        model = BertForSequenceClassification.from_pretrained(
            None, config=config, state_dict={}
        )
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)
    rows = Dataset.from_list(
        [
            {
                "premise": "alice owns a car",
                "hypothesis": claim,
                "label": label,
                "source": source,
            }
            for claim, label, source in [
                ("alice has a car", 0, "halueval_summarization"),
                ("bob has a bicycle", 1, "fever"),
                ("alice does not own a car", 2, "fever"),
            ]
        ]
    )
    data = tmp_path / "pairs"
    disjoint = [
        {"premise": "bob owns a car", **fields}
        for fields in rows.remove_columns("premise").to_list()
    ]
    overlap = {
        "premise": "ＡＬＩＣＥ  owns\tA CAR",
        "hypothesis": "bob has a bicycle",
        "label": 2,
        "source": "vitaminc",
    }
    DatasetDict(
        {"train": rows, "eval": Dataset.from_list([overlap, *disjoint])}
    ).save_to_disk(data)
    monkeypatch.setenv("DIRECTOR_DATA_DIR", str(data))
    output = tmp_path / "trained"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(TRAINER),
            "--teacher",
            str(tmp_path / "teacher"),
            "--student",
            str(tmp_path / "student"),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--num-workers",
            "0",
            "--batch-size",
            "3",
            "--max-length",
            "16",
            "--summ-target",
            "2",
            "--general-target",
            "2",
            "--eval-limit",
            "3" if teacher_segments else "4",
        ],
    )

    forwards: set[tuple[str, bool]] = set()

    def record_forward(
        model: torch.nn.Module,
        _args: tuple[object, ...],
        inputs: dict[str, object],
        _output: object,
    ) -> None:
        """Check the tensors on the actual BERT forward calls."""
        if isinstance(model, BertForSequenceClassification):
            checkpoint = model.name_or_path
            assert checkpoint is not None
            role = Path(checkpoint).name
            forwards.add((role, model.training))
            token_ids = inputs.get("input_ids")
            assert isinstance(token_ids, torch.Tensor)
            premise_start = (
                "bob" if role == "student" and not model.training else "alice"
            )
            assert torch.all(token_ids[:, 1] == vocabulary.index(premise_start))
            if segment_inputs[role]:
                segment_ids = inputs.get("token_type_ids")
                assert isinstance(segment_ids, torch.Tensor)
                assert not segment_ids.is_cuda
                assert torch.all((segment_ids == 1).any(dim=1))
            else:
                assert "token_type_ids" not in inputs

    handle = register_module_forward_hook(record_forward, with_kwargs=True)
    thread_count = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with pytest.raises(SystemExit) as exit_info:
            runpy.run_path(str(TRAINER), run_name="__main__")
        assert exit_info.value.code == 0
    finally:
        handle.remove()
        torch.set_num_threads(thread_count)
    assert forwards == {("teacher", False), ("student", True), ("student", False)}
    assert (output / "final_metrics.json").is_file()
    manifest = json.loads((output / "training_run_manifest.json").read_text())
    assert manifest["train_rows"] == 4
    assert manifest["eval_rows"] == 3
    assert manifest["checkpoint_selection"] == {
        "skipped_training_premise_rows": 1,
        "ordered_indices_sha256": hashlib.sha256(b"[1,2,3]").hexdigest(),
    }


@pytest.mark.parametrize(
    ("training_source", "eval_premise", "error"),
    [
        (
            "halueval_summarization",
            "ＣＯＬＯＵＲ\tmixing",
            "no checkpoint rows have premises disjoint from training",
        ),
        (
            "halueval_summarization",
            None,
            "training and checkpoint premises must be nonempty text",
        ),
        ("fever", "unique", "training split must contain a summarisation example"),
    ],
)
def test_distillation_cli_refuses_unusable_checkpoint_data_before_loading_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_source: str,
    eval_premise: str | None,
    error: str,
) -> None:
    """Fail before model I/O and preserve output when no valid split can be built."""
    from datasets import Dataset, DatasetDict

    train_row = {
        "premise": "colour mixing",
        "hypothesis": "red and blue make purple",
        "label": 0,
        "source": training_source,
    }
    eval_row = {**train_row, "premise": eval_premise, "source": "fever"}
    data = tmp_path / "data"
    DatasetDict(
        {
            "train": Dataset.from_list([train_row]),
            "eval": Dataset.from_list([eval_row]),
        }
    ).save_to_disk(data)
    monkeypatch.setenv("DIRECTOR_DATA_DIR", str(data))
    output = tmp_path / "unused-output"
    result = _run_training_cli(
        "--teacher",
        str(tmp_path / "absent-teacher"),
        "--student",
        str(tmp_path / "absent-student"),
        "--output-dir",
        str(output),
        "--device",
        "cpu",
        "--summ-target",
        "1",
        "--general-target",
        "1",
    )
    assert result.returncode == 1
    assert result.stderr.splitlines()[-1] == error
    assert "Loading teacher" not in result.stderr
    assert not output.exists()
