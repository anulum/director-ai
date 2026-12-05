# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Distillation reproducibility real-surface tests
"""Real CLI and Vertex trainer coverage for Lite Scorer v2 distillation."""

from __future__ import annotations

import hashlib
import json
import os
import random
import runpy
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from multiprocessing import active_children
from pathlib import Path
from threading import Event, Thread
from typing import cast
from warnings import catch_warnings, filterwarnings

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


def _expected_row_digest(rows: Iterable[Mapping[str, object]]) -> str:
    """Encode fixture rows according to the documented manifest order."""
    payload = "".join(
        json.dumps(
            [row["premise"], row["hypothesis"], row["label"], row["source"]],
            separators=(",", ":"),
        )
        + "\n"
        for row in rows
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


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


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_train_distillation_cli_rejects_non_finite_hyperparameters(
    tmp_path: Path, value: str
) -> None:
    """Refuse non-finite settings before loading data or creating output."""
    output_dir = tmp_path / "student"
    result = _run_training_cli(
        "--teacher",
        str(tmp_path / "missing-teacher"),
        "--data-dir",
        str(tmp_path / "missing-data"),
        "--output-dir",
        str(output_dir),
        f"--temperature={value}",
        f"--alpha={value}",
        f"--lr={value}",
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.splitlines() == [
        "temperature must be finite and positive",
        "alpha must be in (0, 1]",
        "lr must be finite and positive",
    ]
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("teacher_segments", "num_workers", "non_finite_logit", "previous_checkpoint"),
    [
        (True, 0, None, False),
        (False, 1, None, False),
        (True, 0, float("nan"), True),
        (True, 0, float("inf"), False),
    ],
    ids=["teacher-segments", "student-segments", "nan-evaluation", "inf-evaluation"],
)
def test_distillation_cli_retains_tokenizer_model_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    capsys: pytest.CaptureFixture[str],
    teacher_segments: bool,
    num_workers: int,
    non_finite_logit: float | None,
    previous_checkpoint: bool,
) -> None:
    """Verify real CPU model inputs and refuse non-finite checkpoint logits."""
    import numpy as np
    import torch
    from datasets import Dataset, DatasetDict
    from torch.nn.modules.module import register_module_forward_hook
    from transformers import (
        BertConfig,
        BertForSequenceClassification,
        BertTokenizer,
        modeling_outputs,
    )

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
    old_files = {}
    if previous_checkpoint:
        shutil.copytree(tmp_path / "student", output)
        (output / "training_run_manifest.json").write_text(
            '{"previous": true}\n', encoding="utf-8"
        )
        old_files = {file.name: file.read_bytes() for file in output.iterdir()}
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    receipt = run_dir / "checkpoint_receipt.json"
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
            str(num_workers),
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
    existing_processes = {process.pid for process in active_children()}

    if non_finite_logit is not None:
        sys.argv.extend(("--checkpoint-receipt", str(receipt)))

    def record_forward(
        model: torch.nn.Module,
        _args: tuple[object, ...],
        inputs: dict[str, object],
        model_output: object,
    ) -> None:
        """Check the tensors on the actual BERT forward calls."""
        if isinstance(model, BertForSequenceClassification):
            checkpoint = model.name_or_path
            assert checkpoint is not None
            role = Path(checkpoint).name
            forwards.add((role, model.training))
            worker_processes = {process.pid for process in active_children()}
            assert len(worker_processes - existing_processes) == num_workers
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
            if (
                non_finite_logit is not None
                and role == "student"
                and not model.training
            ):
                assert isinstance(
                    model_output, modeling_outputs.SequenceClassifierOutput
                )
                logits = model_output.logits
                assert isinstance(logits, torch.Tensor)
                logits[0, 0] = non_finite_logit

    handle = register_module_forward_hook(record_forward, with_kwargs=True)
    thread_count = torch.get_num_threads()
    stop = Event()
    parent_thread = Thread(target=stop.wait)
    parent_thread.start()
    try:
        torch.set_num_threads(1)
        with catch_warnings(record=True) as observed:
            filterwarnings(
                "always",
                message=r".*use of fork\(\).*",
                category=DeprecationWarning,
            )
            with pytest.raises(SystemExit) as exit_info:
                runpy.run_path(str(TRAINER), run_name="__main__")
        assert exit_info.value.code == (0 if non_finite_logit is None else 1)
        assert [
            str(w.message) for w in observed if "use of fork()" in str(w.message)
        ] == []
    finally:
        stop.set()
        parent_thread.join()
        handle.remove()
        torch.set_num_threads(thread_count)
    assert forwards == {("teacher", False), ("student", True), ("student", False)}
    if non_finite_logit is not None:
        assert (
            "checkpoint evaluation logits contains non-finite values"
            in capsys.readouterr().err
        )
        assert not receipt.exists()
        if previous_checkpoint:
            assert {
                file.name: file.read_bytes() for file in output.iterdir()
            } == old_files
        else:
            assert not output.exists()
        assert not list(tmp_path.glob(".trained-checkpoint-*"))
        return
    metrics = json.loads((output / "final_metrics.json").read_text())
    assert metrics["config"]["num_workers"] == num_workers
    manifest = json.loads((output / "training_run_manifest.json").read_text())
    assert manifest["data_dir"] == data.as_posix()
    assert manifest["train_rows"] == 4
    assert manifest["eval_rows"] == 3
    assert manifest["training_rows_sha256"] == _expected_row_digest(
        rows[index] for index in (2, 0, 1, 0)
    )
    assert manifest["checkpoint_selection"] == {
        "skipped_training_premise_rows": 1,
        "ordered_indices_sha256": hashlib.sha256(b"[1,2,3]").hexdigest(),
        "ordered_rows_sha256": _expected_row_digest(disjoint),
    }


@pytest.mark.parametrize(
    (
        "training_source",
        "eval_premise",
        "train_label",
        "eval_label",
        "schema_split",
        "error",
    ),
    [
        (
            "halueval_summarization",
            "ＣＯＬＯＵＲ\tmixing",
            0,
            0,
            None,
            "no checkpoint rows have premises disjoint from training",
        ),
        (
            "halueval_summarization",
            None,
            0,
            0,
            None,
            "training and checkpoint premises must be nonempty text",
        ),
        (
            "fever",
            "unique",
            0,
            0,
            None,
            "training split must contain a summarisation example",
        ),
        (
            "halueval_summarization",
            "unique",
            0.5,
            0,
            None,
            "selected NLI labels must be integer class IDs 0, 1, or 2",
        ),
        (
            "halueval_summarization",
            "unique",
            0,
            3,
            None,
            "selected NLI labels must be integer class IDs 0, 1, or 2",
        ),
        (
            "halueval_summarization",
            "unique",
            0,
            False,
            None,
            "selected NLI labels must be integer class IDs 0, 1, or 2",
        ),
        (
            "halueval_summarization",
            "unique",
            0,
            0,
            "train",
            "NLI label schema must assign 0, 1 and 2 to entailment, neutral and contradiction",
        ),
        (
            "halueval_summarization",
            "unique",
            0,
            0,
            "eval",
            "NLI label schema must assign 0, 1 and 2 to entailment, neutral and contradiction",
        ),
    ],
    ids=[
        "overlapping-premise",
        "empty-premise",
        "empty-summarisation",
        "fractional-training-label",
        "out-of-range-checkpoint-label",
        "boolean-checkpoint-label",
        "swapped-training-schema",
        "swapped-checkpoint-schema",
    ],
)
def test_distillation_cli_refuses_unusable_checkpoint_data_before_loading_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_source: str,
    eval_premise: str | None,
    train_label: int | float,
    eval_label: int,
    schema_split: str | None,
    error: str,
) -> None:
    """Fail before model I/O and preserve output when no valid split can be built."""
    from datasets import ClassLabel, Dataset, DatasetDict

    train_row = {
        "premise": "colour mixing",
        "hypothesis": "red and blue make purple",
        "label": train_label,
        "source": training_source,
    }
    eval_row = {
        **train_row,
        "premise": eval_premise,
        "source": "fever",
        "label": eval_label,
    }
    data = tmp_path / "data"
    splits = {
        "train": Dataset.from_list([train_row]),
        "eval": Dataset.from_list([eval_row]),
    }
    if schema_split is not None:
        splits[schema_split] = splits[schema_split].cast_column(
            "label", ClassLabel(names=["contradiction", "neutral", "entailment"])
        )
    DatasetDict(splits).save_to_disk(data)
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


def test_vertex_distillation_uses_each_runs_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invoke the real trainer twice with separate private default workspaces."""
    import numpy as np
    import torch
    from datasets import Dataset, DatasetDict

    from training.lite_scorer_v2_vertex_runner import (
        config_from_args,
        parse_args,
        run_vertex_training,
    )

    config = config_from_args(
        parse_args(
            [
                "--data-uri",
                "gs://bucket/a/data",
                "--teacher-uri",
                "gs://bucket/teacher",
                "--student-uri",
                "gs://bucket/student",
                "--output-uri",
                "gs://bucket/a/output",
                "--device",
                "cpu",
            ]
        )
    )
    assert config.work_dir is None
    inputs: dict[str, Path] = {}
    workspaces: dict[str, Path] = {}
    row = {
        "premise": "colour mixing",
        "hypothesis": "red and blue make purple",
        "label": 0,
        "source": "halueval_summarization",
    }
    for name, eval_premise in (("a", "COLOUR MIXING"), ("b", None)):
        source = tmp_path / name
        DatasetDict(
            {
                "train": Dataset.from_list([row]),
                "eval": Dataset.from_list([{**row, "premise": eval_premise}]),
            }
        ).save_to_disk(source)
        inputs[f"gs://bucket/{name}/data"] = source
    second = replace(
        config,
        data_uri="gs://bucket/b/data",
        output_uri="gs://bucket/b/output",
    )

    def stage_input(uri: str, dest: Path) -> None:
        """Copy the saved dataset while leaving model inputs empty."""
        if uri in inputs:
            workspaces[uri] = dest.parent
            shutil.copytree(inputs[uri], dest)
        else:
            dest.mkdir()

    def reject_upload(_source: Path, _uri: str) -> None:
        """Reject any attempt to publish a refused training run."""
        pytest.fail("refused distillation attempted to upload output")

    inherited_path = str(tmp_path / "unused-environment-path")
    monkeypatch.setenv("DIRECTOR_DATA_DIR", inherited_path)
    monkeypatch.delenv("DIRECTOR_REQUIRE_CUDA", raising=False)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            for job, expected in (
                (config, "no checkpoint rows have premises disjoint from training"),
                (second, "training and checkpoint premises must be nonempty text"),
            ):
                with pytest.raises(
                    RuntimeError, match="training failed with exit code 1"
                ):
                    run_vertex_training(
                        job, download_prefix=stage_input, upload_prefix=reject_upload
                    )
                assert capsys.readouterr().err.splitlines()[-1] == expected
                work_dir = workspaces[job.data_uri]
                assert not (work_dir / "student-output").exists()
                assert work_dir.parent == tmp_path
                assert stat.S_IMODE(work_dir.stat().st_mode) == 0o700
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
    assert os.environ["DIRECTOR_DATA_DIR"] == inherited_path
    assert workspaces[config.data_uri] != workspaces[second.data_uri]


def test_vertex_distillation_transfers_a_verified_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use real Vertex distillation outputs for explicit checkpoint readiness."""
    import numpy as np
    import torch
    from datasets import Dataset, DatasetDict
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    from training.lite_scorer_v2_vertex_runner import (
        LiteScorerV2VertexConfig,
        run_vertex_training,
    )

    model = tmp_path / "base"
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "train", "test", "claim"]
    tokenizer = BertTokenizer(vocab={word: index for index, word in enumerate(vocab)})
    params = BertConfig(
        vocab_size=len(vocab),
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=4,
    )
    params.num_labels = 3
    BertForSequenceClassification.from_pretrained(
        None, config=params, state_dict={}
    ).save_pretrained(model)
    tokenizer.save_pretrained(model)
    data = tmp_path / "data"
    row = {"hypothesis": "claim", "label": 0, "source": "halueval_summarization"}
    DatasetDict(
        {
            "train": Dataset.from_list([{**row, "premise": "train"}]),
            "eval": Dataset.from_list([{**row, "premise": "test"}]),
        }
    ).save_to_disk(data)

    evaluation_root = tmp_path / "evaluator"
    student = evaluation_root / "student"
    run_dir = evaluation_root / "vertex-run"
    run_dir.mkdir(parents=True)
    manifest = evaluation_root / "manifest.toml"
    manifest.write_text(
        'train_output_dir = "student"\nstudent_artifact = "student/model.safetensors"\n',
        encoding="utf-8",
    )

    def download(uri: str, destination: Path) -> None:
        """Copy actual Arrow or model files across the storage boundary."""
        shutil.copytree(data if uri.endswith("/data") else model, destination)

    def upload(source: Path, _uri: str) -> None:
        """Transfer output to the isolated export consumer and retain its record."""
        shutil.copytree(source, student)
        (student / "vertex_run_result.json").rename(run_dir / "vertex_run_result.json")

    config = LiteScorerV2VertexConfig(
        data_uri="gs://bucket/vertex/data",
        teacher_uri="gs://bucket/vertex/teacher",
        student_uri="gs://bucket/vertex/base",
        output_uri="gs://bucket/vertex/output",
        work_dir=tmp_path / "worker",
        epochs=1,
        batch_size=1,
        max_length=16,
        temperature=3.0,
        alpha=0.5,
        learning_rate=2e-5,
        seed=20260518,
        eval_limit=1,
        num_workers=0,
        device="cpu",
        summ_target=1,
        general_target=1,
    )
    monkeypatch.delenv("DIRECTOR_REQUIRE_CUDA", raising=False)
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            vertex = run_vertex_training(
                config, download_prefix=download, upload_prefix=upload
            )
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)

    def status() -> dict[str, object]:
        """Read the maintained CLI's readiness decision for the transferred run."""
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/status_lite_scorer_v2_training.py"),
                str(evaluation_root),
                "--manifest",
                str(manifest),
                "--run-dir",
                str(run_dir),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return cast(dict[str, object], json.loads(result.stdout))

    readiness = status()
    assert readiness["state"] == "completed"
    assert readiness["export_ready"] is True
    assert readiness["training_checkpoint"] == vertex["checkpoint_sha256"]
    assert readiness["exit_code"] is None
    assert readiness["public_score_claim"] is False

    metrics = student / "final_metrics.json"
    original_metrics = metrics.read_bytes()
    metrics.write_bytes(original_metrics + b"\n")
    refused = status()
    assert refused["export_ready"] is False
    assert "does not match its checkpoint files" in str(refused["checkpoint_error"])
    metrics.write_bytes(original_metrics)

    record = run_dir / "vertex_run_result.json"
    legacy = {
        name: value for name, value in vertex.items() if name != "checkpoint_schema"
    }
    invalid_records: tuple[object, ...] = (legacy, {**vertex, "status": "failed"}, [])
    for invalid in invalid_records:
        record.write_text(json.dumps(invalid), encoding="utf-8")
        refused = status()
        assert refused["export_ready"] is False
        assert "missing or invalid Vertex checkpoint record" in str(
            refused["checkpoint_error"]
        )
    record.write_text("{", encoding="utf-8")
    refused = status()
    assert refused["state"] == "failed"
    assert refused["export_ready"] is False
    assert "invalid Vertex checkpoint JSON" in str(refused["checkpoint_error"])


def test_distillation_cli_aligns_teacher_label_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Equivalent teachers must produce the same student in any named class order."""
    import torch
    from datasets import Dataset, DatasetDict
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "train",
        "test",
        "claim",
    ]
    tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(vocabulary)})
    config = BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=4,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    config.num_labels = 3
    model = BertForSequenceClassification.from_pretrained(
        None, config=config, state_dict={}
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    student = tmp_path / "student"
    model.save_pretrained(student)
    tokenizer.save_pretrained(student)

    common = {"hypothesis": "claim", "source": "halueval_summarization", "label": 0}
    data = tmp_path / "data"
    DatasetDict(
        {
            "train": Dataset.from_list([{**common, "premise": "train"}]),
            "eval": Dataset.from_list([{**common, "premise": "test"}]),
        }
    ).save_to_disk(data)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def train(
        case: str, labels: tuple[str, ...], biases: tuple[float, ...]
    ) -> subprocess.CompletedProcess[str]:
        """Save an actual teacher and distil it into the same initial student."""
        teacher = tmp_path / f"teacher-{case}"
        model.config.id2label = dict(enumerate(labels))
        model.config.label2id = {label: index for index, label in enumerate(labels)}
        with torch.no_grad():
            model.classifier.bias.copy_(torch.tensor(biases))
        model.save_pretrained(teacher)
        tokenizer.save_pretrained(teacher)
        return _run_training_cli(
            "--teacher",
            str(teacher),
            "--student",
            str(student),
            "--data-dir",
            str(data),
            "--output-dir",
            str(tmp_path / case),
            "--device=cpu",
            "--epochs=1",
            "--batch-size=1",
            "--num-workers=0",
            "--summ-target=1",
            "--general-target=1",
            "--alpha=1",
            "--lr=0.1",
        )

    canonical = train(
        "canonical", ("entailment", "neutral", "contradiction"), (6.0, 1.0, -4.0)
    )
    permuted = train(
        "permuted", ("NEUTRAL", "CONTRADICTION", "ENTAILMENT"), (1.0, -4.0, 6.0)
    )
    assert canonical.returncode == 0, canonical.stderr
    assert permuted.returncode == 0, permuted.stderr
    assert (tmp_path / "canonical" / "model.safetensors").read_bytes() == (
        tmp_path / "permuted" / "model.safetensors"
    ).read_bytes()
    assert "BA=0.3333" in canonical.stderr
    assert "BA=0.3333" in permuted.stderr

    invalid = train(
        "unknown", ("entailment", "other", "contradiction"), (6.0, 1.0, -4.0)
    )
    assert invalid.returncode == 1
    assert (
        "teacher class labels must identify entailment, neutral and contradiction"
        in (invalid.stderr)
    )
    assert not (tmp_path / "unknown").exists()


@pytest.mark.parametrize(
    (
        "initial_bias",
        "train_label",
        "epoch_scores",
        "selected_epoch",
        "previous_checkpoint",
    ),
    [
        ([1.5, 0.0, 0.0], 2, (1.0 / 3.0, 0.0), 1, False),
        ([0.0, 0.0, 1.5], 0, (0.0, 1.0 / 3.0), 2, True),
        ([0.0, 0.0, 1.5], 2, (0.0, 0.0), 1, False),
    ],
    ids=("last-epoch-regresses", "last-epoch-improves", "zero-score-tie"),
)
def test_distillation_cli_reports_the_checkpoint_it_saves(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    initial_bias: list[float],
    train_label: int,
    epoch_scores: tuple[float, float],
    selected_epoch: int,
    previous_checkpoint: bool,
) -> None:
    """Compare reported metrics to predictions from the actual saved weights."""
    import torch
    from datasets import Dataset, DatasetDict
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "train",
        "test",
        "claim",
    ]
    base = tmp_path / "base"
    tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(vocabulary)})
    config = BertConfig(
        vocab_size=len(vocabulary),
        hidden_size=4,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=4,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    config.num_labels = 3
    model = BertForSequenceClassification.from_pretrained(
        None, config=config, state_dict={}
    )
    # A zero encoder gives a bias-only classifier, so real optimizer steps
    # move the decision boundary by a predictable amount between epochs.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.classifier.bias.copy_(torch.tensor(initial_bias))
    model.save_pretrained(base)
    tokenizer.save_pretrained(base)

    common = {"hypothesis": "claim", "source": "halueval_summarization"}
    data_dir = tmp_path / "data"
    DatasetDict(
        {
            "train": Dataset.from_list(
                [{**common, "premise": "train", "label": train_label}]
            ),
            "eval": Dataset.from_list([{**common, "premise": "test", "label": 0}]),
        }
    ).save_to_disk(data_dir)
    monkeypatch.setenv("DIRECTOR_DATA_DIR", str(tmp_path / "unused-environment-path"))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    output = tmp_path / "output"
    old_files = {}
    if previous_checkpoint:
        shutil.copytree(base, output)
        (output / "obsolete-tokenizer.json").write_text("obsolete\n", encoding="utf-8")
        old_files = {file.name: file.read_bytes() for file in output.iterdir()}
    run_dir = tmp_path / "completed-run"
    run_dir.mkdir()
    receipt_path = run_dir / "checkpoint_receipt.json"
    result = _run_training_cli(
        "--teacher",
        str(base),
        "--student",
        str(base),
        "--data-dir",
        str(data_dir),
        "--output-dir",
        str(output),
        "--checkpoint-receipt",
        str(receipt_path),
        "--device",
        "cpu",
        "--epochs",
        "2",
        "--batch-size",
        "1",
        "--num-workers",
        "0",
        "--summ-target",
        "1",
        "--general-target",
        "1",
        "--lr",
        "0.6",
        "--alpha",
        "0.01",
    )
    assert result.returncode == 0, result.stderr
    retained = list(tmp_path.glob(".output-checkpoint-*/checkpoint"))
    if previous_checkpoint:
        assert len(retained) == 1
        assert {
            file.name: file.read_bytes() for file in retained[0].iterdir()
        } == old_files
        assert not (output / "obsolete-tokenizer.json").exists()
    else:
        assert not retained
    checkpoint_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert checkpoint_receipt["run_id"] == run_dir.name
    assert checkpoint_receipt["sha256"] == {
        path.relative_to(output).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in output.rglob("*")
        if path.is_file()
    }
    assert {
        "model.safetensors",
        "config.json",
        "tokenizer_config.json",
    } <= checkpoint_receipt["sha256"].keys()
    manifest = json.loads((output / "training_run_manifest.json").read_text())
    assert manifest["data_dir"] == data_dir.as_posix()
    assert manifest["output_dir"] == output.as_posix()
    for epoch, score in enumerate(epoch_scores, start=1):
        assert f"Epoch {epoch}: BA={score:.4f}" in result.stderr
    checkpoint = BertForSequenceClassification.from_pretrained(output)
    assert not checkpoint.training
    with torch.inference_mode():
        prediction = checkpoint(**tokenizer("test", "claim", return_tensors="pt"))
    checkpoint_accuracy = float(prediction.logits.argmax(dim=-1).item() == 0)
    metrics = json.loads((output / "final_metrics.json").read_text())
    assert metrics["accuracy"] == checkpoint_accuracy
    assert metrics["balanced_accuracy"] == checkpoint_accuracy / 3.0
    assert metrics["balanced_accuracy"] == max(epoch_scores)
    assert metrics["selected_epoch"] == selected_epoch
