# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 evaluator real-surface tests
"""Real subprocess coverage for the Lite Scorer v2 evaluator CLI."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tools.test_surface_policy_manifest import KNOWN_TEST_SURFACE_CLASSIFICATIONS

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = ROOT / "tools" / "eval_lite_scorer_v2.py"


def _write_dataset(path: Path) -> None:
    """Write a balanced held-out dataset for evaluator CLI coverage."""
    rows = [
        {
            "premise": "Alpha release evidence was signed.",
            "hypothesis": "alpha supported by release evidence",
            "label": "supported",
        },
        {
            "premise": "Beta deployment has no published smoke receipt.",
            "hypothesis": "beta denied by deployment receipt",
            "label": "unsupported",
        },
        {
            "premise": "Gamma model export produced an ONNX artefact.",
            "hypothesis": "gamma supported by onnx artefact",
            "label": True,
        },
        {
            "premise": "Delta latency was not benchmarked publicly.",
            "hypothesis": "delta denied by benchmark packet",
            "label": False,
        },
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _write_model_bundle(root: Path, *, reduced_int8: bool = False) -> Path:
    """Write the local ONNX bundle required by ``DistilledNLIBackend``.

    The bundle carries the export manifest that ``export_onnx`` writes, as the
    ONNX export guide documents it, so the backend serves the bound file and
    verifies its digest the way a production export is served.
    """
    model_dir = root / "model"
    model_dir.mkdir()
    model = model_dir / ("model_quantized.onnx" if reduced_int8 else "model.onnx")
    model.write_bytes(b"local-onnx")
    (model_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    manifest = {
        "schema": "director-ai.onnx-export.v1",
        "model_file": model.name,
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "precision": "int8" if reduced_int8 else "fp32",
        "int8_reduce_range": True if reduced_int8 else None,
        "source_model": "local-test-model",
        "source_revision": None,
        "opset": 17,
    }
    (model_dir / "director_onnx_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return model_dir


def _write_external_protocol_modules(root: Path) -> Path:
    """Write local modules that preserve optional dependency protocols."""
    package_dir = root / "protocol_modules"
    package_dir.mkdir(exist_ok=True)
    (package_dir / "backfire_kernel.py").write_text(
        """
from __future__ import annotations

import math


def rust_sum_f64(values: list[float]) -> float:
    return float(sum(values))


def rust_softmax(flat: list[float], cols: int) -> list[float]:
    values = [float(value) for value in flat[:cols]]
    peak = max(values)
    exp_values = [math.exp(value - peak) for value in values]
    total = sum(exp_values)
    return [value / total for value in exp_values]


class BackfireConfig:
    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs


class RustCoherenceScorer:
    def __init__(self, *, config: BackfireConfig | None = None) -> None:
        self.config = config
""".lstrip(),
        encoding="utf-8",
    )
    (package_dir / "onnxruntime.py").write_text(
        """
from __future__ import annotations

import time


class _Input:
    def __init__(self, name: str) -> None:
        self.name = name


class InferenceSession:
    def __init__(self, path: str, *, providers: list[str]) -> None:
        self.path = path
        self.providers = providers

    def get_providers(self) -> list[str]:
        return self.providers

    def get_inputs(self) -> list[_Input]:
        return [_Input("input_ids"), _Input("attention_mask")]

    def run(self, _outputs: object, inputs: dict[str, list[list[int]]]) -> list[list[list[float]]]:
        time.sleep(0.0001)
        token = float(inputs["input_ids"][0][0])
        return [[[token, 0.0]]]
""".lstrip(),
        encoding="utf-8",
    )
    (package_dir / "transformers.py").write_text(
        """
from __future__ import annotations


class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, _model_path: str, **_kwargs: object) -> "AutoTokenizer":
        return cls()

    def __call__(
        self,
        _premise: str,
        hypothesis: str,
        **_kwargs: object,
    ) -> dict[str, list[list[int]]]:
        token = 3 if "supported" in hypothesis else -3
        return {"input_ids": [[token]], "attention_mask": [[1]]}
""".lstrip(),
        encoding="utf-8",
    )
    return package_dir


def _run_eval_cli(
    tmp_path: Path,
    *,
    dataset: Path,
    model_dir: Path,
    output: Path | None = None,
    threshold: str | None = "0.5",
    expected_model: Path | None = None,
    no_onnx: bool = False,
    int8_range: str | None = None,
    cohort_args: tuple[str, ...] = (),
) -> subprocess.CompletedProcess[str]:
    """Run the production evaluator CLI with local optional-dep protocols."""
    protocol_dir = _write_external_protocol_modules(tmp_path)
    existing_pythonpath = os.environ.get("PYTHONPATH")
    pythonpath_parts = [str(protocol_dir), str(ROOT / "src")]
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    env["DIRECTOR_ONNX_ALLOWED_DIRS"] = str(model_dir)

    binding_flag = ["--onnx-artifact", str(expected_model)] if expected_model else []
    output_flag = ["--output", str(output)] if output is not None else []
    range_flag = ["--int8-range", int8_range] if int8_range is not None else []
    threshold_flag = ["--threshold", threshold] if threshold is not None else []
    return subprocess.run(
        [
            sys.executable,
            str(EVALUATOR),
            "--dataset",
            str(dataset),
            "--model-path",
            str(model_dir),
            *binding_flag,
            *range_flag,
            *cohort_args,
            *(["--no-onnx"] if no_onnx else []),
            *threshold_flag,
            "--latency-sample-count",
            "4",
            *output_flag,
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
        env=env,
    )


def test_lite_scorer_v2_eval_unit_guard_has_real_surface_companion() -> None:
    """The eval unit guard should be backed by real subprocess CLI coverage."""
    classification, category = KNOWN_TEST_SURFACE_CLASSIFICATIONS[
        "tests/test_lite_scorer_v2_eval.py"
    ]

    assert classification == "unit-guard-with-companion"
    assert "tests/test_lite_scorer_v2_eval_real_surface.py" in category


@pytest.mark.parametrize(
    ("minimum_rows", "minimum_sources", "missing_source", "error"),
    [
        ("4", "2", False, None),
        ("5", "2", False, "at least 5 rows"),
        ("4", "3", False, "at least 3 distinct sources"),
        ("4", "2", True, "source is required"),
        ("0", "2", False, "expected a positive integer"),
    ],
)
def test_lite_scorer_v2_eval_cli_enforces_cohort_minima(
    tmp_path: Path,
    minimum_rows: str,
    minimum_sources: str,
    missing_source: bool,
    error: str | None,
) -> None:
    """Refuse pinned cohorts below the declared minima before writing a result."""
    dataset = tmp_path / "heldout.jsonl"
    output = tmp_path / "result.json"
    _write_dataset(dataset)
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    for index, row in enumerate(rows):
        row["source"] = ("release", "deployment", " release ", " deployment ")[index]
    if missing_source:
        rows[-1]["source"] = " "
    content = "".join(json.dumps(row) + "\n" for row in rows).encode()
    dataset.write_bytes(content)
    model_dir = _write_model_bundle(tmp_path)
    result = _run_eval_cli(
        tmp_path,
        dataset=dataset,
        model_dir=model_dir,
        output=output,
        cohort_args=(
            "--dataset-sha256",
            hashlib.sha256(content).hexdigest(),
            "--minimum-rows",
            minimum_rows,
            "--minimum-sources",
            minimum_sources,
        ),
    )
    if error is not None:
        assert result.returncode != 0
        assert error in result.stderr
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(output.read_text())["heldout_eval_rows"] == 4


def test_lite_scorer_v2_eval_real_surface_declares_protocol_fake() -> None:
    """The companion should declare its external optional-dependency fakes."""
    classification, category = KNOWN_TEST_SURFACE_CLASSIFICATIONS[
        "tests/test_lite_scorer_v2_eval_real_surface.py"
    ]

    assert classification == "approved-protocol-fake"
    assert "onnxruntime" in category
    assert "transformers" in category
    assert "backfire-kernel" in category


@pytest.mark.parametrize(
    ("threshold", "source"), [("0.5", "provided"), (None, "selected")]
)
def test_lite_scorer_v2_eval_cli_scores_dataset_and_writes_result(
    tmp_path: Path,
    threshold: str | None,
    source: str,
) -> None:
    """The production evaluator CLI should score JSONL data end to end."""
    dataset = tmp_path / "heldout.jsonl"
    output = tmp_path / "benchmarks" / "results" / "lite_scorer_v2_eval.json"
    _write_dataset(dataset)
    model_dir = _write_model_bundle(tmp_path)

    result = _run_eval_cli(
        tmp_path,
        dataset=dataset,
        model_dir=model_dir,
        output=output,
        threshold=threshold,
    )

    assert result.returncode == 0
    assert result.stderr == ""
    stdout_payload = json.loads(result.stdout)
    assert stdout_payload == {
        "balanced_accuracy": 1.0,
        "dataset": dataset.as_posix(),
        "heldout_eval_threshold_source": source,
        "latency_p50_ms": stdout_payload["latency_p50_ms"],
        "latency_p95_ms": stdout_payload["latency_p95_ms"],
        "latency_sample_count": 4,
        "rows": 4,
        "threshold": 0.5,
        "true_negative_rate": 1.0,
        "true_positive_rate": 1.0,
    }
    assert stdout_payload["latency_p50_ms"] > 0.0
    assert stdout_payload["latency_p95_ms"] >= stdout_payload["latency_p50_ms"]

    output_payload = json.loads(output.read_text(encoding="utf-8"))
    assert output_payload["heldout_eval_dataset"] == dataset.as_posix()
    assert output_payload["heldout_eval_rows"] == 4
    assert output_payload["heldout_eval_balanced_accuracy"] == 1.0
    assert output_payload["heldout_eval_threshold"] == 0.5
    assert output_payload["heldout_eval_threshold_source"] == source
    assert output_payload["latency_sample_count"] == 4
    assert "public_score_claim" not in output_payload


def test_lite_scorer_v2_cli_refuses_nan_threshold(tmp_path: Path) -> None:
    """Reject an invalid threshold before loading a model or writing a result."""
    dataset = tmp_path / "heldout.jsonl"
    output = tmp_path / "result.json"
    _write_dataset(dataset)
    result = subprocess.run(
        [
            sys.executable,
            str(EVALUATOR),
            "--dataset",
            str(dataset),
            "--model-path",
            str(tmp_path / "unused-model"),
            "--threshold",
            "nan",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )
    assert result.returncode == 1
    assert not result.stdout
    assert result.stderr == "threshold must be in [0, 1]\n"
    assert not output.exists()


@pytest.mark.parametrize(
    ("invalid_scores", "diagnostic"),
    [
        (True, "scorer returned score outside"),
        (False, "latency clock produced non-finite duration"),
    ],
)
def test_lite_scorer_v2_eval_refuses_non_finite_measurement(
    tmp_path: Path, invalid_scores: bool, diagnostic: str
) -> None:
    """Reject a malformed model score or injected clock through the real evaluator."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

    from director_ai.core.scoring.distilled_scorer import DistilledNLIBackend
    from tools.eval_lite_scorer_v2 import evaluate_lite_scorer_v2

    dataset = tmp_path / "heldout.jsonl"
    _write_dataset(dataset)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "alpha", "beta", "release"]
    tokenizer = BertTokenizer(vocab={word: idx for idx, word in enumerate(vocab)})
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=16,
    )
    config.num_labels = 2
    with torch.random.fork_rng(devices=[]):
        model = BertForSequenceClassification.from_pretrained(
            None, config=config, state_dict={}
        )
    if invalid_scores:
        with torch.no_grad():
            model.classifier.bias[0] = torch.nan
    model_dir = tmp_path / "model"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    backend = DistilledNLIBackend(str(model_dir), use_onnx=False, max_length=32)
    output = tmp_path / "result.json"
    times = iter([0.0, float("inf")])
    with pytest.raises(ValueError, match=diagnostic):
        evaluate_lite_scorer_v2(
            dataset=dataset,
            scorer=backend,
            threshold=0.5,
            latency_sample_count=1,
            clock=times.__next__,
            output=output,
        )
    assert not output.exists()


def test_lite_scorer_v2_eval_cli_reports_invalid_dataset_to_stderr(
    tmp_path: Path,
) -> None:
    """CLI failures should not pollute stdout JSON consumers."""
    dataset = tmp_path / "heldout.jsonl"
    output = tmp_path / "result.json"
    dataset.write_text("", encoding="utf-8")
    model_dir = _write_model_bundle(tmp_path)

    result = _run_eval_cli(
        tmp_path,
        dataset=dataset,
        model_dir=model_dir,
        output=output,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr == f"{dataset}: dataset must contain at least one row\n"
    assert not output.exists()


@pytest.mark.parametrize("versioned", [False, True])
def test_lite_scorer_v2_eval_cli_binds_result_to_loaded_graph(
    tmp_path: Path, versioned: bool
) -> None:
    """The evaluator identifies the selected graph and loaded tokeniser assets."""
    dataset = tmp_path / "heldout.jsonl"
    output = tmp_path / "result.json"
    _write_dataset(dataset)
    model_dir = _write_model_bundle(tmp_path)
    model = model_dir / "model.onnx"
    (model_dir / "model_quantized.onnx").write_bytes(b"other-model")

    assets = [model_dir / "tokenizer.json"]
    if versioned:
        versioned_file = model_dir / "tokenizer.4.0.0.json"
        versioned_file.write_text(
            '{"version": "1.0", "added_tokens": []}', encoding="utf-8"
        )
        config = model_dir / "tokenizer_config.json"
        config.write_text(
            json.dumps({"fast_tokenizer_files": [versioned_file.name]}),
            encoding="utf-8",
        )
        assets.extend([versioned_file, config])

    result = _run_eval_cli(
        tmp_path,
        dataset=dataset,
        model_dir=model_dir,
        output=output,
        expected_model=model,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    tokenizer_files = json.dumps(
        {
            asset.name: hashlib.sha256(asset.read_bytes()).hexdigest()
            for asset in assets
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    assert payload["latency_execution_provider"] == "CPUExecutionProvider"
    assert payload["onnx_binding"] == {
        "model_file": model.name,
        "sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "precision": "fp32",
        "int8_reduce_range": None,
        "tokenizer_sha256": hashlib.sha256(tokenizer_files).hexdigest(),
    }


def test_lite_scorer_v2_eval_cli_refuses_other_graph(tmp_path: Path) -> None:
    """A planned file cannot be substituted by a different file in the manifest."""
    dataset = tmp_path / "heldout.jsonl"
    output = tmp_path / "result.json"
    _write_dataset(dataset)
    model_dir = _write_model_bundle(tmp_path)
    other = model_dir / "model_quantized.onnx"
    other.write_bytes(b"other-model")

    result = _run_eval_cli(
        tmp_path,
        dataset=dataset,
        model_dir=model_dir,
        output=output,
        expected_model=other,
    )

    assert result.returncode == 1
    assert "ONNX manifest selected" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("missing_manifest", [False, True])
def test_lite_scorer_v2_eval_cli_requires_graph_binding(
    tmp_path: Path, missing_manifest: bool
) -> None:
    """An absent manifest or digest mismatch fails before scoring."""
    dataset = tmp_path / "heldout.jsonl"
    output = tmp_path / "result.json"
    _write_dataset(dataset)
    model_dir = _write_model_bundle(tmp_path)
    model = model_dir / "model.onnx"
    if missing_manifest:
        (model_dir / "director_onnx_manifest.json").unlink()
        diagnostic = "requires an export manifest"
    else:
        model.write_bytes(b"replacement")
        diagnostic = "digest does not match its manifest"

    result = _run_eval_cli(
        tmp_path,
        dataset=dataset,
        model_dir=model_dir,
        output=output,
        expected_model=model,
    )

    assert result.returncode == 1
    assert diagnostic in result.stderr
    assert not output.exists()


def test_lite_scorer_v2_eval_cli_stdout_and_onnx_only(tmp_path: Path) -> None:
    """An expected graph binds stdout and requires the ONNX backend."""
    dataset = tmp_path / "heldout.jsonl"
    _write_dataset(dataset)
    model_dir = _write_model_bundle(tmp_path)
    model = model_dir / "model.onnx"
    result = _run_eval_cli(
        tmp_path, dataset=dataset, model_dir=model_dir, expected_model=model
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["onnx_binding"]["model_file"] == model.name
    assert payload["latency_execution_provider"] == "CPUExecutionProvider"

    refused = _run_eval_cli(
        tmp_path,
        dataset=dataset,
        model_dir=model_dir,
        expected_model=model,
        no_onnx=True,
    )
    assert refused.returncode == 1
    assert "An expected ONNX file requires ONNX Runtime" in refused.stderr


def test_lite_scorer_v2_eval_cli_checks_loaded_int8_range(tmp_path: Path) -> None:
    """The emitted evaluation command refuses a graph of the opposite range."""
    dataset = tmp_path / "heldout.jsonl"
    output = tmp_path / "result.json"
    _write_dataset(dataset)
    model_dir = _write_model_bundle(tmp_path, reduced_int8=True)
    model = model_dir / "model_quantized.onnx"
    for expected_model, int8_range, diagnostic in (
        (None, "reduced", "--int8-range requires --onnx-artifact"),
        (model, "full", "Loaded ONNX artifact does not match --int8-range"),
        (model, "reduced", ""),
    ):
        result = _run_eval_cli(
            tmp_path,
            dataset=dataset,
            model_dir=model_dir,
            expected_model=expected_model,
            output=output,
            int8_range=int8_range,
        )
        if diagnostic:
            assert result.returncode == 1
            assert diagnostic in result.stderr
            assert not output.exists()
        else:
            assert result.returncode == 0, result.stderr
            assert json.loads(output.read_text())["onnx_binding"]["int8_reduce_range"]
