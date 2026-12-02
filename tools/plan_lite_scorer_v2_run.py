#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 reproducible run planner

"""Validate a Lite Scorer v2 manifest and derive the commands for a run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import runpy
import sys
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from director_ai.core.scoring.distilled_scorer import OnnxArtifactEvidence

MANIFEST = Path("benchmarks/lite_scorer_v2_run_manifest.toml")
CLAIM_BOUNDARY = (
    "Run plan only; evidence remains unrecorded until every emitted command succeeds "
    "and the recorder validates real artefacts."
)
REQUIRED_STUDENTS = {"minilm_l6", "mobilebert", "distilbert"}
REQUIRED_STRINGS = {
    "schema_version",
    "plan_id",
    "student_candidate",
    "teacher_model",
    "teacher_artifact",
    "student_base_model",
    "training_script",
    "train_output_dir",
    "student_artifact",
    "onnx_output_dir",
    "onnx_artifact",
    "model_card",
    "benchmark_claim_review",
    "heldout_eval_dataset",
    "heldout_source_dataset",
    "heldout_manifest",
    "eval_result",
    "evidence_packet",
    "latency_backend",
    "latency_device",
    "device",
}
REQUIRED_INTS = {
    "epochs": 1,
    "batch_size": 1,
    "max_length": 1,
    "summ_target": 1,
    "general_target": 1,
    "latency_sample_count": 100,
    "heldout_target_rows": 2,
    "heldout_seed": 0,
    "heldout_min_sources": 1,
    "training_seed": 0,
    "eval_limit": 1,
    "num_workers": 0,
}
REQUIRED_FLOATS = {
    "temperature": 0.0,
    "alpha": 0.0,
    "learning_rate": 0.0,
}
PATH_FIELDS = {
    "teacher_artifact",
    "student_base_model",
    "training_script",
    "train_output_dir",
    "student_artifact",
    "onnx_output_dir",
    "onnx_artifact",
    "model_card",
    "benchmark_claim_review",
    "heldout_eval_dataset",
    "heldout_source_dataset",
    "heldout_manifest",
    "eval_result",
    "evidence_packet",
}
GENERATED_PATH_FIELDS = {
    "teacher_artifact",
    "train_output_dir",
    "student_artifact",
    "onnx_output_dir",
    "onnx_artifact",
    "model_card",
    "benchmark_claim_review",
    "heldout_eval_dataset",
    "heldout_source_dataset",
    "heldout_manifest",
    "eval_result",
    "evidence_packet",
}


def _display(path: Path) -> str:
    return path.as_posix()


def _load_manifest(manifest: Path) -> tuple[dict[str, Any], list[str]]:
    if not manifest.exists():
        return {}, [f"{_display(manifest)}: missing Lite Scorer v2 run manifest"]
    try:
        return tomllib.loads(manifest.read_text(encoding="utf-8")), []
    except tomllib.TOMLDecodeError as exc:
        return {}, [f"{_display(manifest)}: invalid TOML: {exc}"]


def _manifest_label(root: Path, manifest: Path) -> str:
    try:
        return manifest.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return manifest.as_posix()


def _is_safe_relative_path(value: str) -> bool:
    path = Path(value)
    return not path.is_absolute() and ".." not in path.parts and value.strip() == value


def _validate_strings(data: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    for field in sorted(REQUIRED_STRINGS):
        value = data.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{label}: {field} must be a non-empty string")
    return errors


def _validate_numbers(data: dict[str, Any], label: str) -> list[str]:
    errors: list[str] = []
    for field, minimum in REQUIRED_INTS.items():
        value = data.get(field)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            errors.append(f"{label}: {field} must be an integer >= {minimum}")
    for field, min_value in REQUIRED_FLOATS.items():
        value = data.get(field)
        # Validate the same numeric text that the trainer will parse from argv.
        if (
            not isinstance(value, int | float)
            or isinstance(value, bool)
            or not min_value < float(str(value)) < math.inf
        ):
            errors.append(f"{label}: {field} must be finite and > {min_value}")
        elif field == "alpha" and value > 1.0:
            errors.append(f"{label}: alpha must be in (0, 1]")
    if "evaluation_threshold" in data:
        threshold = data["evaluation_threshold"]
        if (
            not isinstance(threshold, int | float)
            or isinstance(threshold, bool)
            or not 0.0 <= threshold <= 1.0
        ):
            errors.append(f"{label}: evaluation_threshold must be a number in [0, 1]")
    return errors


def _validate_paths(
    root: Path,
    data: dict[str, Any],
    label: str,
    *,
    require_local_inputs: bool,
) -> list[str]:
    errors: list[str] = []
    for field in sorted(PATH_FIELDS):
        value = data.get(field)
        if not isinstance(value, str):
            continue
        if not _is_safe_relative_path(value):
            errors.append(
                f"{label}: {field} must be a relative path inside the repository"
            )
    script = data.get("training_script")
    if (
        isinstance(script, str)
        and _is_safe_relative_path(script)
        and not (root / script).is_file()
    ):
        errors.append(f"{label}: training_script does not exist")
    if require_local_inputs:
        student_base = data.get("student_base_model")
        if (
            isinstance(student_base, str)
            and _is_safe_relative_path(student_base)
            and not (root / student_base).exists()
        ):
            errors.append(f"{label}: student_base_model does not exist")
        cohort_field = (
            "heldout_eval_dataset"
            if "heldout_eval_dataset_sha256" in data
            else "heldout_source_dataset"
        )
        heldout_source = data.get(cohort_field)
        if (
            isinstance(heldout_source, str)
            and _is_safe_relative_path(heldout_source)
            and not (root / heldout_source).exists()
        ):
            errors.append(f"{label}: {cohort_field} does not exist")
    return errors


def validate_lite_scorer_v2_run_manifest(
    root: Path,
    manifest_path: Path = MANIFEST,
    *,
    require_local_inputs: bool = False,
) -> list[str]:
    """Check the maintained run manifest and optional local training inputs."""
    root = root.resolve()
    manifest = manifest_path if manifest_path.is_absolute() else root / manifest_path
    label = _manifest_label(root, manifest)
    data, errors = _load_manifest(manifest)
    if errors:
        return errors
    return _validate_run_manifest(
        root, data, label, require_local_inputs=require_local_inputs
    )


def _validate_run_manifest(
    root: Path,
    data: dict[str, Any],
    label: str,
    *,
    require_local_inputs: bool = False,
) -> list[str]:
    """Validate a single loaded snapshot of the manifest."""
    errors: list[str] = []
    errors.extend(_validate_strings(data, label))
    errors.extend(_validate_numbers(data, label))
    try:
        require_onnx_latency_labels(
            data.get("latency_backend"), data.get("latency_device")
        )
    except ValueError as exc:
        errors.append(f"{label}: {exc}")
    if "heldout_eval_dataset_sha256" in data:
        digest = data["heldout_eval_dataset_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            errors.append(
                f"{label}: heldout_eval_dataset_sha256 must be a lowercase SHA-256"
            )
    if data.get("schema_version") != "1.0.0":
        errors.append(f"{label}: schema_version must be '1.0.0'")
    if data.get("plan_id") != "lite-scorer-v2-run-plan":
        errors.append(f"{label}: plan_id must be 'lite-scorer-v2-run-plan'")
    candidate = data.get("student_candidate")
    if isinstance(candidate, str) and candidate not in REQUIRED_STUDENTS:
        errors.append(f"{label}: unsupported student_candidate {candidate!r}")
    quantise = data.get("quantise_onnx")
    if not isinstance(quantise, bool):
        errors.append(f"{label}: quantise_onnx must be boolean")
    else:
        output_dir = data.get("onnx_output_dir")
        artifact = data.get("onnx_artifact")
        if isinstance(output_dir, str) and isinstance(artifact, str):
            name = "model_quantized.onnx" if quantise else "model.onnx"
            if Path(artifact) != Path(output_dir) / name:
                errors.append(
                    f"{label}: onnx_artifact must point to {name} in onnx_output_dir"
                )
    if not isinstance(data.get("int8_reduce_range", True), bool):
        errors.append(f"{label}: int8_reduce_range must be boolean")
    device = data.get("device")
    if isinstance(device, str) and device not in {"auto", "cpu", "cuda"}:
        errors.append(f"{label}: device must be one of auto, cpu, or cuda")
    target_rows = data.get("heldout_target_rows")
    if (
        isinstance(target_rows, int)
        and not isinstance(target_rows, bool)
        and target_rows % 2 != 0
    ):
        errors.append(f"{label}: heldout_target_rows must be even")
    errors.extend(
        _validate_paths(
            root,
            data,
            label,
            require_local_inputs=require_local_inputs,
        )
    )
    return errors


def _path(data: dict[str, Any], field: str) -> str:
    value = data[field]
    if not isinstance(value, str):
        raise TypeError(f"{field} must be string")
    return value


def _int_arg(data: dict[str, Any], field: str) -> str:
    value = data[field]
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field} must be integer")
    return str(value)


def _float_arg(data: dict[str, Any], field: str) -> str:
    value = data[field]
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise TypeError(f"{field} must be numeric")
    return str(value)


def _build_commands(
    data: dict[str, Any], manifest_label: str
) -> list[dict[str, list[str] | str]]:
    """Emit executable steps with the selected export and recording policy."""
    build_heldout = [
        "uv",
        "run",
        "--frozen",
        "python",
        "tools/build_lite_scorer_v2_heldout.py",
        "--source",
        _path(data, "heldout_source_dataset"),
        "--output",
        _path(data, "heldout_eval_dataset"),
        "--manifest",
        _path(data, "heldout_manifest"),
        "--target-rows",
        _int_arg(data, "heldout_target_rows"),
        "--seed",
        _int_arg(data, "heldout_seed"),
        "--min-sources",
        _int_arg(data, "heldout_min_sources"),
    ]
    train = [
        "uv",
        "run",
        "--frozen",
        "python",
        _path(data, "training_script"),
        "--teacher",
        _path(data, "teacher_model"),
        "--student",
        _path(data, "student_base_model"),
        "--epochs",
        _int_arg(data, "epochs"),
        "--batch-size",
        _int_arg(data, "batch_size"),
        "--max-length",
        _int_arg(data, "max_length"),
        "--temperature",
        _float_arg(data, "temperature"),
        "--alpha",
        _float_arg(data, "alpha"),
        "--lr",
        _float_arg(data, "learning_rate"),
        "--seed",
        _int_arg(data, "training_seed"),
        "--eval-limit",
        _int_arg(data, "eval_limit"),
        "--num-workers",
        _int_arg(data, "num_workers"),
        "--device",
        _path(data, "device"),
        "--summ-target",
        _int_arg(data, "summ_target"),
        "--general-target",
        _int_arg(data, "general_target"),
        "--output-dir",
        _path(data, "train_output_dir"),
    ]
    export = [
        "uv",
        "run",
        "--frozen",
        "director-ai",
        "export",
        "--format",
        "onnx",
        "--model",
        f"./{_path(data, 'train_output_dir')}",
        "--output",
        _path(data, "onnx_output_dir"),
    ]
    if data["quantise_onnx"] is True:
        range_option = (
            "--int8-reduce-range"
            if data.get("int8_reduce_range", True)
            else "--int8-full-range"
        )
        export.extend(["--quantize", "int8", range_option])
    evaluate = [
        "uv",
        "run",
        "--frozen",
        "python",
        "tools/eval_lite_scorer_v2.py",
        "--dataset",
        _path(data, "heldout_eval_dataset"),
        "--model-path",
        _path(data, "onnx_output_dir"),
        "--onnx-artifact",
        _path(data, "onnx_artifact"),
        "--latency-sample-count",
        _int_arg(data, "latency_sample_count"),
        "--output",
        _path(data, "eval_result"),
    ]
    if "evaluation_threshold" in data:
        evaluate.extend(["--threshold", _float_arg(data, "evaluation_threshold")])
    if "heldout_eval_dataset_sha256" in data:
        evaluate.extend(
            [
                "--dataset-sha256",
                _path(data, "heldout_eval_dataset_sha256"),
                "--minimum-rows",
                _int_arg(data, "heldout_target_rows"),
                "--minimum-sources",
                _int_arg(data, "heldout_min_sources"),
            ]
        )
    if data["quantise_onnx"] is True:
        evaluate.extend(
            [
                "--int8-range",
                "reduced" if data.get("int8_reduce_range", True) else "full",
            ]
        )
    record = [
        "uv",
        "run",
        "--frozen",
        "python",
        "tools/record_lite_scorer_v2_evidence.py",
        ".",
        "--eval-result",
        _path(data, "eval_result"),
        "--run-manifest",
        manifest_label,
        "--student-candidate",
        _path(data, "student_candidate"),
        "--student-artifact",
        _path(data, "student_artifact"),
        "--teacher-artifact",
        _path(data, "teacher_artifact"),
        "--onnx-artifact",
        _path(data, "onnx_artifact"),
        "--model-card",
        _path(data, "model_card"),
        "--benchmark-claim-review",
        _path(data, "benchmark_claim_review"),
        "--latency-backend",
        _path(data, "latency_backend"),
        "--latency-device",
        _path(data, "latency_device"),
        "--output",
        _path(data, "evidence_packet"),
    ]
    commands: list[dict[str, list[str] | str]] = [
        {"name": "train", "argv": train},
        {"name": "export_onnx", "argv": export},
        {"name": "evaluate", "argv": evaluate},
        {"name": "record_evidence", "argv": record},
    ]
    if "heldout_eval_dataset_sha256" not in data:
        commands.insert(0, {"name": "build_heldout", "argv": build_heldout})
    return commands


def build_lite_scorer_v2_run_plan(
    root: Path,
    manifest_path: Path = MANIFEST,
) -> tuple[dict[str, Any], list[str]]:
    """Build commands and ONNX policy from one validated manifest snapshot."""
    root = root.resolve()
    manifest = manifest_path if manifest_path.is_absolute() else root / manifest_path
    data, load_errors = _load_manifest(manifest)
    if load_errors:
        return {}, load_errors
    label = _manifest_label(root, manifest)
    errors = _validate_run_manifest(root, data, label)
    if errors:
        return {}, errors
    quantise = data["quantise_onnx"]
    plan = {
        "schema_version": "1.0.0",
        "plan_id": data["plan_id"],
        "manifest": label,
        "student_candidate": data["student_candidate"],
        "latency_sample_count": data["latency_sample_count"],
        "claim_boundary": CLAIM_BOUNDARY,
        "generated_paths": {
            field: data[field] for field in sorted(GENERATED_PATH_FIELDS)
        },
        "onnx_policy": {
            "precision": "int8" if quantise else "fp32",
            "int8_reduce_range": data.get("int8_reduce_range", True)
            if quantise
            else None,
        },
        "commands": _build_commands(data, label),
    }
    for field in ("evaluation_threshold", "heldout_eval_dataset_sha256"):
        if field in data:
            plan[field] = data[field]
    if "heldout_eval_dataset_sha256" in data:
        plan["heldout_target_rows"] = data["heldout_target_rows"]
        plan["heldout_min_sources"] = data["heldout_min_sources"]
    return plan, []


def require_planned_evaluation_threshold(
    plan: Mapping[str, object], evaluation: Mapping[str, object]
) -> None:
    """Verify the supplied threshold and its origin against the frozen plan value."""
    expected = plan.get("evaluation_threshold")
    if expected is None:
        return
    fields: tuple[str, ...] = ("heldout_eval_threshold",)
    if "threshold" in evaluation:
        fields += ("threshold",)
    for field in fields:
        value = evaluation.get(field)
        if isinstance(value, bool) or value != expected:
            raise ValueError(
                f"{field} does not match the run plan evaluation_threshold"
            )
    if evaluation.get("heldout_eval_threshold_source") != "provided":
        raise ValueError(
            "heldout_eval_threshold_source must be provided for a frozen evaluation_threshold"
        )


def require_planned_latency_sample_count(
    plan: Mapping[str, object], evaluation: Mapping[str, object]
) -> None:
    """Verify the integer sample count against the run plan's measurement budget.

    Parameters
    ----------
    plan : Mapping of str to object
        Validated run plan containing the required timing sample count.
    evaluation : Mapping of str to object
        Evaluator report or recorded evidence packet.

    Raises
    ------
    ValueError
        If the sample count is absent, non-integer or differs from the plan.

    """
    reported = evaluation.get("latency_sample_count")
    if type(reported) is not int or reported != plan["latency_sample_count"]:
        raise ValueError("latency_sample_count does not match the run plan")


def require_onnx_latency_labels(backend: object, device: object) -> None:
    """Require ONNX Runtime and CPU labels for the current bound evaluator.

    Parameters
    ----------
    backend : object
        Backend recorded for the latency samples.
    device : object
        Device category with an optional CPU description after a colon.

    Raises
    ------
    ValueError
        If the labels describe an unsupported runtime or device category.
    """
    if not isinstance(backend, str) or backend.casefold() != "onnxruntime":
        raise ValueError("manifest-bound latency uses ONNX Runtime (latency_backend)")
    if not isinstance(device, str) or device.partition(":")[0].casefold() != "cpu":
        raise ValueError("manifest-bound latency uses CPU (latency_device)")


def require_cpu_onnx_execution_provider(evaluation: Mapping[str, object]) -> None:
    """Require the bound evaluator's reported CPU provider.

    Parameters
    ----------
    evaluation : Mapping of str to object
        Evaluator report or recorded evidence packet.

    Raises
    ------
    ValueError
        If the report does not identify the supported CPU execution provider.
    """
    if evaluation.get("latency_execution_provider") != "CPUExecutionProvider":
        raise ValueError("latency_execution_provider must be CPUExecutionProvider")


def require_planned_evaluation_dataset(
    root: Path, plan: dict[str, Any], evaluation: Mapping[str, object]
) -> None:
    """Bind a reported cohort and its current file to the pinned run plan."""
    expected = plan.get("heldout_eval_dataset_sha256")
    if expected is None and "heldout_eval_dataset_sha256" not in evaluation:
        return
    digest = evaluation.get("heldout_eval_dataset_sha256")
    if not isinstance(digest, str) or (expected is not None and digest != expected):
        raise ValueError("heldout_eval_dataset_sha256 does not match the run plan")
    dataset = root / plan["generated_paths"]["heldout_eval_dataset"]
    target = dataset.resolve()
    fields: tuple[str, ...] = ("heldout_eval_dataset",)
    if "dataset" in evaluation:
        fields += ("dataset",)
    for field in fields:
        supplied = evaluation.get(field)
        if not isinstance(supplied, str) or (root / supplied).resolve() != target:
            raise ValueError(f"{field} does not match the run plan cohort path")
    if expected is None:
        with dataset.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("cohort file SHA-256 does not match the run plan")
        return
    evaluator = runpy.run_path(str(Path(__file__).with_name("eval_lite_scorer_v2.py")))
    rows, errors = evaluator["load_lite_scorer_v2_dataset"](
        dataset,
        expected_sha256=digest,
        minimum_rows=plan["heldout_target_rows"],
        minimum_sources=plan["heldout_min_sources"],
    )
    if errors:
        raise ValueError("; ".join(errors))
    counts: tuple[str, ...] = ("heldout_eval_rows",)
    if "rows" in evaluation:
        counts += ("rows",)
    for field in counts:
        value = evaluation.get(field)
        if type(value) is not int or value != len(rows):
            raise ValueError(f"{field} does not match the verified cohort size")


def inspect_planned_onnx_artifact(
    root: Path,
    plan: dict[str, Any],
    model_file: Path,
    *,
    staged_file: Path | None = None,
) -> OnnxArtifactEvidence:
    """Verify the bound export, checking the final path even during staging."""
    from director_ai.core.scoring.distilled_scorer import inspect_bound_onnx_artifact

    planned_file = root / plan["generated_paths"]["onnx_artifact"]
    actual_file = root / model_file
    if planned_file.resolve() != actual_file.resolve():
        raise ValueError(f"ONNX artifact does not match run plan path: {planned_file}")
    if staged_file is None:
        binding = inspect_bound_onnx_artifact(actual_file)
    else:
        binding = inspect_bound_onnx_artifact(
            staged_file, publication_directory=actual_file.parent
        )
    policy = plan["onnx_policy"]
    if policy != {
        "precision": binding["precision"],
        "int8_reduce_range": binding["int8_reduce_range"],
    }:
        raise ValueError(
            f"ONNX artifact does not match run plan policy: {planned_file} "
            f"requires {policy['precision']} with int8_reduce_range="
            f"{policy['int8_reduce_range']}, found {binding['precision']} "
            f"with int8_reduce_range={binding['int8_reduce_range']}"
        )
    return binding


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Repository root")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST,
        help="Lite Scorer v2 run manifest path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Print the executable plan or report the manifest errors.

    Parameters
    ----------
    argv : list of str or None
        Arguments following the program name. Use process arguments if omitted.

    Returns
    -------
    int
        Zero after printing a valid plan, or one if manifest validation fails.

    Raises
    ------
    SystemExit
        If argument parsing prints help or rejects invalid command syntax.
    """
    args = _build_parser().parse_args(argv)
    plan, errors = build_lite_scorer_v2_run_plan(args.root, args.manifest)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(json.dumps(plan, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
