#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 guarded evaluation runner
"""Run the guarded Lite Scorer v2 evaluation command from the run plan."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os

# The runner executes only repo-validated argv without shell expansion.
import subprocess  # nosec B404
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
REQUIRED_RESULT_FIELDS = {
    "heldout_eval_balanced_accuracy",
    "heldout_eval_rows",
    "heldout_eval_threshold",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_sample_count",
}
OPTIONAL_RESULT_FIELDS = {
    "balanced_accuracy",
    "threshold",
    "true_positive_rate",
    "true_negative_rate",
    "rows",
}


def _load_tool(name: str, filename: str) -> Any:
    path = TOOLS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_PLANNER = _load_tool("plan_lite_scorer_v2_run", "plan_lite_scorer_v2_run.py")

MANIFEST = _PLANNER.MANIFEST
build_lite_scorer_v2_run_plan = _PLANNER.build_lite_scorer_v2_run_plan


class EvalError(RuntimeError):
    """Raised when Lite Scorer v2 evaluation is unsafe or incomplete."""


def find_evaluate_argv(plan: dict[str, Any]) -> list[str]:
    """Return the evaluate command argv from a Lite Scorer v2 run plan.

    Parameters
    ----------
    plan:
        Run-plan mapping emitted by ``tools/plan_lite_scorer_v2_run.py``.

    Returns
    -------
    list[str]
        Command vector for the ``evaluate`` step.

    Raises
    ------
    EvalError
        If the plan does not contain a valid evaluate command.
    """
    commands = plan.get("commands")
    if not isinstance(commands, list):
        raise EvalError("run plan does not contain a commands list")
    for command in commands:
        if not isinstance(command, dict) or command.get("name") != "evaluate":
            continue
        argv = command.get("argv")
        if not isinstance(argv, list) or not all(
            isinstance(value, str) and value for value in argv
        ):
            raise EvalError("run plan evaluate command must be a non-empty argv list")
        return list(argv)
    raise EvalError("run plan does not contain an evaluate command")


def _generated_path(plan: dict[str, Any], field: str) -> str:
    generated_paths = plan.get("generated_paths")
    if not isinstance(generated_paths, dict):
        raise EvalError("run plan does not contain generated_paths")
    value = generated_paths.get(field)
    if not isinstance(value, str) or not value:
        raise EvalError(f"run plan generated_paths.{field} must be a string")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise EvalError(
            f"run plan generated_paths.{field} must stay inside the repository"
        )
    return value


def _read_eval_result(path: Path, relative_path: str) -> dict[str, Any]:
    """Read an invocation's own result and report errors using its planned name."""
    if path.is_symlink():
        raise EvalError(f"{relative_path}: staged evaluation result is a symbolic link")
    if not path.is_file():
        raise EvalError(f"evaluation command completed but {relative_path} is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as exc:
        raise EvalError(f"{relative_path}: invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalError(f"{relative_path}: result must be a JSON object")
    missing = sorted(REQUIRED_RESULT_FIELDS.difference(payload))
    if missing:
        raise EvalError(
            f"{relative_path}: missing required fields: {', '.join(missing)}"
        )
    return payload


def _assert_onnx_artifact_ready(root: Path, relative_path: str) -> None:
    path = root / relative_path
    if not path.is_file():
        raise EvalError(f"Lite Scorer v2 ONNX artifact is missing: {relative_path}")
    if path.stat().st_size <= 0:
        raise EvalError(f"Lite Scorer v2 ONNX artifact is empty: {relative_path}")


def _validate_numeric_result(relative_path: str, payload: dict[str, Any]) -> None:
    """Check evaluator numbers and ranges before recording a run receipt."""
    fields = REQUIRED_RESULT_FIELDS | (OPTIONAL_RESULT_FIELDS & payload.keys())
    for field in sorted(fields):
        value = payload[field]
        if not isinstance(value, int | float) or isinstance(value, bool):
            raise EvalError(f"{relative_path}: {field} must be numeric")
        if not -sys.float_info.max <= value <= sys.float_info.max:
            raise EvalError(f"{relative_path}: {field} must be finite")
        if field in ("heldout_eval_rows", "latency_sample_count") and not isinstance(
            value, int
        ):
            raise EvalError(f"{relative_path}: {field} must be an integer")
    if payload["heldout_eval_rows"] < 1:
        raise EvalError(f"{relative_path}: heldout_eval_rows must be positive")
    if payload["latency_sample_count"] < 1:
        raise EvalError(f"{relative_path}: latency_sample_count must be positive")
    for field in ("heldout_eval_balanced_accuracy", "heldout_eval_threshold"):
        value = float(payload[field])
        if value < 0.0 or value > 1.0:
            raise EvalError(f"{relative_path}: {field} must be between 0 and 1")
    for field in ("latency_p50_ms", "latency_p95_ms"):
        if float(payload[field]) < 0.0:
            raise EvalError(f"{relative_path}: {field} must be non-negative")
    if float(payload["latency_p95_ms"]) < float(payload["latency_p50_ms"]):
        raise EvalError(
            f"{relative_path}: latency_p95_ms must be greater than or equal to "
            "latency_p50_ms"
        )


def _planned_binding(root: Path, plan: dict[str, Any], artifact: str) -> dict[str, Any]:
    """Identify the current graph and tokeniser through the plan checks."""
    try:
        binding: dict[str, Any] = _PLANNER.inspect_planned_onnx_artifact(
            root, plan, Path(artifact)
        )
    except (OSError, ValueError) as exc:
        raise EvalError(str(exc)) from exc
    return binding


def _staged_command(command: list[str], result: str, staged: Path) -> list[str]:
    """Replace the planner's single output path with an invocation-owned path."""
    if command.count("--output") != 1:
        raise EvalError("run plan must contain one evaluate --output argument")
    index = command.index("--output") + 1
    if command[index : index + 1] != [result]:
        raise EvalError("run plan evaluate --output does not match generated_paths")
    return [*command[:index], staged.as_posix(), *command[index + 1 :]]


def _result_destination(root: Path, result: str) -> Path:
    """Keep staging on the result filesystem and inside the repository."""
    target = root / result
    directory = target.parent.resolve()
    if not directory.is_relative_to(root):
        raise EvalError(f"{result}: evaluation output parent leaves the repository")
    return directory / target.name


def _publish_evaluation(
    root: Path,
    plan: dict[str, Any],
    command: list[str],
    artifact: str,
    result: str,
    binding: dict[str, Any],
    run_command: Callable[..., subprocess.CompletedProcess[Any]],
) -> int:
    """Validate an isolated evaluator result and atomically install it."""
    target = _result_destination(root, result)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(
            prefix=".lite-scorer-eval-", dir=target.parent
        ) as directory:
            staged = Path(directory) / target.name
            run_command(_staged_command(command, result, staged), cwd=root, check=True)
            payload = _read_eval_result(staged, result)
            _validate_numeric_result(result, payload)
            if (
                payload.get("onnx_binding") != binding
                or _planned_binding(root, plan, artifact) != binding
            ):
                raise EvalError(
                    f"{result}: evaluated ONNX artifact does not match the export"
                )
            _PLANNER.require_planned_evaluation_threshold(plan, payload)
            _PLANNER.require_planned_evaluation_dataset(root, plan, payload)
            _PLANNER.require_cpu_onnx_execution_provider(payload)
            _PLANNER.require_planned_latency_sample_count(plan, payload)
            size = staged.stat().st_size
            os.replace(staged, target)
    except subprocess.CalledProcessError as exc:
        raise EvalError(
            f"Lite Scorer v2 evaluation failed with exit code {exc.returncode}"
        ) from exc
    except (OSError, ValueError) as exc:
        raise EvalError(f"{result}: {exc}") from exc
    return size


def run_lite_scorer_v2_eval(
    root: Path,
    *,
    manifest: Path = MANIFEST,
    run_command: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
) -> dict[str, Any]:
    """Run the guarded evaluation command and return a recorded receipt.

    Parameters
    ----------
    root:
        Repository root containing the Lite Scorer v2 run manifest and ONNX
        artefact.
    manifest:
        Run manifest path, either absolute or relative to ``root``.
    run_command:
        Command runner compatible with ``subprocess.run``. Tests may provide a
        protocol-preserving command runner for the external evaluation process.

    Returns
    -------
    dict[str, Any]
        JSON-serialisable evaluation receipt with artefact status and no public
        score claim.

    Raises
    ------
    EvalError
        If the run plan is invalid, the ONNX artefact is missing or empty, the
        evaluation command fails, or the evaluator JSON is incomplete.
    """
    root = root.resolve()
    plan, errors = build_lite_scorer_v2_run_plan(root, manifest)
    if errors:
        raise EvalError("; ".join(errors))
    command = find_evaluate_argv(plan)
    onnx_artifact = _generated_path(plan, "onnx_artifact")
    eval_result = _generated_path(plan, "eval_result")

    _assert_onnx_artifact_ready(root, onnx_artifact)
    binding = _planned_binding(root, plan, onnx_artifact)
    size = _publish_evaluation(
        root, plan, command, onnx_artifact, eval_result, binding, run_command
    )
    receipt = {
        "schema_version": "1.0.0",
        "status": "recorded",
        "command": command,
        "eval_result": {"path": eval_result, "exists": True, "size_bytes": size},
        "onnx_binding": binding,
        "public_score_claim": False,
    }
    if "heldout_eval_dataset_sha256" in plan:
        receipt["heldout_eval_dataset_sha256"] = plan["heldout_eval_dataset_sha256"]
    return receipt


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
    """Run the evaluator with a single JSON receipt on stdout.

    Parameters
    ----------
    argv : list of str or None
        Command-line arguments, or None to use the process arguments.

    Returns
    -------
    int
        Zero when a receipt was written, or one for a failed evaluation.
    """
    args = _build_parser().parse_args(argv)
    try:
        result = run_lite_scorer_v2_eval(
            args.root,
            manifest=args.manifest,
            run_command=partial(subprocess.run, stdout=sys.stderr),
        )
    except EvalError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
