#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 guarded ONNX export runner
"""Run the guarded Lite Scorer v2 ONNX export command from the run plan."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil

# The runner executes only repo-validated argv without shell expansion.
import subprocess  # nosec B404
import sys
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.lite_scorer_v2_export_publication import (
    publish_export_bundle,
    validate_export_destination,
)

TOOLS_DIR = Path(__file__).resolve().parent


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
_STATUS = _load_tool(
    "status_lite_scorer_v2_training",
    "status_lite_scorer_v2_training.py",
)

MANIFEST = _PLANNER.MANIFEST
build_lite_scorer_v2_run_plan = _PLANNER.build_lite_scorer_v2_run_plan
inspect_lite_scorer_v2_training = _STATUS.inspect_lite_scorer_v2_training


class ExportError(RuntimeError):
    """Raised when Lite Scorer v2 ONNX export is not safe or complete."""


def find_export_argv(plan: dict[str, Any]) -> list[str]:
    """Return the export command argv from a Lite Scorer v2 run plan.

    Parameters
    ----------
    plan:
        Run-plan mapping emitted by ``tools/plan_lite_scorer_v2_run.py``.

    Returns
    -------
    list[str]
        Command vector for the ``export_onnx`` step.

    Raises
    ------
    ExportError
        If the plan does not contain a valid export command.
    """
    commands = plan.get("commands")
    if not isinstance(commands, list):
        raise ExportError("run plan does not contain a commands list")
    for command in commands:
        if not isinstance(command, dict) or command.get("name") != "export_onnx":
            continue
        argv = command.get("argv")
        if not isinstance(argv, list) or not all(
            isinstance(value, str) and value for value in argv
        ):
            raise ExportError(
                "run plan export_onnx command must be a non-empty argv list"
            )
        return list(argv)
    raise ExportError("run plan does not contain an export_onnx command")


def _onnx_artifact_path(plan: dict[str, Any]) -> str:
    generated_paths = plan.get("generated_paths")
    if not isinstance(generated_paths, dict):
        raise ExportError("run plan does not contain generated_paths")
    artifact = generated_paths.get("onnx_artifact")
    if not isinstance(artifact, str) or not artifact:
        raise ExportError("run plan generated_paths.onnx_artifact must be a string")
    path = Path(artifact)
    if path.is_absolute() or ".." in path.parts:
        raise ExportError("run plan ONNX artifact must stay inside the repository")
    return artifact


def _artifact_status(root: Path, relative_path: str) -> dict[str, Any]:
    path = root / relative_path
    exists = path.is_file()
    return {
        "path": relative_path,
        "exists": exists,
        "size_bytes": path.stat().st_size if exists else 0,
    }


def _assert_export_ready(status: dict[str, Any]) -> None:
    if status.get("export_ready") is True:
        return
    raise ExportError(
        "Lite Scorer v2 training is not export-ready: "
        f"state={status.get('state')}, export_ready={status.get('export_ready')}"
    )


def _prepare_export(
    root: Path,
    manifest: Path,
    status: dict[str, Any],
    plan: dict[str, Any],
    command: list[str],
    staged_artifact: Path,
    run_command: Callable[..., subprocess.CompletedProcess[Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run and verify the exporter against an invocation-owned directory."""
    staged_command = [*command]
    try:
        output_index = staged_command.index("--output") + 1
        staged_command[output_index] = staged_artifact.parent.as_posix()
    except (ValueError, IndexError) as exc:
        raise ExportError("run plan export command has no output directory") from exc

    try:
        run_command(staged_command, cwd=root, check=True)
    except subprocess.CalledProcessError as exc:
        raise ExportError(
            f"ONNX export command failed with exit code {exc.returncode}"
        ) from exc
    verified = inspect_lite_scorer_v2_training(
        root, manifest=manifest, run_dir=Path(status["run_dir"])
    )
    if verified.get("export_ready") is not True or verified.get(
        "training_checkpoint"
    ) != status.get("training_checkpoint"):
        raise ExportError("Lite Scorer v2 training checkpoint changed during export")

    staged_directory = staged_artifact.parent
    if staged_directory.is_symlink() or any(
        path.is_symlink() for path in staged_directory.rglob("*")
    ):
        raise ExportError("staged ONNX bundle must not contain symbolic links")

    artifact = _onnx_artifact_path(plan)
    artifact_status = _artifact_status(root, staged_artifact.as_posix())
    if not artifact_status["exists"]:
        raise ExportError(f"ONNX export command completed but {artifact} is missing")
    if artifact_status["size_bytes"] <= 0:
        raise ExportError(f"ONNX export command completed but {artifact} is empty")
    try:
        binding = _PLANNER.inspect_planned_onnx_artifact(
            root, plan, Path(artifact), staged_file=staged_artifact
        )
    except (OSError, ValueError) as exc:
        raise ExportError(str(exc)) from exc
    artifact_status["path"] = artifact
    return artifact_status, binding


def run_lite_scorer_v2_export(
    root: Path,
    *,
    manifest: Path = MANIFEST,
    run_dir: Path | None = None,
    run_command: Callable[..., subprocess.CompletedProcess[Any]] = subprocess.run,
) -> dict[str, Any]:
    """Validate an isolated export and atomically publish the ONNX bundle.

    Parameters
    ----------
    root:
        Repository root containing the Lite Scorer v2 run manifest and training
        artefacts.
    manifest:
        Run manifest path, either absolute or relative to ``root``.
    run_dir:
        Optional training run directory used for export-readiness inspection.
    run_command:
        Command runner compatible with ``subprocess.run``. Tests may provide a
        protocol-preserving command runner for the external export process.

    Returns
    -------
    dict[str, Any]
        JSON-serialisable export receipt with artefact status and no public
        score claim.

    Raises
    ------
    ExportError
        If training is not export-ready, the checkpoint changes during
        export, or the ONNX bundle cannot be validated and published.
    """
    root = root.resolve()
    status = inspect_lite_scorer_v2_training(
        root,
        manifest=manifest,
        run_dir=run_dir,
    )
    _assert_export_ready(status)
    plan, errors = build_lite_scorer_v2_run_plan(root, manifest)
    if errors:
        raise ExportError("; ".join(errors))
    command = find_export_argv(plan)
    artifact = _onnx_artifact_path(plan)

    destination = (root / artifact).parent
    try:
        validate_export_destination(root, destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        workspace = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}-export-",
                dir=destination.parent,
            )
        )
    except (OSError, ValueError) as exc:
        raise ExportError(str(exc)) from exc

    staged = workspace / "bundle"
    try:
        artifact_status, binding = _prepare_export(
            root,
            manifest,
            status,
            plan,
            command,
            staged / Path(artifact).name,
            run_command,
        )
    except BaseException:
        shutil.rmtree(workspace)
        raise

    try:
        validate_export_destination(root, destination)
        previous = publish_export_bundle(staged, destination)
    except (OSError, ValueError) as exc:
        shutil.rmtree(workspace)
        raise ExportError(f"cannot publish ONNX bundle: {exc}") from exc

    receipt = {
        "schema_version": "1.0.0",
        "status": "recorded",
        "command": command,
        "onnx_artifact": artifact_status,
        "onnx_binding": binding,
        "public_score_claim": False,
    }
    if previous is None:
        workspace.rmdir()
    else:
        receipt["previous_onnx_dir"] = previous.relative_to(root).as_posix()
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
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Specific training run directory for readiness verification",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run guarded ONNX export and keep stdout reserved for its JSON receipt."""
    args = _build_parser().parse_args(argv)
    try:
        result = run_lite_scorer_v2_export(
            args.root,
            manifest=args.manifest,
            run_dir=args.run_dir,
            run_command=partial(subprocess.run, stdout=sys.stderr),
        )
    except (ExportError, _STATUS.StatusError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
