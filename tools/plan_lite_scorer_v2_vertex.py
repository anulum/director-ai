#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 Vertex job planning
"""Generate a Vertex CustomJobSpec from the maintained Lite Scorer run recipe."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.launch_lite_scorer_v2_training import LaunchError, find_train_argv
from tools.plan_lite_scorer_v2_run import MANIFEST, build_lite_scorer_v2_run_plan
from training.lite_scorer_v2_vertex_runner import (
    config_from_args,
    parse_args,
    validate_config,
)


def _worker_args(options: argparse.Namespace) -> list[str]:
    """Use the validated local training recipe to configure the container entrypoint."""
    plan, errors = build_lite_scorer_v2_run_plan(options.root, options.manifest)
    if errors:
        raise ValueError("; ".join(errors))

    train = find_train_argv(plan)
    if Path(train[4]) != Path("training/train_distillation.py"):
        raise ValueError(
            "Vertex requires training_script = training/train_distillation.py"
        )
    recipe = dict(zip(train[5::2], train[6::2], strict=True))
    if recipe["--device"] == "cpu":
        raise ValueError("Vertex requires a run manifest with device auto or cuda")
    for local_path in ("--teacher", "--student", "--output-dir"):
        del recipe[local_path]
    recipe["--device"] = "cuda"
    arguments = {
        "--data-uri": options.data_uri,
        "--teacher-uri": options.teacher_uri,
        "--student-uri": options.student_uri,
        "--output-uri": options.output_uri,
        **recipe,
    }
    result = [item for pair in arguments.items() for item in pair]
    errors = validate_config(config_from_args(parse_args(result)))
    if errors:
        raise ValueError("; ".join(errors))
    return result


def _job_spec(options: argparse.Namespace) -> dict[str, object]:
    """Build the single-GPU CustomJobSpec accepted by the cloud CLI."""
    if not re.fullmatch(r"[^\s@]+@sha256:[0-9a-f]{64}", options.image_uri):
        raise ValueError("--image-uri must use an immutable SHA-256 image digest")
    if options.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be positive")
    if not re.fullmatch(r"[a-z0-9-]+", options.machine_type):
        raise ValueError("--machine-type must name a Vertex machine type")
    if not re.fullmatch(r"NVIDIA_[A-Z0-9_]+", options.accelerator_type):
        raise ValueError("--accelerator-type must be a Vertex NVIDIA GPU enum")

    spec: dict[str, object] = {
        "scheduling": {
            "timeout": f"{options.timeout_seconds}s",
            "strategy": options.strategy,
        },
        "workerPoolSpecs": [
            {
                "replicaCount": 1,
                "machineSpec": {
                    "machineType": options.machine_type,
                    "acceleratorType": options.accelerator_type,
                    "acceleratorCount": 1,
                },
                "containerSpec": {
                    "imageUri": options.image_uri,
                    "args": _worker_args(options),
                },
            }
        ],
    }
    if options.service_account is not None:
        spec["serviceAccount"] = options.service_account
    return spec


def main(argv: list[str] | None = None) -> int:
    """Validate a run manifest and emit a ready-to-read CustomJobSpec as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Repository root")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument(
        "--image-uri", required=True, help="Trainer image pinned by digest"
    )
    parser.add_argument("--machine-type", required=True, help="Vertex VM machine type")
    parser.add_argument(
        "--accelerator-type", required=True, help="Vertex GPU accelerator type"
    )
    parser.add_argument("--timeout-seconds", required=True, type=int)
    parser.add_argument("--strategy", choices=("STANDARD", "SPOT"), default="STANDARD")
    parser.add_argument("--service-account", help="Optional Vertex workload identity")
    parser.add_argument("--data-uri", required=True, help="Arrow dataset GCS prefix")
    parser.add_argument("--teacher-uri", required=True, help="Teacher model GCS prefix")
    parser.add_argument("--student-uri", required=True, help="Student base GCS prefix")
    parser.add_argument(
        "--output-uri", required=True, help="Fresh checkpoint GCS prefix"
    )
    try:
        spec = _job_spec(parser.parse_args(argv))
    except (LaunchError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(spec, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
