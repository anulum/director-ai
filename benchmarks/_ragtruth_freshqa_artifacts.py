# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — RAGTruth and FreshQA benchmark artifacts
"""Identify and validate the current combined benchmark outputs."""

from __future__ import annotations

import json
from pathlib import Path

from benchmarks.freshqa_eval import REFERENCE_NLI_RESULTS_FILE

RAGTRUTH_GROUNDED_RESULTS_FILE = "ragtruth_grounded_nli_results.json"
RAGTRUTH_GROUNDED_PROTOCOL = "RAGTruth-Grounded-NLI"
RAGTRUTH_FRESHQA_FILES = (
    RAGTRUTH_GROUNDED_RESULTS_FILE,
    REFERENCE_NLI_RESULTS_FILE,
)


def validate_ragtruth_freshqa_outputs(directory: Path) -> str:
    """Check both model-backed reports before offering evidence for upload."""
    required_fields = (
        {"benchmark": RAGTRUTH_GROUNDED_PROTOCOL},
        {"evaluation_protocol": "freshqa-reference-approval", "backend": "nli"},
    )
    for name, fields in zip(RAGTRUTH_FRESHQA_FILES, required_fields, strict=True):
        path = directory / name
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return f"ragtruth_vertex: missing result file {name}"
        except (OSError, ValueError):
            return f"ragtruth_vertex: unreadable result file {name}"
        if not isinstance(result, dict) or any(
            result.get(key) != value for key, value in fields.items()
        ):
            return f"ragtruth_vertex: invalid result protocol for {name}"
        total = result.get("total")
        if type(total) is not int or total < 1:
            return f"ragtruth_vertex: invalid sample count for {name}"
    return ""
