# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — FreshQA source and snapshot identity
"""Read and identify the authors' FreshQA reference-answer CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import requests

FRESHQA_URL = (
    "https://docs.google.com/spreadsheets/d/"
    "1_8mi-yuK30mvoDJu1KQXD6ODem7MKMcIgVAwDSzJkjM/export?format=csv"
)
FRESHQA_SHA256 = "3769244f66bb2666fe5160c8cc235339b7c54c61fc88d360995aa91d4c904789"
FRESHQA_SPLITS = ("all", "dev", "test")
_FIELDS = ("id", "split", "question", "answer_0", "false_premise", "fact_type")


def add_freshqa_source_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose the same source selection in each FreshQA command."""
    parser.add_argument("--freshqa-csv", type=Path, help="Local FreshQA reference CSV")
    parser.add_argument("--freshqa-split", choices=FRESHQA_SPLITS, default="all")


@dataclass(frozen=True)
class FreshQAReference:
    """One upstream request, primary reference answer, and question metadata."""

    row_id: str
    split: str
    question: str
    answer: str
    false_premise: bool
    fact_type: str


@dataclass(frozen=True)
class FreshQASnapshot:
    """A selected set of references with the identity of the original CSV."""

    source: str
    sha256: str
    split: str
    references: tuple[FreshQAReference, ...]

    def provenance(self) -> dict[str, object]:
        """Describe the source and selected reference identifiers."""
        return {
            "source": self.source,
            "sha256": self.sha256,
            "split": self.split,
            "row_ids": [reference.row_id for reference in self.references],
        }


def _parse_references(data: bytes) -> list[FreshQAReference]:
    """Read the sheet's two-line preamble and validate its reference schema."""
    rows = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = next((row for row in rows if row and row[0] == "id"), [])
    if len(set(header)) != len(header) or not set(_FIELDS).issubset(header):
        raise ValueError("FreshQA CSV needs distinct columns: " + ", ".join(_FIELDS))
    indexes = [header.index(field) for field in _FIELDS]
    references: list[FreshQAReference] = []
    seen_ids: set[str] = set()
    for row in rows:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(
                f"FreshQA CSV row {rows.line_num} does not match its header"
            )
        row_id, split, question, answer, premise, fact_type = (
            row[index].strip() for index in indexes
        )
        if not all((row_id, question, answer, fact_type)):
            raise ValueError(
                f"FreshQA CSV row {rows.line_num} has an empty reference field"
            )
        if row_id in seen_ids:
            raise ValueError(f"FreshQA CSV row {rows.line_num} repeats a reference ID")
        split = split.lower()
        if split not in ("dev", "test") or premise not in ("TRUE", "FALSE"):
            raise ValueError(
                f"FreshQA CSV row {rows.line_num} has invalid question metadata"
            )
        seen_ids.add(row_id)
        references.append(
            FreshQAReference(
                row_id, split, question, answer, premise == "TRUE", fact_type
            )
        )
    return references


def load_freshqa_snapshot(
    csv_path: Path | None = None,
    *,
    split: str = "all",
    max_samples: int | None = None,
) -> FreshQASnapshot:
    """Read the pinned public snapshot or a supplied CSV using the same schema.

    The anonymous default must match the April 21, 2026 export byte for byte.
    For a local export the report records its basename and actual SHA-256.
    Selection preserves sheet order and applies the limit after the split.
    """
    if split not in FRESHQA_SPLITS:
        raise ValueError("FreshQA split must be all, dev, or test")
    if max_samples is not None and max_samples < 1:
        raise ValueError("FreshQA max_samples must be positive")
    if csv_path is None:
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(FRESHQA_URL, timeout=30)
            response.raise_for_status()
            data = response.content
        source = FRESHQA_URL
    else:
        data = csv_path.read_bytes()
        source = csv_path.name
    digest = hashlib.sha256(data).hexdigest()
    if csv_path is None and digest != FRESHQA_SHA256:
        raise ValueError(
            "FreshQA public export differs from the pinned snapshot. "
            "Supply a reviewed CSV explicitly."
        )
    try:
        rows = _parse_references(data)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError("FreshQA export is not a valid UTF-8 CSV") from exc
    selected = [row for row in rows if split == "all" or row.split == split][
        :max_samples
    ]
    if not selected:
        raise ValueError(f"FreshQA export has no rows for split {split!r}")
    return FreshQASnapshot(source, digest, split, tuple(selected))
