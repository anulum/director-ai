#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - Lite Scorer v2 held-out dataset builder
"""Build the Lite Scorer v2 held-out evaluation cohort and its manifest.

The builder reads a saved evaluation dataset whose NLI labels follow the
canonical class order, projects each row to a supported or unsupported
label, and draws a seeded cohort with equal label counts and at least the
requested number of distinct sources. It writes the cohort as JSON Lines
and a TOML manifest that records the selection parameters, the label and
source counts and the SHA-256 of the written rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.distillation_selection import require_nli_label_order

DEFAULT_SOURCE = Path("training/data/eval")
DEFAULT_OUTPUT = Path("benchmarks/heldout/lite_scorer_v2.jsonl")
DEFAULT_MANIFEST = Path("benchmarks/heldout/lite_scorer_v2.manifest.toml")


@dataclass(frozen=True)
class HeldoutBuildConfig:
    """Parameters and destinations of one held-out cohort build.

    Attributes
    ----------
    target_rows : int
        Number of rows to select; it must be even so both labels get half.
    seed : int
        Seed of the random generator that draws the cohort.
    min_sources : int
        Minimum number of distinct sources the cohort must contain.
    output : Path
        Destination of the JSON Lines cohort.
    manifest : Path
        Destination of the TOML manifest.
    source_dataset : str
        Name of the source dataset recorded in the manifest.
    """

    target_rows: int
    seed: int
    min_sources: int
    output: Path
    manifest: Path
    source_dataset: str


def _normalise_row(
    raw: dict[str, Any], row_number: int
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validate a source row before projecting its NLI class to a binary label."""
    errors: list[str] = []
    premise = raw.get("premise")
    hypothesis = raw.get("hypothesis")
    label = raw.get("label")
    source = raw.get("source")
    if not isinstance(premise, str) or not premise.strip():
        errors.append(f"row {row_number}: premise must be a non-empty string")
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        errors.append(f"row {row_number}: hypothesis must be a non-empty string")
    if not isinstance(source, str) or not source.strip():
        errors.append(f"row {row_number}: source must be a non-empty string")
    if type(label) is not int or not 0 <= label <= 2:
        errors.append(f"row {row_number}: label must be one of 0, 1, or 2")
    if errors:
        return None, errors
    return (
        {
            "premise": premise,
            "hypothesis": hypothesis,
            "label": label == 0,
            "source": cast("str", source).strip(),
            "source_label": label,
        },
        [],
    )


def _validate_selection_request(
    rows: list[dict[str, Any]],
    target_rows: int,
    min_sources: int,
) -> list[str]:
    errors: list[str] = []
    if target_rows < 2:
        errors.append("target_rows must be at least 2")
    if target_rows % 2 != 0:
        errors.append("target_rows must be even for balanced labels")
    if min_sources < 1:
        errors.append("min_sources must be positive")
    if not rows:
        errors.append("source rows must not be empty")
    return errors


def _index_rows_by_source(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    """Group row positions by source within a single label."""
    indices_by_source: dict[str, list[int]] = {}
    for index, row in enumerate(rows):
        indices_by_source.setdefault(row["source"], []).append(index)
    return indices_by_source


def _sample_with_source_floor(
    supported: list[dict[str, Any]],
    unsupported: list[dict[str, Any]],
    per_label: int,
    min_sources: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample a balanced cohort after reserving slots for distinct sources."""
    label_rows = (supported, unsupported)
    groups = (_index_rows_by_source(supported), _index_rows_by_source(unsupported))
    reserved_sources: list[list[str]] = []
    needed = min_sources
    # Reserve exclusive sources first because shared sources can fill either label.
    for matching, opposite in (groups, groups[::-1]):
        exclusive = sorted(matching.keys() - opposite.keys())
        reserved = rng.sample(exclusive, min(needed, per_label, len(exclusive)))
        reserved_sources.append(reserved)
        needed -= len(reserved)

    shared = sorted(groups[0].keys() & groups[1].keys())
    supported_slots = per_label - len(reserved_sources[0])
    open_slots = range(2 * per_label - sum(map(len, reserved_sources)))
    if needed > min(len(shared), len(open_slots)):
        return []
    for source, slot in zip(
        rng.sample(shared, needed), rng.sample(open_slots, needed), strict=True
    ):
        label_index = 0 if slot < supported_slots else 1
        reserved_sources[label_index].append(source)

    selected: list[dict[str, Any]] = []
    for rows, group, reserved in zip(label_rows, groups, reserved_sources, strict=True):
        indices = [rng.choice(group[source]) for source in reserved]
        taken = set(indices)
        available = [index for index in range(len(rows)) if index not in taken]
        indices.extend(rng.sample(available, per_label - len(indices)))
        selected.extend(rows[index] for index in indices)
    return selected


def select_lite_scorer_v2_heldout_rows(
    rows: Iterable[dict[str, Any]],
    *,
    target_rows: int,
    seed: int,
    min_sources: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Select a balanced cohort from rows in the canonical NLI label order."""
    try:
        require_nli_label_order(rows)
    except ValueError as exc:
        return [], [str(exc)]

    raw_rows = list(rows)
    errors = _validate_selection_request(raw_rows, target_rows, min_sources)
    if errors:
        return [], errors

    normalised: list[dict[str, Any]] = []
    for row_number, raw in enumerate(raw_rows, 1):
        row, row_errors = _normalise_row(raw, row_number)
        if row_errors:
            return [], row_errors
        if row is not None:
            normalised.append(row)

    sources = {row["source"] for row in normalised}
    if len(sources) < min_sources:
        return [], [f"source rows must contain at least {min_sources} distinct sources"]

    supported = [row for row in normalised if row["label"] is True]
    unsupported = [row for row in normalised if row["label"] is False]
    per_label = target_rows // 2
    if len(supported) < per_label:
        return [], [
            f"source rows contain {len(supported)} supported rows; need {per_label}"
        ]
    if len(unsupported) < per_label:
        return [], [
            f"source rows contain {len(unsupported)} unsupported rows; need {per_label}"
        ]

    rng = random.Random(seed)
    selected = rng.sample(supported, per_label) + rng.sample(unsupported, per_label)
    if len({row["source"] for row in selected}) < min_sources:
        selected = _sample_with_source_floor(
            supported, unsupported, per_label, min_sources, rng
        )
        if not selected:
            return [], [
                f"selected rows must contain at least {min_sources} distinct sources"
            ]
    rng.shuffle(selected)
    return selected, []


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _render_manifest(
    config: HeldoutBuildConfig, rows: list[dict[str, Any]], sha256: str
) -> str:
    labels = Counter(row["label"] for row in rows)
    sources = Counter(str(row["source"]) for row in rows)
    source_lines = [
        f"{json.dumps(source)} = {count}" for source, count in sorted(sources.items())
    ]
    # REUSE-IgnoreStart
    header = [
        "# SPDX-License-Identifier: Apache-2.0",
        "# Commercial licence available",
        "# Concepts 1996-2026 Miroslav Sotek. All rights reserved.",
        "# Code 2020-2026 Miroslav Sotek. All rights reserved.",
        "# ORCID: 0009-0009-3560-0851",
        "# Contact: www.anulum.li | protoscience@anulum.li",
        "# Director-Class AI - Lite Scorer v2 held-out dataset manifest",
        "",
    ]
    # REUSE-IgnoreEnd
    fields = [
        'schema_version = "1.0.0"',
        'dataset_id = "lite-scorer-v2-heldout"',
        f"source_dataset = {_toml_string(config.source_dataset)}",
        f"output = {_toml_string(config.output.as_posix())}",
        f"rows = {len(rows)}",
        f"supported_rows = {labels[True]}",
        f"unsupported_rows = {labels[False]}",
        f"seed = {config.seed}",
        f"min_sources = {config.min_sources}",
        f"sha256 = {_toml_string(sha256)}",
        "",
        "[source_counts]",
        *source_lines,
    ]
    return "\n".join(header + fields) + "\n"


def build_lite_scorer_v2_heldout_from_rows(
    rows: Iterable[dict[str, Any]],
    config: HeldoutBuildConfig,
) -> list[str]:
    """Select a held-out cohort from rows and write it with its manifest.

    Parameters
    ----------
    rows : Iterable[dict[str, Any]]
        Source rows in the canonical NLI label order.
    config : HeldoutBuildConfig
        Selection parameters and output destinations.

    Returns
    -------
    list[str]
        Validation errors; empty when the cohort and manifest were written.
        Nothing is written when an error is returned.
    """
    selected, errors = select_lite_scorer_v2_heldout_rows(
        rows,
        target_rows=config.target_rows,
        seed=config.seed,
        min_sources=config.min_sources,
    )
    if errors:
        return errors
    config.output.parent.mkdir(parents=True, exist_ok=True)
    config.manifest.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in selected)
    config.output.write_text(payload, encoding="utf-8")
    digest = _sha256(config.output)
    config.manifest.write_text(
        _render_manifest(config, selected, digest),
        encoding="utf-8",
    )
    return []


def _load_hf_eval_rows(path: Path) -> Iterable[dict[str, Any]]:
    """Keep the Arrow dataset and its metadata available for selection."""
    from datasets import load_from_disk

    return cast("Iterable[dict[str, Any]]", load_from_disk(str(path)))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--target-rows", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260518)
    parser.add_argument("--min-sources", type=int, default=5)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Build the held-out cohort from the command line.

    Parameters
    ----------
    argv : list[str] | None
        Explicit arguments, or None to read the process command line.

    Returns
    -------
    int
        Zero when the cohort was written; one when the source dataset is
        missing or the selection is refused.
    """
    args = _build_parser().parse_args(argv)
    source = args.source
    if not source.exists():
        print(f"{source}: source dataset does not exist", file=sys.stderr)
        return 1
    rows = _load_hf_eval_rows(source)
    config = HeldoutBuildConfig(
        target_rows=args.target_rows,
        seed=args.seed,
        min_sources=args.min_sources,
        output=args.output,
        manifest=args.manifest,
        source_dataset=source.as_posix(),
    )
    errors = build_lite_scorer_v2_heldout_from_rows(rows, config)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"lite_scorer_v2_heldout_built rows={args.target_rows} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
