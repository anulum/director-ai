# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the benchmark comparison table reads each metric safely
"""The comparison table prints each metric by kind, or refuses a malformed one.

``benchmarks.run_all`` prints one row per benchmark metric and one column per
model. A missing benchmark or metric is a dash; a false-positive rate is a
percentage and any other metric has four decimals. An entry that is not a
mapping, or a metric that is not a number, is a ``TypeError`` rather than a
crash inside the format string or a silent dash.
"""

from __future__ import annotations

import pytest

from benchmarks.run_all import _metric, _print_comparison_table

RESULTS: dict[str, dict[str, object]] = {
    "baseline": {
        "model": "baseline",
        "mnli_matched": {"accuracy": 0.9},
        "false_positive": {"false_positive_rate": 0.125},
        "total_time_seconds": 3.0,
    },
    "tuned": {"model": "tuned", "mnli_matched": {"accuracy": 1}},
}


def _cells(output: str, label: str) -> list[str]:
    """Return the stripped cells of the row whose label starts with ``label``."""
    row = next(line for line in output.splitlines() if line.startswith(f"| {label}"))
    return [cell.strip() for cell in row.split("|")[1:-1]]


def test_each_metric_is_printed_by_kind(capsys: pytest.CaptureFixture[str]) -> None:
    """Accuracy has four decimals, a false-positive rate is a percentage, a gap a dash."""
    _print_comparison_table(RESULTS)
    output = capsys.readouterr().out
    assert _cells(output, "Benchmark") == ["Benchmark", "baseline", "tuned"]
    assert _cells(output, "MNLI Matched Acc") == [
        "MNLI Matched Acc",
        "0.9000",
        "1.0000",
    ]
    assert _cells(output, "FP Rate") == ["FP Rate (lower=better)", "12.50%", "—"]
    assert _cells(output, "FEVER Dev F1") == ["FEVER Dev F1", "—", "—"]


def test_a_missing_benchmark_or_metric_is_none() -> None:
    """Absence is None; a present metric is returned as a float."""
    assert _metric({}, "fever_dev", "macro_f1") is None
    assert _metric({"fever_dev": {}}, "fever_dev", "macro_f1") is None
    assert _metric({"fever_dev": {"macro_f1": 1}}, "fever_dev", "macro_f1") == 1.0


@pytest.mark.parametrize(
    ("results", "message"),
    [
        ({"fever_dev": 0.5}, "fever_dev results are not a mapping"),
        ({"fever_dev": {"macro_f1": "0.5"}}, "fever_dev.macro_f1 is not a number"),
        ({"fever_dev": {"macro_f1": True}}, "fever_dev.macro_f1 is not a number"),
    ],
    ids=["entry", "text", "flag"],
)
def test_a_malformed_value_is_refused(results: dict[str, object], message: str) -> None:
    """A non-mapping entry, or a metric that is text or a flag, is a TypeError."""
    with pytest.raises(TypeError, match=message):
        _metric(results, "fever_dev", "macro_f1")
