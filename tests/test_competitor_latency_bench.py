# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — competitor latency benchmark harness tests

"""Offline tests for the competitor guard-latency benchmark.

The statistics, the cross-venv subprocess runner, and the in-process Director-AI
timing are exercised without any competitor library: the subprocess paths are
driven through ``sys.executable`` with self-contained snippets, so absence,
non-zero exit, and unparsable output all resolve to a recorded ``available:
false`` rather than a crash or a fabricated number.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from benchmarks import competitor_latency_bench
from benchmarks.competitor_latency_bench import (
    WORKLOAD,
    _run_competitor,
    _runtime_metadata,
    run_benchmark,
    summarise,
    time_director_ai,
)

# --------------------------------------------------------------------------- #
# summarise                                                                   #
# --------------------------------------------------------------------------- #


def test_summarise_empty_is_zero_n() -> None:
    """An empty sample publishes only the zero count."""
    assert summarise([]) == {"n": 0}


def test_summarise_single_value() -> None:
    """All bounds equal the only sample."""
    s = summarise([4.0])
    assert s["n"] == 1
    assert s["p50_ms"] == 4.0
    assert s["min_ms"] == s["max_ms"] == 4.0


def test_summarise_orders_and_computes_percentiles() -> None:
    """Unsorted samples produce the same ordered summary."""
    s = summarise([5.0, 1.0, 3.0, 2.0, 4.0])
    assert s["n"] == 5
    assert s["p50_ms"] == 3.0
    assert s["min_ms"] == 1.0
    assert s["max_ms"] == 5.0
    assert s["mean_ms"] == 3.0
    assert s["p95_ms"] == 5.0  # index min(4, int(0.95*5)=4) -> last element


# --------------------------------------------------------------------------- #
# _run_competitor (cross-venv subprocess runner)                              #
# --------------------------------------------------------------------------- #


def test_run_competitor_parses_json_from_snippet() -> None:
    """The runner preserves JSON from the competitor process."""
    snippet = 'import json; print(json.dumps({"available": True, "n": 7}))'
    out = _run_competitor(sys.executable, snippet)
    assert out == {"available": True, "n": 7}


def test_run_competitor_missing_python_is_unavailable() -> None:
    """A missing interpreter has an explanatory unavailable result."""
    out = _run_competitor("/no/such/python/binary", "print(1)")
    assert out["available"] is False
    reason = out["reason"]
    assert isinstance(reason, str)
    assert "not found" in reason


def test_run_competitor_nonzero_exit_is_unavailable() -> None:
    """A nonzero process exit explains unavailability."""
    out = _run_competitor(sys.executable, "import sys; sys.exit(3)")
    assert out["available"] is False
    reason = out["reason"]
    assert isinstance(reason, str)
    assert "exit 3" in reason


def test_run_competitor_unparsable_output_is_unavailable() -> None:
    """Malformed process output explains unavailability."""
    out = _run_competitor(sys.executable, 'print("definitely not json")')
    assert out["available"] is False
    reason = out["reason"]
    assert isinstance(reason, str)
    assert "unparsable" in reason


def test_run_competitor_takes_last_stdout_line() -> None:
    """Warmup chatter does not obscure the final result."""
    snippet = (
        'print("warmup noise"); import json; print(json.dumps({"available": True}))'
    )
    out = _run_competitor(sys.executable, snippet)
    assert out == {"available": True}


def test_run_competitor_disables_external_telemetry() -> None:
    """The competitor process receives the telemetry opt-outs."""
    snippet = (
        "import json, os; "
        "print(json.dumps({"
        "'guardrails': os.environ.get('GUARDRAILS_DISABLE_TELEMETRY'), "
        "'otel': os.environ.get('OTEL_SDK_DISABLED')"
        "}))"
    )
    out = _run_competitor(sys.executable, snippet)
    assert out == {"guardrails": "true", "otel": "true"}


def test_runtime_metadata_records_local_regression_boundary() -> None:
    """The record describes the actual interpreter, host and command."""
    meta = _runtime_metadata(repeats=3, competitor_python="/tmp/competitor-python")
    assert meta["benchmark_isolation"] == "non_isolated_local_regression"
    assert meta["python_executable"] == sys.executable
    assert meta["competitor_python"] == "/tmp/competitor-python"
    command = meta["command"]
    assert isinstance(command, list)
    assert command[-3:] == [
        "3",
        "--competitor-python",
        "/tmp/competitor-python",
    ]
    assert "generated_at_utc" in meta
    assert "platform" in meta
    assert "hostname" in meta
    assert "hardware_model" in meta
    assert "baseboard_model" in meta
    assert "cpu_model" in meta


# --------------------------------------------------------------------------- #
# time_director_ai (in-process, local, no model)                              #
# --------------------------------------------------------------------------- #


def test_time_director_ai_runs_locally() -> None:
    """The heuristic measures one real local review per workload pair."""
    result = time_director_ai(repeats=2)
    assert result["available"] is True
    assert result["framework"] == "director-ai"
    assert result["makes_local_grounding_decision"] is True
    assert result["n"] == 2 * len(WORKLOAD)
    p50 = result["p50_ms"]
    assert isinstance(p50, (int, float))
    assert p50 >= 0.0


# --------------------------------------------------------------------------- #
# run_benchmark (Director real; competitors point at a missing venv)          #
# --------------------------------------------------------------------------- #


def test_run_benchmark_degrades_when_competitor_python_absent() -> None:
    """A missing competitor interpreter leaves the local timing available."""
    result = run_benchmark(repeats=1, competitor_python="/no/such/python")
    by = {f["framework"]: f for f in result["frameworks"]}
    assert result["schema_version"] == 2
    assert result["metadata"]["benchmark_isolation"] == "non_isolated_local_regression"
    assert result["workload_pairs"] == len(result["workload"]) == len(WORKLOAD)
    assert by["director-ai"]["available"] is True
    assert by["guardrails-ai"]["available"] is False
    assert by["nemo-guardrails"]["available"] is False
    # The honesty caveat is always recorded.
    assert "not LLM latency" in result["caveat"]
    assert by["nemo-guardrails"]["makes_local_grounding_decision"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("p50_ms", True),
        ("p50_ms", False),
        ("p95_ms", True),
        ("p95_ms", False),
        ("mean_ms", True),
        ("mean_ms", False),
        ("p50_ms", "invalid"),
    ],
)
def test_main_keeps_last_report_when_competitor_metrics_are_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, field: str, value: bool | str
) -> None:
    """A malformed competitor subprocess report cannot replace a valid report."""
    report = tmp_path / "competitor_guard_latency.json"
    prior = json.dumps(run_benchmark(repeats=1, competitor_python=None))
    report.write_text(prior, encoding="utf-8")
    monkeypatch.setattr(competitor_latency_bench, "RESULTS_DIR", tmp_path)
    payload: dict[str, object] = {
        "available": True,
        "p50_ms": 1.0,
        "p95_ms": 1.0,
        "mean_ms": 1.0,
    }
    payload[field] = value
    malformed = json.dumps(payload)
    snippet = f"print({malformed!r})".replace("{", "{{").replace("}", "}}")
    monkeypatch.setattr(competitor_latency_bench, "_GUARDRAILS_SNIPPET", snippet)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "competitor_latency_bench",
            "--repeats",
            "1",
            "--competitor-python",
            sys.executable,
        ],
    )

    with pytest.raises(TypeError, match="Invalid latency metrics from guardrails-ai"):
        competitor_latency_bench.main()

    assert report.read_text(encoding="utf-8") == prior
