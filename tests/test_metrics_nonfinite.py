# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — a NaN or infinite observation never breaks the metrics
"""A non-finite observation is counted, not summed, and the metrics still render.

A histogram's sum covers its whole lifetime. One NaN or infinite observation in
it made the sum, the mean and Prometheus ``_sum`` NaN or infinite for good, and
``/v1/metrics``, which renders JSON without NaN, answered 500 until the process
restarted. Now such an observation is counted in its bucket and in a
``nonfinite`` count, and kept out of the sum and the quantile window.
"""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from director_ai.core.config import DirectorConfig
from director_ai.core.metrics import MetricsCollector, metrics
from director_ai.server import create_app

_NAME = "coherence_score"
_BAD = (math.nan, math.inf, -math.inf)


def _histogram(collector: MetricsCollector) -> dict[str, object]:
    """Return the structured view of the test histogram."""
    view = collector.get_metrics()["histograms"][_NAME]
    assert isinstance(view, dict)
    return view


def test_a_nonfinite_observation_is_counted_not_summed() -> None:
    """Two finite and three non-finite values: the sum and mean are the finite ones'."""
    collector = MetricsCollector()
    for value in (0.25, 0.75, *_BAD):
        collector.observe(_NAME, value)

    view = _histogram(collector)

    assert view["count"] == 5
    assert view["nonfinite"] == 3
    assert view["total"] == pytest.approx(1.0)
    assert view["mean"] == pytest.approx(0.5)
    assert view["retained"] == 2
    for quantile in ("p50", "p90", "p99"):
        reported = view[quantile]
        assert isinstance(reported, float)
        assert math.isfinite(reported)


def test_prometheus_sum_stays_finite_and_the_count_is_exposed() -> None:
    """``_sum`` is finite and ``_nonfinite_total`` says how many were dropped."""
    collector = MetricsCollector()
    collector.observe(_NAME, 0.5)
    collector.observe(_NAME, math.nan)

    text = collector.prometheus_format()

    assert f"director_ai_{_NAME}_sum 0.5" in text
    assert f"# TYPE director_ai_{_NAME}_nonfinite_total counter" in text
    assert f"director_ai_{_NAME}_nonfinite_total 1" in text
    assert f'director_ai_{_NAME}_bucket{{le="+Inf"}} 2' in text


def test_the_real_route_answers_after_nan_and_infinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``/v1/metrics`` and its Prometheus form answer 200 after bad observations."""
    monkeypatch.setenv("DIRECTOR_FORCE_CPU", "1")
    metrics.reset()
    config = DirectorConfig.from_profile("fast")
    config.metrics_require_auth = False
    config.rate_limit_rpm = 0
    config.use_nli = False
    for value in _BAD:
        metrics.observe(_NAME, value)
    metrics.observe(_NAME, 0.5)
    try:
        with TestClient(create_app(config)) as client:
            json_view = client.get("/v1/metrics")
            prometheus = client.get("/v1/metrics/prometheus")
    finally:
        metrics.reset()

    assert json_view.status_code == 200, json_view.text
    assert json_view.json()["histograms"][_NAME]["nonfinite"] == 3
    assert prometheus.status_code == 200
    assert f"director_ai_{_NAME}_sum 0.5" in prometheus.text


def test_reset_forgets_the_nonfinite_count() -> None:
    """After a reset the histogram counts no non-finite observation."""
    collector = MetricsCollector()
    collector.observe(_NAME, math.nan)
    collector.reset()
    collector.observe(_NAME, 0.5)

    assert _histogram(collector)["nonfinite"] == 0
