# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — histogram totals that never fall when the sample window trims
"""Witnesses that a histogram's count, sum and buckets cover every observation.

The histogram keeps a bounded window of recent samples for its quantiles.
When that window overflows it drops its older half. Prometheus reads
``_count``, ``_sum`` and ``_bucket`` as cumulative counters, so a drop
there reads as a process restart. These tests pin the lifetime totals,
the retained window, and the bucket and window contracts.
"""

from __future__ import annotations

import math
import re

import pytest

from director_ai.core.metrics import MetricsCollector, _Histogram


def _exposed(text: str, series: str) -> float:
    """Return the value of one exposition line, ``series`` written in full."""
    match = re.search(rf"^{re.escape(series)} (\S+)$", text, flags=re.MULTILINE)
    assert match is not None, f"{series} is not exposed"
    return float(match.group(1))


def test_count_sum_and_buckets_cover_every_observation_after_the_window_trims() -> None:
    """Nine observations through a four-sample window are all still counted."""
    histogram = _Histogram(buckets=(1.0, 2.0), max_samples=4)
    values = [0.5, 1.5, 2.5] * 3
    for value in values:
        histogram.observe(value)

    assert histogram.count == 9
    assert histogram.total == pytest.approx(sum(values))
    assert histogram.bucket_counts() == {"le_1.0": 3, "le_2.0": 6, "le_+Inf": 9}
    assert histogram.retained <= 4


def test_prometheus_count_and_buckets_never_fall_across_a_trim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every scrape after an observation shows one more, through two trims."""
    collector = MetricsCollector()
    monkeypatch.setitem(
        collector._histograms,
        "coherence_score",
        _Histogram(buckets=(0.5,), max_samples=4),
    )
    for observed in range(1, 11):
        collector.observe("coherence_score", 0.25 if observed % 2 else 0.75)
        text = collector.prometheus_format()
        assert _exposed(text, "director_ai_coherence_score_count") == observed
        assert (
            _exposed(text, 'director_ai_coherence_score_bucket{le="+Inf"}') == observed
        )
        assert _exposed(text, 'director_ai_coherence_score_bucket{le="0.5"}') == (
            (observed + 1) // 2
        )
        assert _exposed(text, "director_ai_coherence_score_sum") == pytest.approx(
            0.25 * ((observed + 1) // 2) + 0.75 * (observed // 2)
        )


def test_get_metrics_reports_the_lifetime_count_and_the_retained_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The JSON count is lifetime; quantiles and ``retained`` describe the window."""
    collector = MetricsCollector()
    monkeypatch.setitem(
        collector._histograms, "batch_size", _Histogram(buckets=(10.0,), max_samples=4)
    )
    for value in range(10):
        collector.observe("batch_size", float(value))

    snapshot = collector.get_metrics()["histograms"]["batch_size"]
    assert snapshot["count"] == 10
    assert snapshot["total"] == pytest.approx(45.0)
    assert snapshot["mean"] == pytest.approx(4.5)
    assert 1 <= snapshot["retained"] <= 4
    assert snapshot["p50"] >= 6.0


def test_reset_zeroes_the_lifetime_totals_and_the_window() -> None:
    """After ``reset`` the histogram reads as freshly created."""
    collector = MetricsCollector()
    for value in (0.1, 0.9, 5.0):
        collector.observe("review_duration_seconds", value)

    collector.reset()

    histogram = collector._histograms["review_duration_seconds"]
    assert histogram.count == 0
    assert histogram.total == 0.0
    assert histogram.retained == 0
    assert set(histogram.bucket_counts().values()) == {0}
    assert (
        collector.get_metrics()["histograms"]["review_duration_seconds"]["mean"] == 0.0
    )


def test_a_value_on_a_bound_counts_in_that_bucket() -> None:
    """Buckets are ``le``: a value equal to a bound is inside it."""
    histogram = _Histogram(buckets=(1.0, 2.0))
    histogram.observe(1.0)
    histogram.observe(2.0)

    assert histogram.bucket_counts() == {"le_1.0": 1, "le_2.0": 2, "le_+Inf": 2}


def test_a_nan_observation_lands_only_in_the_inf_bucket() -> None:
    """``+Inf`` always equals the count; NaN is in no finite bucket."""
    histogram = _Histogram(buckets=(1.0, 2.0))
    histogram.observe(math.nan)

    assert histogram.count == 1
    assert histogram.bucket_counts() == {"le_1.0": 0, "le_2.0": 0, "le_+Inf": 1}


@pytest.mark.parametrize(
    "buckets", [(1.0, 0.5), (0.5, 0.5), (0.1, math.nan), (math.nan,)]
)
def test_bucket_bounds_must_strictly_increase(buckets: tuple[float, ...]) -> None:
    """Unordered, repeated or NaN bounds would make the cumulative counts wrong."""
    with pytest.raises(ValueError, match="strictly increasing"):
        _Histogram(buckets=buckets)


@pytest.mark.parametrize("max_samples", [0, 1, -5])
def test_the_window_must_hold_at_least_two_samples(max_samples: int) -> None:
    """A window of one would keep ``[-0:]``, every sample, and never trim."""
    with pytest.raises(ValueError, match="max_samples"):
        _Histogram(max_samples=max_samples)


def test_a_two_sample_window_trims_to_its_newest_sample() -> None:
    """The smallest allowed window still bounds the retained samples."""
    histogram = _Histogram(buckets=(1.0,), max_samples=2)
    for value in (0.1, 0.2, 0.3, 0.4, 0.5):
        histogram.observe(value)

    assert histogram.count == 5
    assert histogram.quantile(1.0) == pytest.approx(0.5)
    assert histogram.retained <= 2
