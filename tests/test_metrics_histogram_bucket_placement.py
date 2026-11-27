# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — histogram observations land in the right Prometheus bucket
"""Every observation is counted in each ``le`` bucket whose bound it does not exceed.

The histogram finds an observation's bucket by bisection over its bounds. These
tests read the buckets from the Prometheus exposition and compare them with
the definition: the ``le="b"`` count is the number of observations ``<= b``,
and ``+Inf`` counts all of them. Values on, just below and just above every
bound, negative values, zero, both infinities, NaN and a seeded random sample
are checked on two of the collector's real histograms.
"""

from __future__ import annotations

import math
import random
import re

import pytest

from director_ai.core.metrics import (
    BATCH_SIZE_BUCKETS,
    COHERENCE_SCORE_BUCKETS,
    MetricsCollector,
)

HISTOGRAMS = {
    "coherence_score": COHERENCE_SCORE_BUCKETS,
    "batch_size": BATCH_SIZE_BUCKETS,
}


def _exposed_buckets(text: str, name: str) -> dict[str, int]:
    """Return the ``le`` bucket counts of one histogram from the exposition."""
    pattern = rf'^director_ai_{re.escape(name)}_bucket{{le="([^"]+)"}} (\d+)$'
    return {le: int(count) for le, count in re.findall(pattern, text, re.MULTILINE)}


def _expected(values: list[float], bounds: tuple[float, ...]) -> dict[str, int]:
    """Return the buckets by their definition: observations not above each bound."""
    counts = {
        str(bound): sum(1 for value in values if value <= bound) for bound in bounds
    }
    counts["+Inf"] = len(values)
    return counts


def _edges(bounds: tuple[float, ...]) -> list[float]:
    """Return each bound, its neighbours, zero, negatives and the extremes."""
    values: list[float] = [0.0, -1.0, -1e300, 1e300, -math.inf, math.inf, math.nan]
    for bound in bounds:
        values += [
            float(bound),
            math.nextafter(float(bound), -math.inf),
            math.nextafter(float(bound), math.inf),
        ]
    return values


@pytest.mark.parametrize("name", sorted(HISTOGRAMS))
def test_edge_values_land_in_their_buckets(name: str) -> None:
    """Values on and around every bound, and the special values, are placed right."""
    bounds = HISTOGRAMS[name]
    values = _edges(bounds)
    collector = MetricsCollector()
    for value in values:
        collector.observe(name, value)
    assert _exposed_buckets(collector.prometheus_format(), name) == _expected(
        values, bounds
    )


@pytest.mark.parametrize("name", sorted(HISTOGRAMS))
def test_a_random_sample_lands_in_its_buckets(name: str) -> None:
    """A seeded sample spread over and beyond the bounds is placed right."""
    bounds = HISTOGRAMS[name]
    rng = random.Random(20261126)
    top = float(bounds[-1]) * 1.5
    values = [rng.uniform(-0.1 * top, top) for _ in range(2000)]
    collector = MetricsCollector()
    for value in values:
        collector.observe(name, value)
    assert _exposed_buckets(collector.prometheus_format(), name) == _expected(
        values, bounds
    )


def test_nan_and_positive_infinity_count_only_in_the_open_bucket() -> None:
    """NaN and +inf exceed every bound; -inf is within every bound."""
    collector = MetricsCollector()
    for value in (math.nan, math.inf, -math.inf):
        collector.observe("coherence_score", value)
    buckets = _exposed_buckets(collector.prometheus_format(), "coherence_score")
    assert buckets.pop("+Inf") == 3
    assert set(buckets.values()) == {1}
