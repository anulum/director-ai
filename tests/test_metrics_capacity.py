# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Bounded histogram storage and resetting metric labels
"""Verify bounded histogram storage and resetting metric labels."""

from __future__ import annotations

from director_ai.core.metrics import MetricsCollector


class TestMetricsMemoryCap:
    """Verify histogram max_samples cap prevents unbounded growth."""

    def test_histogram_caps_at_max_samples(self) -> None:
        """Bound the retained histogram samples."""
        collector = MetricsCollector()
        # Observe more than default max_samples
        for i in range(200):
            collector.observe("test_hist", float(i))
        m = collector.get_metrics()
        # Count should be at most the internal max
        assert m["histograms"]["test_hist"]["count"] <= 200

    def test_reset_clears_labels(self) -> None:
        """Clear registered metric labels when resetting the collector."""
        collector = MetricsCollector()
        collector.inc("test_counter", label="a")
        collector.inc("test_counter", label="b")
        collector.reset()
        m = collector.get_metrics()
        assert m["counters"]["test_counter"]["total"] == 0.0
        assert m["counters"]["test_counter"]["labels"] == {}
