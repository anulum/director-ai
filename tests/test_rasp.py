# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — runtime self-protection tests

"""Multi-angle tests for behavioural runtime self-protection (RASP).

Covers the streaming robust detector (cold start, MAD scoring, the MAD-zero
mean-absolute-deviation fallback, the truly-constant baseline, validation) and
the monitor (severity bands ok/watch/alert, per-metric detectors, recent-anomaly
tracking, under_attack, tenant-safe serialisation, ProductionGuard wiring).
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable

import pytest

from director_ai.core.rasp import (
    AnomalyScore,
    RuntimeSelfProtection,
    StreamingRobustDetector,
)


class TestDetectorValidation:
    """Detector parameters are validated when it is built."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"window_size": 1}, "window_size"),
            ({"min_samples": 0}, "min_samples"),
            ({"min_samples": 999}, "min_samples"),
            ({"z_threshold": 0}, "z_threshold"),
        ],
    )
    def test_invalid_params_rejected(self, kwargs: dict[str, int], match: str) -> None:
        """Each out-of-range parameter is refused by name."""
        with pytest.raises(ValueError, match=match):
            StreamingRobustDetector(**kwargs)

    def test_z_threshold_exposed(self) -> None:
        """The configured z threshold is readable."""
        assert StreamingRobustDetector(z_threshold=4.0).z_threshold == 4.0


class TestDetectorScoring:
    """Robust z-scoring of one streaming metric."""

    def test_cold_start_records_without_judging(self) -> None:
        """Values before ``min_samples`` are recorded but never judged."""
        d = StreamingRobustDetector(min_samples=5)
        scores = [d.update(10.0) for _ in range(5)]
        assert all(s.cold_start for s in scores)
        assert all(not s.anomalous for s in scores)
        assert all(s.robust_z == 0.0 for s in scores)

    def test_in_range_value_not_flagged(self) -> None:
        """A value inside the observed range is no outlier, even with MAD zero."""
        d = StreamingRobustDetector(min_samples=5, z_threshold=3.5)
        for v in (10.0, 11.0, 9.0, 10.0, 10.0):
            d.update(v)
        # 11 is inside the observed range; the MAD-zero mean-AD fallback keeps it
        # from being scored as an infinite outlier.
        score = d.update(11.0)
        assert score.anomalous is False
        assert math.isfinite(score.robust_z)

    def test_spike_flagged(self) -> None:
        """A far spike is flagged with a z above the threshold."""
        d = StreamingRobustDetector(min_samples=5, z_threshold=3.5)
        for v in (10.0, 11.0, 9.0, 10.0, 10.0, 11.0):
            d.update(v)
        score = d.update(500.0)
        assert score.anomalous is True
        assert score.robust_z > 3.5

    def test_constant_baseline_deviation_is_infinite(self) -> None:
        """On a constant baseline an exact match scores zero, any deviation infinity."""
        d = StreamingRobustDetector(min_samples=4)
        for _ in range(4):
            d.update(5.0)
        assert d.update(5.0).robust_z == 0.0  # exact match
        assert d.update(6.0).robust_z == math.inf  # any deviation
        assert d.update(6.0).anomalous is True

    def test_mad_positive_path(self) -> None:
        """With a positive MAD the median scores zero."""
        d = StreamingRobustDetector(min_samples=8, z_threshold=3.5)
        for v in (10, 10, 10, 10, 12, 12, 12, 12):  # median 11, MAD 1
            d.update(v)
        score = d.update(11.0)
        assert score.robust_z == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize(
        "field", [field.name for field in dataclasses.fields(AnomalyScore)]
    )
    def test_score_is_frozen_dataclass(self, field: str) -> None:
        """No field of a score can be reassigned."""
        score = AnomalyScore(value=1.0, robust_z=0.0, anomalous=False, cold_start=True)
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(score, field, 2.0)


class TestMonitorValidation:
    """Monitor parameters and inputs are validated."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"watch_fraction": 0.0}, "watch_fraction"),
            ({"watch_fraction": 1.0}, "watch_fraction"),
            ({"recent_window": 0}, "recent_window"),
        ],
    )
    def test_invalid_params_rejected(
        self, kwargs: dict[str, float], match: str
    ) -> None:
        """Each out-of-range monitor parameter is refused by name."""
        build: Callable[..., RuntimeSelfProtection] = RuntimeSelfProtection
        with pytest.raises(ValueError, match=match):
            build(**kwargs)

    def test_empty_metric_rejected(self) -> None:
        """A blank metric name is refused."""
        with pytest.raises(ValueError, match="metric name"):
            RuntimeSelfProtection().observe("  ", 1.0)

    def test_under_attack_min_anomalies_validated(self) -> None:
        """``under_attack`` needs a threshold of at least one anomaly."""
        with pytest.raises(ValueError, match="min_anomalies"):
            RuntimeSelfProtection().under_attack(min_anomalies=0)


class TestMonitorSeverity:
    """Severity bands follow the robust z score."""

    def _primed(self) -> RuntimeSelfProtection:
        rasp = RuntimeSelfProtection(min_samples=8, z_threshold=3.5, watch_fraction=0.7)
        for v in (10, 10, 10, 10, 12, 12, 12, 12):  # median 11, MAD 1, scale ~1.4826
            rasp.observe("rate", v)
        return rasp

    def test_cold_start_is_ok(self) -> None:
        """A cold-start observation is ``ok``."""
        rasp = RuntimeSelfProtection(min_samples=8)
        verdict = rasp.observe("rate", 10.0)
        assert verdict.cold_start is True
        assert verdict.severity == "ok"

    def test_ok_band(self) -> None:
        """A value at the median is ``ok`` and not anomalous."""
        verdict = self._primed().observe("rate", 11.0)  # z ~ 0
        assert verdict.severity == "ok"
        assert verdict.anomalous is False

    def test_watch_band(self) -> None:
        """A z between the watch fraction and the threshold is ``watch``."""
        # z ~ 5 / 1.4826 = 3.37 -> above 0.7*3.5=2.45, below 3.5.
        verdict = self._primed().observe("rate", 16.0)
        assert verdict.severity == "watch"
        assert verdict.anomalous is False

    def test_alert_band(self) -> None:
        """A z above the threshold is an anomalous ``alert``."""
        verdict = self._primed().observe("rate", 100.0)
        assert verdict.severity == "alert"
        assert verdict.anomalous is True


class TestMonitorState:
    """Per-metric detectors, anomaly tracking and serialisation."""

    def test_per_metric_detectors(self) -> None:
        """Each metric gets its own detector, listed in sorted order."""
        rasp = RuntimeSelfProtection()
        rasp.observe("rate", 1.0)
        rasp.observe("payload_size", 1.0)
        rasp.observe("rate", 2.0)
        assert rasp.tracked_metrics == ("payload_size", "rate")

    def test_recent_anomaly_count_and_under_attack(self) -> None:
        """Escalating spikes count as recent anomalies and signal an attack."""
        rasp = RuntimeSelfProtection(min_samples=4, z_threshold=3.5)
        for v in (10.0, 10.0, 10.0, 10.0):
            rasp.observe("rate", v)
        # Escalating spikes each stay an outlier against the adapting baseline
        # (a same-valued sustained flood would be absorbed into the window).
        for spike in (1e3, 1e5, 1e7):
            rasp.observe("rate", spike)
        assert rasp.recent_anomaly_count >= 3
        assert rasp.under_attack(min_anomalies=3) is True

    def test_not_under_attack_when_calm(self) -> None:
        """Calm traffic does not signal an attack."""
        rasp = RuntimeSelfProtection(min_samples=4)
        for v in (10.0, 10.1, 9.9, 10.0, 10.05):
            rasp.observe("rate", v)
        assert rasp.under_attack() is False

    def test_verdict_to_dict_tenant_safe(self) -> None:
        """A serialised verdict carries only its own scoring fields."""
        verdict = RuntimeSelfProtection().observe("rate", 5.0)
        assert set(verdict.to_dict()) == {
            "metric",
            "value",
            "robust_z",
            "severity",
            "anomalous",
            "cold_start",
        }


class TestGuardWiring:
    """The production guard exposes the monitor."""

    def test_production_guard_exposes_rasp(self) -> None:
        """The guard builds one monitor on first use and caches it."""
        from director_ai.core.config import DirectorConfig
        from director_ai.guard import ProductionGuard

        guard = ProductionGuard(DirectorConfig(use_nli=False, llm_provider="mock"))
        rasp = guard.rasp
        assert isinstance(rasp, RuntimeSelfProtection)
        assert guard.rasp is rasp  # cached
        assert rasp.observe("rate", 1.0).cold_start is True
