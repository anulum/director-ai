# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Metrics & Observability Tests
"""Multi-angle tests for metrics collection and observability pipeline.

Covers: counter increments, histogram recording, latency tracking,
Prometheus export, OpenTelemetry spans, pipeline integration with
CoherenceScorer/Server, and performance documentation.
"""

import time

import pytest

from director_ai.core.metrics import MetricsCollector


@pytest.fixture
def collector() -> MetricsCollector:
    """Fresh MetricsCollector for each test."""
    return MetricsCollector()


class TestCounters:
    """Counter metric tests."""

    def test_increment(self, collector: MetricsCollector) -> None:
        """Two increments give a total of two."""
        collector.inc("reviews_total")
        collector.inc("reviews_total")
        m = collector.get_metrics()
        assert m["counters"]["reviews_total"]["total"] == 2.0

    def test_increment_by_amount(self, collector: MetricsCollector) -> None:
        """An increment by an amount adds that amount."""
        collector.inc("reviews_total", 5.0)
        m = collector.get_metrics()
        assert m["counters"]["reviews_total"]["total"] == 5.0

    def test_labeled_counter(self, collector: MetricsCollector) -> None:
        """Single-label series count apart and sum into the total."""
        collector.inc("halts_total", label="hard_limit")
        collector.inc("halts_total", label="hard_limit")
        collector.inc("halts_total", label="trend")
        m = collector.get_metrics()
        assert m["counters"]["halts_total"]["labels"]["hard_limit"] == 2.0
        assert m["counters"]["halts_total"]["labels"]["trend"] == 1.0
        assert m["counters"]["halts_total"]["total"] == 3.0

    def test_auto_create_counter(self, collector: MetricsCollector) -> None:
        """Incrementing an unknown counter creates it."""
        collector.inc("new_counter")
        m = collector.get_metrics()
        assert "new_counter" in m["counters"]

    def test_sector_policy_counter_is_stable_at_startup(
        self, collector: MetricsCollector
    ) -> None:
        """The sector-policy counter exists at zero before any finding."""
        m = collector.get_metrics()
        assert m["counters"]["sector_policy_findings_total"]["total"] == 0.0
        assert m["counters"]["sector_policy_findings_total"]["multi_labels"] == {}

    def test_http_request_counter_is_stable_at_startup(
        self, collector: MetricsCollector
    ) -> None:
        """The HTTP request counter exists at zero and is exported."""
        m = collector.get_metrics()
        assert m["counters"]["http_requests_total"]["total"] == 0.0
        assert m["counters"]["http_requests_total"]["multi_labels"] == {}
        assert "director_ai_http_requests_total 0.0" in collector.prometheus_format()


class TestHistograms:
    """Histogram metric tests."""

    def test_observe(self, collector: MetricsCollector) -> None:
        """Two observations give a count of two and their mean."""
        collector.observe("coherence_score", 0.85)
        collector.observe("coherence_score", 0.90)
        m = collector.get_metrics()
        h = m["histograms"]["coherence_score"]
        assert h["count"] == 2
        assert abs(h["mean"] - 0.875) < 1e-6

    def test_quantile(self, collector: MetricsCollector) -> None:
        """The median of ten evenly spaced scores is the fifth."""
        for v in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            collector.observe("coherence_score", v)
        m = collector.get_metrics()
        assert m["histograms"]["coherence_score"]["p50"] == 0.5
        assert collector._histograms["coherence_score"].quantile(0.9) == 0.9

    def test_empty_histogram(self, collector: MetricsCollector) -> None:
        """An empty histogram reports zero count, mean and quantile."""
        m = collector.get_metrics()
        h = m["histograms"]["coherence_score"]
        assert h["count"] == 0
        assert h["mean"] == 0.0
        assert collector._histograms["coherence_score"].quantile(0.5) == 0.0

    def test_auto_create_histogram(self, collector: MetricsCollector) -> None:
        """Observing an unknown histogram creates it."""
        collector.observe("custom_histogram", 42.0)
        m = collector.get_metrics()
        assert "custom_histogram" in m["histograms"]

    def test_empty_histogram_bucket_counts_still_expose_boundaries(self) -> None:
        """An empty histogram still exports every bucket at zero."""
        from director_ai.core.metrics import _Histogram

        histogram = _Histogram(buckets=(0.1, 0.5, 1.0))

        assert histogram.bucket_counts() == {
            "le_0.1": 0,
            "le_0.5": 0,
            "le_1.0": 0,
            "le_+Inf": 0,
        }


class TestGauges:
    """Gauge metric tests."""

    def test_set(self, collector: MetricsCollector) -> None:
        """Setting a gauge stores the value."""
        collector.gauge_set("active_requests", 5.0)
        m = collector.get_metrics()
        assert m["gauges"]["active_requests"] == 5.0

    def test_inc_dec(self, collector: MetricsCollector) -> None:
        """Two increments and one decrement leave one."""
        collector.gauge_inc("active_requests")
        collector.gauge_inc("active_requests")
        collector.gauge_dec("active_requests")
        m = collector.get_metrics()
        assert m["gauges"]["active_requests"] == 1.0

    def test_auto_create_gauge(self, collector: MetricsCollector) -> None:
        """Setting an unknown gauge creates it."""
        collector.gauge_set("custom_gauge", 3.14)
        m = collector.get_metrics()
        assert m["gauges"]["custom_gauge"] == 3.14

    def test_auto_create_gauge_on_inc_and_dec(
        self, collector: MetricsCollector
    ) -> None:
        """Incrementing or decrementing an unknown gauge creates it."""
        collector.gauge_inc("custom_inflight", 2.5)
        collector.gauge_dec("custom_backlog", 1.5)

        m = collector.get_metrics()

        assert m["gauges"]["custom_inflight"] == 2.5
        assert m["gauges"]["custom_backlog"] == -1.5


class TestTimer:
    """Timer context manager tests."""

    def test_timer_records_duration(self, collector: MetricsCollector) -> None:
        """The timer records one observation of at least the slept time."""
        with collector.timer("review_duration_seconds"):
            time.sleep(0.05)  # 50ms — safe for Windows timer resolution
        m = collector.get_metrics()
        h = m["histograms"]["review_duration_seconds"]
        assert h["count"] == 1
        assert h["mean"] >= 0.01  # At least 10ms


class TestPrometheusFormat:
    """Prometheus text exposition format tests."""

    def test_basic_format(self, collector: MetricsCollector) -> None:
        """Counters and gauges appear in the exposition text."""
        collector.inc("reviews_total", 3.0)
        collector.gauge_set("active_requests", 2.0)
        text = collector.prometheus_format()
        assert "director_ai_reviews_total 3.0" in text
        assert "director_ai_active_requests 2.0" in text

    def test_labeled_format(self, collector: MetricsCollector) -> None:
        """A single-label counter is exported with its reason label."""
        collector.inc("halts_total", label="hard_limit")
        text = collector.prometheus_format()
        assert 'director_ai_halts_total{reason="hard_limit"} 1.0' in text

    def test_histogram_buckets(self, collector: MetricsCollector) -> None:
        """A histogram exports its count, sum and buckets."""
        collector.observe("coherence_score", 0.5)
        text = collector.prometheus_format()
        assert "director_ai_coherence_score_count 1" in text
        assert "director_ai_coherence_score_sum 0.5" in text
        assert "director_ai_coherence_score_bucket" in text


class TestNewHistograms:
    """NLI / retrieval / chunked histogram registration and recording."""

    def test_nli_inference_histogram_registered(
        self, collector: MetricsCollector
    ) -> None:
        """The NLI inference histogram exists at startup."""
        assert "nli_inference_seconds" in collector._histograms

    def test_factual_retrieval_histogram_registered(
        self, collector: MetricsCollector
    ) -> None:
        """The retrieval histogram exists at startup."""
        assert "factual_retrieval_seconds" in collector._histograms

    def test_chunked_nli_histogram_registered(
        self, collector: MetricsCollector
    ) -> None:
        """The chunked NLI histogram exists at startup."""
        assert "chunked_nli_seconds" in collector._histograms

    def test_nli_inference_observe(self, collector: MetricsCollector) -> None:
        """An NLI inference observation is counted."""
        collector.observe("nli_inference_seconds", 0.042)
        m = collector.get_metrics()
        assert m["histograms"]["nli_inference_seconds"]["count"] == 1

    def test_factual_retrieval_observe(self, collector: MetricsCollector) -> None:
        """A retrieval observation is counted."""
        collector.observe("factual_retrieval_seconds", 0.008)
        m = collector.get_metrics()
        assert m["histograms"]["factual_retrieval_seconds"]["count"] == 1

    def test_chunked_nli_observe(self, collector: MetricsCollector) -> None:
        """A chunked NLI observation is counted."""
        collector.observe("chunked_nli_seconds", 1.5)
        m = collector.get_metrics()
        assert m["histograms"]["chunked_nli_seconds"]["count"] == 1

    def test_nli_inference_prometheus_format(self, collector: MetricsCollector) -> None:
        """The NLI inference histogram is exported with its count."""
        collector.observe("nli_inference_seconds", 0.042)
        text = collector.prometheus_format()
        assert "director_ai_nli_inference_seconds_bucket" in text
        assert "director_ai_nli_inference_seconds_count 1" in text

    def test_timer_records_to_new_histogram(self, collector: MetricsCollector) -> None:
        """The timer records into the chunked NLI histogram."""
        with collector.timer("chunked_nli_seconds"):
            time.sleep(0.05)
        m = collector.get_metrics()
        assert m["histograms"]["chunked_nli_seconds"]["count"] == 1
        assert m["histograms"]["chunked_nli_seconds"]["mean"] >= 0.01


class TestReset:
    """Reset functionality test."""

    def test_reset_clears_all(self, collector: MetricsCollector) -> None:
        """Reset zeroes counters, histograms and gauges."""
        collector.inc("reviews_total", 10.0)
        collector.observe("coherence_score", 0.9)
        collector.gauge_set("active_requests", 5.0)
        collector.reset()
        m = collector.get_metrics()
        assert m["counters"]["reviews_total"]["total"] == 0.0
        assert m["histograms"]["coherence_score"]["count"] == 0
        assert m["gauges"]["active_requests"] == 0.0


class TestDisabledCollector:
    """MetricsCollector(enabled=False) is a no-op."""

    def test_inc_noop(self) -> None:
        """A disabled collector ignores increments."""
        c = MetricsCollector(enabled=False)
        c.inc("reviews_total", 100.0)
        m = c.get_metrics()
        assert m["counters"]["reviews_total"]["total"] == 0.0

    def test_observe_noop(self) -> None:
        """A disabled collector ignores observations."""
        c = MetricsCollector(enabled=False)
        c.observe("coherence_score", 0.99)
        m = c.get_metrics()
        assert m["histograms"]["coherence_score"]["count"] == 0

    def test_gauge_set_noop(self) -> None:
        """A disabled collector ignores gauge sets."""
        c = MetricsCollector(enabled=False)
        c.gauge_set("active_requests", 42.0)
        m = c.get_metrics()
        assert m["gauges"]["active_requests"] == 0.0

    def test_gauge_inc_dec_noop(self) -> None:
        """A disabled collector ignores gauge increments and decrements."""
        c = MetricsCollector(enabled=False)
        c.gauge_inc("active_requests", 10.0)
        c.gauge_dec("active_requests", 3.0)
        m = c.get_metrics()
        assert m["gauges"]["active_requests"] == 0.0

    def test_timer_noop(self) -> None:
        """A disabled collector's timer records nothing."""
        c = MetricsCollector(enabled=False)
        with c.timer("review_duration_seconds"):
            pass
        m = c.get_metrics()
        assert m["histograms"]["review_duration_seconds"]["count"] == 0

    def test_inc_labeled_noop(self) -> None:
        """A disabled collector ignores multi-label increments."""
        c = MetricsCollector(enabled=False)
        c.inc_labeled("http_requests_total", {"method": "GET", "status": "200"})
        m = c.get_metrics()
        assert m["counters"].get("http_requests_total", {}).get("total", 0) == 0


class TestPrometheusHeaders:
    """HELP/TYPE headers for all metric families."""

    def test_counter_help_type(self, collector: MetricsCollector) -> None:
        """A counter family has HELP and TYPE counter lines."""
        collector.inc("reviews_total")
        text = collector.prometheus_format()
        assert "# HELP director_ai_reviews_total" in text
        assert "# TYPE director_ai_reviews_total counter" in text

    def test_histogram_help_type(self, collector: MetricsCollector) -> None:
        """A histogram family has HELP and TYPE histogram lines."""
        collector.observe("coherence_score", 0.5)
        text = collector.prometheus_format()
        assert "# HELP director_ai_coherence_score" in text
        assert "# TYPE director_ai_coherence_score histogram" in text

    def test_gauge_help_type(self, collector: MetricsCollector) -> None:
        """A gauge family has HELP and TYPE gauge lines."""
        text = collector.prometheus_format()
        assert "# HELP director_ai_active_requests" in text
        assert "# TYPE director_ai_active_requests gauge" in text


class TestInfBucket:
    """+Inf bucket in Prometheus output."""

    def test_plus_inf_present(self, collector: MetricsCollector) -> None:
        """The overflow bucket is written ``+Inf``."""
        collector.observe("coherence_score", 0.5)
        text = collector.prometheus_format()
        assert 'le="+Inf"' in text

    def test_bare_inf_absent(self, collector: MetricsCollector) -> None:
        """The overflow bucket is never written ``inf``."""
        collector.observe("coherence_score", 0.5)
        text = collector.prometheus_format()
        assert 'le="inf"' not in text


class TestLabeledCounters:
    """Multi-label counter tests."""

    def test_inc_labeled_basic(self, collector: MetricsCollector) -> None:
        """A multi-label increment adds to the total."""
        collector.inc_labeled("http_requests_total", {"method": "GET", "status": "200"})
        m = collector.get_metrics()
        assert m["counters"]["http_requests_total"]["total"] == 1.0

    def test_inc_labeled_auto_creates_counter_family(
        self, collector: MetricsCollector
    ) -> None:
        """A multi-label increment creates an unknown counter family."""
        collector.inc_labeled(
            "tool_invocations_total",
            {"tool": "retriever", "status": "ok"},
            amount=2.0,
        )

        m = collector.get_metrics()

        assert m["counters"]["tool_invocations_total"]["total"] == 2.0
        assert m["counters"]["tool_invocations_total"]["multi_labels"] == {
            'status="ok",tool="retriever"': 2.0
        }

    def test_inc_labeled_multiple(self, collector: MetricsCollector) -> None:
        """Multi-label series count apart and sum into the total."""
        labels_get = {"method": "GET", "status": "200"}
        labels_post = {"method": "POST", "status": "201"}
        collector.inc_labeled("http_requests_total", labels_get)
        collector.inc_labeled("http_requests_total", labels_get)
        collector.inc_labeled("http_requests_total", labels_post)
        m = collector.get_metrics()
        assert m["counters"]["http_requests_total"]["total"] == 3.0
        ml = m["counters"]["http_requests_total"]["multi_labels"]
        assert ml['method="GET",status="200"'] == 2.0
        assert ml['method="POST",status="201"'] == 1.0

    def test_inc_labeled_prometheus_format(self, collector: MetricsCollector) -> None:
        """A multi-label series is exported with its labels."""
        collector.inc_labeled("http_requests_total", {"method": "GET", "status": "200"})
        text = collector.prometheus_format()
        assert 'director_ai_http_requests_total{method="GET",status="200"} 1.0' in text

    def test_reset_clears_multi_labels(self, collector: MetricsCollector) -> None:
        """Reset removes the multi-label series."""
        collector.inc_labeled(
            "http_requests_total",
            {"method": "GET", "status": "200"},
            5.0,
        )
        collector.reset()
        m = collector.get_metrics()
        assert m["counters"]["http_requests_total"]["total"] == 0.0
        assert m["counters"]["http_requests_total"]["multi_labels"] == {}


class TestChunkCountHistograms:
    """nli_premise_chunks, nli_hypothesis_chunks, http_request_duration_seconds."""

    def test_premise_chunks_registered(self, collector: MetricsCollector) -> None:
        """The premise chunk histogram exists at startup."""
        assert "nli_premise_chunks" in collector._histograms

    def test_hypothesis_chunks_registered(self, collector: MetricsCollector) -> None:
        """The hypothesis chunk histogram exists at startup."""
        assert "nli_hypothesis_chunks" in collector._histograms

    def test_http_duration_registered(self, collector: MetricsCollector) -> None:
        """The HTTP duration histogram exists at startup."""
        assert "http_request_duration_seconds" in collector._histograms

    def test_chunk_histograms_observe(self, collector: MetricsCollector) -> None:
        """Chunk-count observations are counted."""
        collector.observe("nli_premise_chunks", 3)
        collector.observe("nli_hypothesis_chunks", 5)
        m = collector.get_metrics()
        assert m["histograms"]["nli_premise_chunks"]["count"] == 1
        assert m["histograms"]["nli_hypothesis_chunks"]["count"] == 1

    def test_http_duration_observe(self, collector: MetricsCollector) -> None:
        """An HTTP duration observation is counted."""
        collector.observe("http_request_duration_seconds", 0.042)
        m = collector.get_metrics()
        assert m["histograms"]["http_request_duration_seconds"]["count"] == 1


# ── Parametrised metrics tests ───────────────────────────────────────


class TestMetricsParametrised:
    """Parametrised tests across metric types and values."""

    @pytest.mark.parametrize(
        "counter_name",
        ["reviews_total", "halts_total", "fallbacks_total", "cache_hits_total"],
    )
    def test_all_counters_increment(
        self, collector: MetricsCollector, counter_name: str
    ) -> None:
        """Every named counter, known or new, increments to one."""
        collector.inc(counter_name)
        m = collector.get_metrics()
        assert m["counters"][counter_name]["total"] == 1.0

    @pytest.mark.parametrize(
        "histogram_name",
        [
            "review_latency_seconds",
            "nli_latency_seconds",
            "nli_premise_chunks",
            "nli_hypothesis_chunks",
            "http_request_duration_seconds",
        ],
    )
    def test_all_histograms_observe(
        self, collector: MetricsCollector, histogram_name: str
    ) -> None:
        """Every named histogram, known or new, counts one observation."""
        collector.observe(histogram_name, 0.5)
        m = collector.get_metrics()
        assert m["histograms"][histogram_name]["count"] == 1

    @pytest.mark.parametrize("n_increments", [1, 10, 100])
    def test_counter_accuracy(
        self, collector: MetricsCollector, n_increments: int
    ) -> None:
        """N increments give a total of exactly N."""
        for _ in range(n_increments):
            collector.inc("reviews_total")
        m = collector.get_metrics()
        assert m["counters"]["reviews_total"]["total"] == float(n_increments)

    @pytest.mark.parametrize(
        "label",
        ["hard_limit", "window_avg", "downward_trend"],
    )
    def test_halt_reasons_labeled(
        self, collector: MetricsCollector, label: str
    ) -> None:
        """Each halt reason is its own labelled series."""
        collector.inc("halts_total", label=label)
        m = collector.get_metrics()
        assert m["counters"]["halts_total"]["labels"][label] == 1.0


# ── Metrics Pipeline Performance ─────────────────────────────────────


class TestMetricsPerformance:
    """Document metrics pipeline overhead — must not slow hot path."""

    def test_inc_latency(self, collector: MetricsCollector) -> None:
        """One increment costs under 10 microseconds."""
        t0 = time.perf_counter()
        for _ in range(10000):
            collector.inc("reviews_total")
        per_call_us = (time.perf_counter() - t0) / 10000 * 1_000_000
        assert per_call_us < 10, f"inc() took {per_call_us:.1f}µs (expected <10µs)"

    def test_observe_latency(self, collector: MetricsCollector) -> None:
        """One observation costs under 10 microseconds."""
        t0 = time.perf_counter()
        for _ in range(10000):
            collector.observe("review_latency_seconds", 0.05)
        per_call_us = (time.perf_counter() - t0) / 10000 * 1_000_000
        assert per_call_us < 10, f"observe() took {per_call_us:.1f}µs (expected <10µs)"

    def test_get_metrics_latency(self, collector: MetricsCollector) -> None:
        """One snapshot costs under 500 microseconds."""
        for _ in range(100):
            collector.inc("reviews_total")
            collector.observe("review_latency_seconds", 0.05)
        t0 = time.perf_counter()
        for _ in range(1000):
            collector.get_metrics()
        per_call_us = (time.perf_counter() - t0) / 1000 * 1_000_000
        assert per_call_us < 500, f"get_metrics() took {per_call_us:.0f}µs"

    def test_metrics_wired_to_pipeline(self) -> None:
        """MetricsCollector must be accessible from the metrics module."""
        from director_ai.core.metrics import metrics as global_metrics

        global_metrics.reset()
        global_metrics.inc("reviews_total")
        global_metrics.observe("review_latency_seconds", 0.042)
        m = global_metrics.get_metrics()
        assert m["counters"]["reviews_total"]["total"] == 1.0
        assert m["histograms"]["review_latency_seconds"]["count"] == 1


def test_histogram_retains_bounded_sample_window() -> None:
    """The quantile window stays bounded; the count still covers every observation."""
    from director_ai.core.metrics import _Histogram

    histogram = _Histogram(max_samples=20)
    for value in range(30):
        histogram.observe(float(value))

    assert histogram.retained <= 20
    assert histogram.count == 30


def test_sum_float_uses_python_fallback_when_accelerator_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the accelerator off, ``_sum_float`` sums in Python."""
    from director_ai.core import metrics as metrics_mod

    monkeypatch.setattr(metrics_mod, "_RUST_METRICS", False)

    assert metrics_mod._sum_float([1.0, 2.5, 3.5]) == 7.0
