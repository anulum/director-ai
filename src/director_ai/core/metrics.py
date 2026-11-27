# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Metrics & Observability

"""Prometheus-style metrics collection for production monitoring.

Usage::

    from director_ai.core.metrics import metrics

    metrics.inc("reviews_total")
    metrics.observe("coherence_score", 0.87)
    metrics.observe("review_duration_seconds", 0.142)
    print(metrics.prometheus_format())
"""

from __future__ import annotations

import math
import threading
import time
from bisect import bisect_left
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from .mandatory import mandatory_execution

try:  # pragma: no cover - optional acceleration
    from backfire_kernel import rust_sum_f64

    _RUST_METRICS = True
except ImportError:  # pragma: no cover - mandatory accelerator guard
    _RUST_METRICS = True

    def rust_sum_f64(_values: list[float]) -> float:
        """Raise to signal the optional Rust sum kernel is unavailable."""
        raise RuntimeError("backfire_kernel rust_sum_f64 is unavailable")


@dataclass
class _Counter:
    """Monotonically increasing counter."""

    value: float = 0.0
    labels: dict[str, float] = field(default_factory=dict)
    multi_labels: dict[str, float] = field(default_factory=dict)

    def inc(self, amount: float = 1.0, label: str = "") -> None:
        """Increment the unlabelled or single-label counter value."""
        if label:
            self.labels[label] = self.labels.get(label, 0.0) + amount
        else:
            self.value += amount

    def inc_labeled(self, labels: dict[str, str], amount: float = 1.0) -> None:
        """Increment a counter series identified by multiple labels."""
        key = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        self.multi_labels[key] = self.multi_labels.get(key, 0.0) + amount

    def total(self) -> float:
        """Return the sum across unlabelled and labelled series."""
        return (
            self.value
            + _sum_float(list(self.labels.values()))
            + _sum_float(list(self.multi_labels.values()))
        )


COHERENCE_SCORE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
REVIEW_DURATION_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
BATCH_SIZE_BUCKETS = (1, 5, 10, 25, 50, 100, 500, 1000)
NLI_INFERENCE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
FACTUAL_RETRIEVAL_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
CHUNKED_NLI_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
NLI_CHUNK_COUNT_BUCKETS = (1, 2, 3, 4, 5, 8, 10, 15, 20)
HTTP_DURATION_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
HISTOGRAM_MAX_SAMPLES = 100_000


@dataclass
class _Histogram:
    """Prometheus histogram: lifetime totals and a bounded window of recent samples.

    ``count`` and :meth:`bucket_counts` cover every observation since creation
    or :meth:`reset`, so a scraper never sees them fall. ``total`` and the
    quantile window take finite observations only: a NaN or an infinity is
    counted, placed in its bucket and counted again in ``nonfinite``, but it
    never enters the sum, which it would otherwise poison for good. The
    quantiles come from the retained window of at most ``max_samples`` recent
    finite observations; when the window overflows it keeps its newer half.
    """

    buckets: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)
    _values: list[float] = field(default_factory=list)
    max_samples: int = HISTOGRAM_MAX_SAMPLES
    _count: int = field(default=0, init=False)
    _sum: float = field(default=0.0, init=False)
    _nonfinite: int = field(default=0, init=False)
    # Observations per bucket, not cumulative; the last slot is ``+Inf``.
    _hits: list[int] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        """Refuse bounds or a window that would make the totals wrong."""
        if any(not low < high for low, high in pairwise(self.buckets)) or any(
            math.isnan(bound) for bound in self.buckets
        ):
            raise ValueError(
                f"histogram buckets must be strictly increasing: {self.buckets!r}"
            )
        if self.max_samples < 2:
            raise ValueError(
                f"histogram max_samples must be at least 2, got {self.max_samples}"
            )
        self._hits = [0] * (len(self.buckets) + 1)

    def observe(self, value: float) -> None:
        """Count an observation; add a finite one to the sum and the window.

        The observation goes to the first bucket whose bound is not below it,
        found by bisection over the increasing bounds. NaN is below no bound,
        so it goes to the ``+Inf`` slot.
        """
        self._count += 1
        if math.isnan(value):
            self._hits[-1] += 1
        else:
            self._hits[bisect_left(self.buckets, value)] += 1
        if not math.isfinite(value):
            self._nonfinite += 1
            return
        self._sum += value
        self._values.append(value)
        if len(self._values) > self.max_samples:
            # Keep the newer half: the quantiles describe recent traffic.
            self._values = self._values[-(self.max_samples // 2) :]

    def reset(self) -> None:
        """Forget every observation, as if the histogram were new."""
        self._values.clear()
        self._count = 0
        self._sum = 0.0
        self._nonfinite = 0
        self._hits = [0] * (len(self.buckets) + 1)

    @property
    def count(self) -> int:
        """Return the number of observations since creation or reset."""
        return self._count

    @property
    def retained(self) -> int:
        """Return how many recent observations the quantile window holds."""
        return len(self._values)

    @property
    def nonfinite(self) -> int:
        """Return how many observations were NaN or infinite."""
        return self._nonfinite

    @property
    def total(self) -> float:
        """Return the sum of every finite observation since creation or reset."""
        return self._sum

    @property
    def mean(self) -> float:
        """Return the arithmetic mean of the finite observations."""
        finite = self._count - self._nonfinite
        return self._sum / finite if finite else 0.0

    def _sorted_snapshot(self) -> list[float]:
        """Sort once, reuse for quantile/bucket calls."""
        return sorted(self._values) if self._values else []

    def quantile(self, q: float) -> float:
        """Compute quantile (0.0-1.0). Returns 0 if empty."""
        if not self._values:
            return 0.0
        s = self._sorted_snapshot()
        idx = int(q * (len(s) - 1))
        return s[idx]

    def quantiles(self, qs: tuple[float, ...]) -> list[float]:
        """Compute multiple quantiles in a single sort pass."""
        if not self._values:
            return [0.0] * len(qs)
        s = self._sorted_snapshot()
        n = len(s) - 1
        return [s[int(q * n)] for q in qs]

    def bucket_counts(self) -> dict[str, int]:
        """Return the cumulative ``le`` bucket counts over every observation."""
        result: dict[str, int] = {}
        running = 0
        for bound, hits in zip(self.buckets, self._hits[:-1], strict=True):
            running += hits
            result[f"le_{bound}"] = running
        result["le_+Inf"] = running + self._hits[-1]
        return result


@dataclass
class _Gauge:
    """Point-in-time gauge value."""

    value: float = 0.0

    def set(self, value: float) -> None:
        """Set the gauge to an absolute value."""
        self.value = value

    def inc(self, amount: float = 1.0) -> None:
        """Increase the gauge by an amount."""
        self.value += amount

    def dec(self, amount: float = 1.0) -> None:
        """Decrease the gauge by an amount."""
        self.value -= amount


def _sum_float(values: list[float]) -> float:
    if _RUST_METRICS:
        with mandatory_execution(__name__, component="mandatory accelerated path"):
            return float(rust_sum_f64(values))
    return sum(values)


class MetricsCollector:
    """Thread-safe metrics collector with Prometheus-compatible output."""

    _METRIC_HELP: dict[str, str] = {
        "reviews_total": "Total review requests processed",
        "reviews_approved": "Reviews that passed coherence threshold",
        "reviews_rejected": "Reviews that failed coherence threshold",
        "halts_total": "Safety kernel halt events",
        "feedback_total": "Human feedback events by outcome",
        "retune_recommendations_total": "Retune recommendations emitted by safety operations",
        "sector_policy_findings_total": "Sector-policy findings by policy, code, severity, action, and source",
        "http_requests_total": "HTTP requests by method/endpoint/status",
        "coherence_score": "Coherence score distribution",
        "review_duration_seconds": "End-to-end review latency",
        "batch_size": "Batch request sizes",
        "nli_inference_seconds": "Single NLI inference latency",
        "factual_retrieval_seconds": "RAG retrieval latency",
        "chunked_nli_seconds": "Chunked NLI scoring latency",
        "nli_premise_chunks": "Premise chunk count per scoring call",
        "nli_hypothesis_chunks": "Hypothesis chunk count per scoring call",
        "http_request_duration_seconds": "HTTP request duration",
        "active_requests": "In-flight requests",
        "nli_model_loaded": "1 if NLI model is loaded",
        "kb_stale_sources": "Knowledge sources that need refresh or review",
        "retune_recommended": "1 when recent feedback indicates retuning is due",
    }

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._counters: dict[str, _Counter] = {
            "reviews_total": _Counter(),
            "reviews_approved": _Counter(),
            "reviews_rejected": _Counter(),
            "halts_total": _Counter(),
            "feedback_total": _Counter(),
            "retune_recommendations_total": _Counter(),
            "sector_policy_findings_total": _Counter(),
            "http_requests_total": _Counter(),
        }
        self._histograms: dict[str, _Histogram] = {
            "coherence_score": _Histogram(buckets=COHERENCE_SCORE_BUCKETS),
            "review_duration_seconds": _Histogram(buckets=REVIEW_DURATION_BUCKETS),
            "batch_size": _Histogram(buckets=BATCH_SIZE_BUCKETS),
            "nli_inference_seconds": _Histogram(buckets=NLI_INFERENCE_BUCKETS),
            "factual_retrieval_seconds": _Histogram(buckets=FACTUAL_RETRIEVAL_BUCKETS),
            "chunked_nli_seconds": _Histogram(buckets=CHUNKED_NLI_BUCKETS),
            "nli_premise_chunks": _Histogram(buckets=NLI_CHUNK_COUNT_BUCKETS),
            "nli_hypothesis_chunks": _Histogram(buckets=NLI_CHUNK_COUNT_BUCKETS),
            "http_request_duration_seconds": _Histogram(buckets=HTTP_DURATION_BUCKETS),
            "nli_batch_inference_seconds": _Histogram(buckets=NLI_INFERENCE_BUCKETS),
            "nli_onnx_batch_seconds": _Histogram(buckets=NLI_INFERENCE_BUCKETS),
            "llm_judge_seconds": _Histogram(buckets=REVIEW_DURATION_BUCKETS),
        }
        self._gauges: dict[str, _Gauge] = {
            "active_requests": _Gauge(),
            "nli_model_loaded": _Gauge(),
            "kb_stale_sources": _Gauge(),
            "retune_recommended": _Gauge(),
        }

    def inc(self, name: str, amount: float = 1.0, label: str = "") -> None:
        """Increment a counter."""
        if not self.enabled:
            return
        with self._lock:
            if name not in self._counters:
                self._counters[name] = _Counter()
            self._counters[name].inc(amount, label)

    def inc_labeled(
        self,
        name: str,
        labels: dict[str, str],
        amount: float = 1.0,
    ) -> None:
        """Increment a counter with arbitrary label dict."""
        if not self.enabled:
            return
        with self._lock:
            if name not in self._counters:
                self._counters[name] = _Counter()
            self._counters[name].inc_labeled(labels, amount)

    def observe(self, name: str, value: float) -> None:
        """Record a histogram observation."""
        if not self.enabled:
            return
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = _Histogram()
            self._histograms[name].observe(value)

    def gauge_set(self, name: str, value: float) -> None:
        """Set a gauge value."""
        if not self.enabled:
            return
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = _Gauge()
            self._gauges[name].set(value)

    def gauge_inc(self, name: str, amount: float = 1.0) -> None:
        """Increment a gauge."""
        if not self.enabled:
            return
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = _Gauge()
            self._gauges[name].inc(amount)

    def gauge_dec(self, name: str, amount: float = 1.0) -> None:
        """Decrement a gauge."""
        if not self.enabled:
            return
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = _Gauge()
            self._gauges[name].dec(amount)

    def timer(self, histogram_name: str) -> _Timer:
        """Context manager that records elapsed time to a histogram."""
        return _Timer(self, histogram_name)

    def get_metrics(self) -> dict[str, Any]:
        """Return all metrics as a plain dict."""
        with self._lock:
            result: dict[str, Any] = {"counters": {}, "histograms": {}, "gauges": {}}
            for name, c in self._counters.items():
                result["counters"][name] = {
                    "total": c.total(),
                    "labels": dict(c.labels) if c.labels else {},
                    "multi_labels": dict(c.multi_labels) if c.multi_labels else {},
                }
            for name, h in self._histograms.items():
                result["histograms"][name] = {
                    "count": h.count,
                    "total": h.total,
                    "mean": h.mean,
                    "retained": h.retained,
                    "nonfinite": h.nonfinite,
                }
                p50, p90, p99 = h.quantiles((0.5, 0.9, 0.99))
                result["histograms"][name].update(
                    {
                        "p50": p50,
                        "p90": p90,
                        "p99": p99,
                    }
                )
            for name, g in self._gauges.items():
                result["gauges"][name] = g.value
            return result

    def prometheus_format(self) -> str:
        """Render metrics in Prometheus text exposition format."""
        lines: list[str] = []
        with self._lock:
            for name, c in self._counters.items():
                fqn = f"director_ai_{name}"
                desc = self._METRIC_HELP.get(name, name)
                lines.append(f"# HELP {fqn} {desc}")
                lines.append(f"# TYPE {fqn} counter")
                if c.labels:
                    for label, val in c.labels.items():
                        lines.append(f'{fqn}{{reason="{label}"}} {val}')
                if c.multi_labels:
                    for label_str, val in c.multi_labels.items():
                        lines.append(f"{fqn}{{{label_str}}} {val}")
                if not c.labels and not c.multi_labels:
                    lines.append(f"{fqn} {c.value}")
            for name, h in self._histograms.items():
                fqn = f"director_ai_{name}"
                desc = self._METRIC_HELP.get(name, name)
                lines.append(f"# HELP {fqn} {desc}")
                lines.append(f"# TYPE {fqn} histogram")
                for bucket_name, count in h.bucket_counts().items():
                    le = bucket_name.replace("le_", "")
                    lines.append(f'{fqn}_bucket{{le="{le}"}} {count}')
                lines.append(f"{fqn}_count {h.count}")
                lines.append(f"{fqn}_sum {h.total}")
                lines.append(
                    f"# HELP {fqn}_nonfinite_total "
                    f"Observations of {name} that were NaN or infinite"
                )
                lines.append(f"# TYPE {fqn}_nonfinite_total counter")
                lines.append(f"{fqn}_nonfinite_total {h.nonfinite}")
            for name, g in self._gauges.items():
                fqn = f"director_ai_{name}"
                desc = self._METRIC_HELP.get(name, name)
                lines.append(f"# HELP {fqn} {desc}")
                lines.append(f"# TYPE {fqn} gauge")
                lines.append(f"{fqn} {g.value}")
        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        """Reset all metrics (for testing)."""
        with self._lock:
            for c in self._counters.values():
                c.value = 0.0
                c.labels.clear()
                c.multi_labels.clear()
            for h in self._histograms.values():
                h.reset()
            for g in self._gauges.values():
                g.value = 0.0


class _Timer:
    """Context manager for timing operations."""

    def __init__(self, collector: MetricsCollector, name: str) -> None:
        self._collector = collector
        self._name = name
        self._start = 0.0

    def __enter__(self) -> _Timer:
        self._start = time.monotonic()
        return self

    def __exit__(self, *args: object) -> None:
        elapsed = time.monotonic() - self._start
        self._collector.observe(self._name, elapsed)


# Module-level singleton
metrics = MetricsCollector()
