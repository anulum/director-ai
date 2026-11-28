# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Tests of the agentic loop monitor: limits, circular calls, goal drift and status."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable

import pytest

from director_ai.agentic.loop_monitor import LoopMonitor


def _no_drift(goal: str, action: str) -> float:
    """Score every action as on goal."""
    return 0.0


def _monitor(**overrides: object) -> LoopMonitor:
    """Build a monitor from ``overrides``, which may be deliberately invalid."""
    build: Callable[..., LoopMonitor] = LoopMonitor
    return build(**{"goal": "g", "goal_drift_scorer": _no_drift, **overrides})


class TestBudgetValidation:
    """The constructor refuses every limit that would disable its own check."""

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"max_tokens": 0}, "max_tokens"),
            ({"max_tokens": -1}, "max_tokens"),
            ({"max_steps": 0}, "max_steps"),
            ({"max_wall_seconds": 0.0}, "max_wall_seconds"),
        ],
    )
    def test_non_positive_budget_rejected(
        self, kwargs: dict[str, object], match: str
    ) -> None:
        """A zero or negative budget is refused (max_tokens=0 divided by zero)."""
        with pytest.raises(ValueError, match=match):
            _monitor(**kwargs)

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("max_wall_seconds", math.nan),
            ("max_wall_seconds", math.inf),
            ("max_wall_seconds", True),
            ("max_wall_seconds", "300"),
            ("goal_drift_threshold", math.nan),
            ("goal_drift_threshold", math.inf),
            ("goal_drift_threshold", -0.1),
            ("goal_drift_threshold", 1.5),
            ("goal_drift_threshold", False),
            ("max_steps", math.nan),
            ("max_steps", 2.5),
            ("max_steps", True),
            ("max_tokens", math.inf),
            ("max_tokens", "1000"),
            ("circular_threshold", 0),
            ("circular_threshold", -1),
            ("circular_threshold", 1.0),
            ("circular_threshold", True),
        ],
    )
    def test_a_limit_that_disables_its_check_is_refused(
        self, name: str, value: object
    ) -> None:
        """NaN, infinity, a bool, a string or an out-of-range value is refused."""
        with pytest.raises(ValueError, match=name):
            _monitor(**{name: value})

    @pytest.mark.parametrize(
        "seconds",
        [
            pytest.param(10**400, id="positive-overflow"),
            pytest.param(-(10**400), id="negative-overflow"),
        ],
    )
    def test_unrepresentable_wall_limit_is_refused(self, seconds: int) -> None:
        """Report the documented error when the limit exceeds float range."""
        with pytest.raises(ValueError, match="max_wall_seconds"):
            LoopMonitor(goal="Review invoices", max_wall_seconds=seconds)

    def test_the_boundaries_are_accepted(self) -> None:
        """The drift threshold's ends and the smallest counts are valid limits."""
        for threshold in (0.0, 1.0):
            _monitor(goal_drift_threshold=threshold)
        _monitor(max_steps=1, max_tokens=1, circular_threshold=1, max_wall_seconds=1)
        large_limit = LoopMonitor(goal="Review invoices", max_wall_seconds=10**300)
        assert not large_limit.check_step("Review invoice amounts").should_halt


class TestBasicOperation:
    """Steps are counted and reported."""

    def test_single_step_ok(self) -> None:
        """One on-goal step passes as step 1."""
        m = LoopMonitor(goal="Find revenue data", goal_drift_scorer=_no_drift)
        v = m.check_step(action="search", args="revenue Q3 2025")
        assert not v.should_halt
        assert v.step_number == 1

    def test_step_count_increments(self) -> None:
        """Each step increments the step number."""
        m = LoopMonitor(goal="test", max_steps=100, goal_drift_scorer=_no_drift)
        for i in range(5):
            v = m.check_step(action=f"tool_{i}")
        assert v.step_number == 5

    def test_status_tracks_steps(self) -> None:
        """The status counts the steps taken."""
        m = LoopMonitor(goal="test", goal_drift_scorer=_no_drift)
        m.check_step(action="a")
        m.check_step(action="b")
        s = m.status()
        assert s.total_steps == 2
        assert not s.halted


class TestStepLimit:
    """The step limit halts the loop."""

    def test_exceeds_max_steps(self) -> None:
        """A step past the limit halts."""
        m = LoopMonitor(goal="test", max_steps=3, goal_drift_scorer=_no_drift)
        m.check_step(action="a")
        m.check_step(action="b")
        m.check_step(action="c")
        v = m.check_step(action="d")
        assert v.should_halt
        assert any("Step limit" in r for r in v.reasons)

    def test_at_limit_is_ok(self) -> None:
        """The step at the limit still passes."""
        m = LoopMonitor(goal="test", max_steps=3, goal_drift_scorer=_no_drift)
        m.check_step(action="a")
        m.check_step(action="b")
        v = m.check_step(action="c")
        assert not v.should_halt


class TestTokenBudget:
    """The token budget warns when low and halts when spent."""

    def test_exceeds_token_budget(self) -> None:
        """Spending past the budget halts."""
        m = LoopMonitor(goal="test", max_tokens=1000, goal_drift_scorer=_no_drift)
        m.check_step(action="a", tokens=500)
        v = m.check_step(action="b", tokens=600)
        assert v.should_halt
        assert any("Token budget" in r for r in v.reasons)

    def test_low_budget_warns(self) -> None:
        """A nearly spent budget warns."""
        m = LoopMonitor(goal="test", max_tokens=1000, goal_drift_scorer=_no_drift)
        v = m.check_step(action="a", tokens=920)
        assert v.should_warn
        assert any("low" in r.lower() for r in v.reasons)

    def test_budget_remaining_pct(self) -> None:
        """The verdict reports the remaining share of the budget."""
        m = LoopMonitor(goal="test", max_tokens=1000, goal_drift_scorer=_no_drift)
        v = m.check_step(action="a", tokens=300)
        assert abs(v.budget_remaining_pct - 0.7) < 0.01


class TestCircularDetection:
    """Repeated identical calls are flagged."""

    def test_action_hash_uses_96_bit_blake2b_digest(self) -> None:
        """An action is identified by a 96-bit BLAKE2b digest."""
        digest = LoopMonitor._hash_action("search", "query X")
        expected = hashlib.blake2b(b"search::query X", digest_size=12).hexdigest()

        assert digest == expected
        assert len(digest) == 24

    def test_detects_circular_calls(self) -> None:
        """The threshold-th identical call warns."""
        m = LoopMonitor(goal="test", circular_threshold=3, goal_drift_scorer=_no_drift)
        m.check_step(action="search", args="query X")
        m.check_step(action="search", args="query X")
        v = m.check_step(action="search", args="query X")
        assert v.should_warn
        assert any("Circular" in r for r in v.reasons)

    def test_different_args_not_circular(self) -> None:
        """Calls with different arguments are not circular."""
        m = LoopMonitor(goal="test", circular_threshold=3, goal_drift_scorer=_no_drift)
        m.check_step(action="search", args="query A")
        m.check_step(action="search", args="query B")
        v = m.check_step(action="search", args="query C")
        assert not v.should_warn

    def test_severe_circular_halts(self) -> None:
        """Twice the threshold of identical calls halts."""
        m = LoopMonitor(goal="test", circular_threshold=2, goal_drift_scorer=_no_drift)
        for _ in range(4):
            v = m.check_step(action="stuck_tool", args="same_args")
        assert v.should_halt
        assert any("Severe circular" in r for r in v.reasons)


class TestGoalDrift:
    """Drift from the goal is scored and flagged."""

    def test_aligned_action(self) -> None:
        # Jaccard measures word overlap between goal and "action(args)"
        """An action that restates the goal scores low drift."""
        m = LoopMonitor(goal="find quarterly revenue")
        v = m.check_step(action="find quarterly revenue")
        assert v.goal_drift_score < 0.3

    def test_drifted_action(self) -> None:
        """An unrelated action scores high drift and warns."""
        m = LoopMonitor(goal="Find quarterly revenue", goal_drift_threshold=0.5)
        v = m.check_step(action="delete_database", args="production")
        assert v.goal_drift_score > 0.5
        assert v.should_warn

    def test_custom_drift_scorer(self) -> None:
        """A custom scorer's score is used and can halt."""

        def always_drifted(goal: str, action: str) -> float:
            """Score every action as far off goal."""
            return 0.95

        m = LoopMonitor(goal="test", goal_drift_scorer=always_drifted)
        v = m.check_step(action="anything")
        assert v.should_halt
        assert v.goal_drift_score == 0.95


class TestWallTime:
    """The wall-clock limit halts the loop."""

    def test_time_limit(self) -> None:
        """A step after the time limit halts."""
        import time

        m = LoopMonitor(goal="test", max_wall_seconds=0.01, goal_drift_scorer=_no_drift)
        time.sleep(0.02)
        v = m.check_step(action="a")
        assert v.should_halt
        assert any("Wall time" in r for r in v.reasons)


class TestLoopStatus:
    """The status reports halts and detection counts."""

    def test_status_after_halt(self) -> None:
        """The status records the halt and its reason."""
        m = LoopMonitor(goal="test", max_steps=2, goal_drift_scorer=_no_drift)
        m.check_step(action="a")
        m.check_step(action="b")
        m.check_step(action="c")
        s = m.status()
        assert s.halted
        assert "Step limit" in s.halt_reason

    def test_circular_count_in_status(self) -> None:
        """The status counts circular detections."""
        m = LoopMonitor(goal="test", circular_threshold=2, goal_drift_scorer=_no_drift)
        m.check_step(action="x", args="y")
        m.check_step(action="x", args="y")
        s = m.status()
        assert s.circular_detections == 1

    def test_drift_count_in_status(self) -> None:
        """The status counts drift alerts."""
        m = LoopMonitor(
            goal="revenue analysis",
            goal_drift_threshold=0.3,
        )
        m.check_step(action="completely_unrelated_zzz_tool")
        s = m.status()
        assert s.goal_drift_alerts >= 1


class TestJaccardDrift:
    """The default drift heuristic."""

    def test_identical(self) -> None:
        """Identical texts have no drift."""
        score = LoopMonitor._jaccard_drift("find revenue", "find revenue")
        assert score == 0.0

    def test_no_overlap(self) -> None:
        """Disjoint texts have full drift."""
        score = LoopMonitor._jaccard_drift("find revenue", "delete database")
        assert score == 1.0

    def test_partial_overlap(self) -> None:
        """Partly overlapping texts have partial drift."""
        score = LoopMonitor._jaccard_drift("find revenue data", "find sales data")
        assert 0.0 < score < 1.0

    def test_empty_strings(self) -> None:
        # _jaccard_drift now delegates to the shared text_overlap helper (dispatch
        # covered by test_text_overlap); empty inputs give 0 overlap -> 1.0 drift.
        """An empty text has full drift."""
        assert LoopMonitor._jaccard_drift("", "test") == 1.0
        assert LoopMonitor._jaccard_drift("test", "") == 1.0
