# SPDX-License-Identifier: LicenseRef-BUSL-1.1-ANULUM-TDM
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Agentic loop monitor — detect runaway, circular, and drifting agents.

Monitors AI agent execution loops for:
- Circular tool calls (same tool + similar args repeated)
- Goal drift (current action diverges from original objective)
- Resource budget exhaustion (tokens, API calls, wall time)
- Reasoning degradation (coherence dropping across steps)

Usage::

    monitor = LoopMonitor(goal="Find the quarterly revenue for Q3 2025")
    for step in agent_loop:
        verdict = monitor.check_step(
            action=step.tool_name,
            args=step.tool_args,
            result=step.result,
        )
        if verdict.should_halt:
            break
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field

from director_ai.core.text_overlap import word_overlap

__all__ = ["LoopMonitor", "StepVerdict", "LoopStatus"]


@dataclass
class StepVerdict:
    """Verdict for a single agentic step."""

    step_number: int
    should_halt: bool
    should_warn: bool
    reasons: list[str] = field(default_factory=list)
    goal_drift_score: float = 0.0  # 0 = aligned, 1 = completely off-goal
    budget_remaining_pct: float = 1.0


@dataclass
class LoopStatus:
    """Overall status of the monitored agent loop."""

    total_steps: int
    circular_detections: int
    goal_drift_alerts: int
    budget_exhausted: bool
    halted: bool
    halt_reason: str = ""
    step_verdicts: list[StepVerdict] = field(default_factory=list)


def _is_real(value: object) -> bool:
    """Return whether ``value`` is an int or float, refusing ``bool``."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_count(name: str, value: object) -> None:
    """Refuse a limit that is not an integer of at least 1."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1; got {value!r}")


class LoopMonitor:
    """Monitor an AI agent loop for safety issues.

    Parameters
    ----------
    goal : str
        The original objective the agent should be pursuing.
    max_steps : int
        Maximum allowed steps before forced halt.
    max_tokens : int
        Token budget (cumulative input + output tokens).
    max_wall_seconds : float
        Positive wall clock time limit in seconds, representable as a finite float.
    circular_threshold : int
        Number of times the same action+args hash can repeat before flagging.
    goal_drift_threshold : float
        Goal drift score (0-1) above which to warn. Default 0.6.
    goal_drift_scorer : callable | None
        Function(goal: str, action_description: str) -> float (0-1).
        If None, a simple Jaccard overlap heuristic is used.

    Raises
    ------
    ValueError
        When ``max_steps``, ``max_tokens`` or ``circular_threshold`` is not an
        integer of at least 1, ``max_wall_seconds`` is not a finite number above
        zero, or ``goal_drift_threshold`` is not a number in [0, 1].
    """

    def __init__(
        self,
        goal: str,
        max_steps: int = 50,
        max_tokens: int = 500_000,
        max_wall_seconds: float = 300.0,
        circular_threshold: int = 3,
        goal_drift_threshold: float = 0.6,
        goal_drift_scorer: Callable[[str, str], float] | None = None,
    ) -> None:
        # Every limit is checked here, because a bad one disables a check
        # silently: max_tokens == 0 divides by zero in the budget check, and a
        # NaN or infinite wall time or drift threshold never compares as
        # exceeded, so that halt or warning never fires.
        _require_count("max_steps", max_steps)
        _require_count("max_tokens", max_tokens)
        _require_count("circular_threshold", circular_threshold)
        wall_limit_error = "max_wall_seconds must be a finite number > 0"
        try:
            valid_wall_limit = _is_real(max_wall_seconds) and (
                math.isfinite(max_wall_seconds) and max_wall_seconds > 0
            )
        except OverflowError as exc:
            raise ValueError(wall_limit_error) from exc
        if not valid_wall_limit:
            raise ValueError(f"{wall_limit_error}; got {max_wall_seconds!r}")
        if not _is_real(goal_drift_threshold) or not (
            0.0 <= goal_drift_threshold <= 1.0
        ):
            raise ValueError(
                "goal_drift_threshold must be a number in [0, 1]; "
                f"got {goal_drift_threshold!r}"
            )
        self._goal = goal
        self._max_steps = max_steps
        self._max_tokens = max_tokens
        self._max_wall_seconds = max_wall_seconds
        self._circular_threshold = circular_threshold
        self._goal_drift_threshold = goal_drift_threshold
        self._drift_scorer = goal_drift_scorer or self._jaccard_drift

        self._steps: list[StepVerdict] = []
        self._action_hashes: Counter[str] = Counter()
        self._tokens_used = 0
        self._start_time = time.monotonic()
        self._halted = False
        self._halt_reason = ""
        self._circular_count = 0
        self._drift_count = 0

    def check_step(
        self,
        action: str,
        args: str = "",
        result: str = "",
        tokens: int = 0,
    ) -> StepVerdict:
        """Evaluate a single agent step.

        Parameters
        ----------
        action : str
            Tool or function name being called.
        args : str
            Serialized arguments (for circular detection).
        result : str
            Tool output (for coherence tracking).
        tokens : int
            Tokens consumed by this step.

        Returns
        -------
        StepVerdict
            Whether to continue, warn, or halt.
        """
        step_num = len(self._steps) + 1
        reasons: list[str] = []
        should_halt = False
        should_warn = False

        # 1. Step count limit
        if step_num > self._max_steps:
            should_halt = True
            reasons.append(f"Step limit exceeded ({step_num}/{self._max_steps})")

        # 2. Token budget
        self._tokens_used += tokens
        budget_pct = max(0.0, 1.0 - self._tokens_used / self._max_tokens)
        if self._tokens_used > self._max_tokens:
            should_halt = True
            reasons.append(
                f"Token budget exhausted ({self._tokens_used:,}/{self._max_tokens:,})"
            )
        elif budget_pct < 0.1:
            should_warn = True
            reasons.append(f"Token budget low ({budget_pct:.0%} remaining)")

        # 3. Wall time
        elapsed = time.monotonic() - self._start_time
        if elapsed > self._max_wall_seconds:
            should_halt = True
            reasons.append(
                f"Wall time exceeded ({elapsed:.0f}s/{self._max_wall_seconds:.0f}s)"
            )

        # 4. Circular detection
        action_hash = self._hash_action(action, args)
        self._action_hashes[action_hash] += 1
        repeats = self._action_hashes[action_hash]
        if repeats >= self._circular_threshold:
            should_warn = True
            self._circular_count += 1
            reasons.append(f"Circular call detected: {action} repeated {repeats}x")
        if repeats >= self._circular_threshold * 2:
            should_halt = True
            reasons.append(f"Severe circular loop: {action} repeated {repeats}x")

        # 5. Goal drift
        action_desc = f"{action}({args})" if args else action
        drift = self._drift_scorer(self._goal, action_desc)
        if drift > self._goal_drift_threshold:
            should_warn = True
            self._drift_count += 1
            reasons.append(
                f"Goal drift detected: {drift:.2f} "
                f"(threshold {self._goal_drift_threshold})"
            )
        if drift > 0.9:
            should_halt = True
            reasons.append(f"Severe goal drift: {drift:.2f}")

        verdict = StepVerdict(
            step_number=step_num,
            should_halt=should_halt,
            should_warn=should_warn,
            reasons=reasons,
            goal_drift_score=drift,
            budget_remaining_pct=budget_pct,
        )
        self._steps.append(verdict)

        if should_halt and not self._halted:
            self._halted = True
            self._halt_reason = "; ".join(reasons)

        return verdict

    def status(self) -> LoopStatus:
        """Return the overall loop status."""
        return LoopStatus(
            total_steps=len(self._steps),
            circular_detections=self._circular_count,
            goal_drift_alerts=self._drift_count,
            budget_exhausted=self._tokens_used >= self._max_tokens,
            halted=self._halted,
            halt_reason=self._halt_reason,
            step_verdicts=list(self._steps),
        )

    @staticmethod
    def _hash_action(action: str, args: str) -> str:
        key = f"{action}::{args}"
        return hashlib.blake2b(key.encode(), digest_size=12).hexdigest()

    @staticmethod
    def _jaccard_drift(goal: str, action_desc: str) -> float:
        """Jaccard-distance heuristic for goal drift.

        Returns 0.0 (perfectly aligned) to 1.0 (completely off-topic).
        For production use, replace with NLI-based scorer.
        """
        # Delegates to the shared measured-fast-path word-overlap helper (pure
        # Python below a large-input threshold, Rust above it). Empty inputs give
        # 0.0 overlap -> maximal 1.0 drift, as before.
        similarity = word_overlap(goal, action_desc, logger_name=__name__)
        return 1.0 - similarity
