# SPDX-License-Identifier: LicenseRef-BUSL-1.1-ANULUM-TDM
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Per-agent configuration profiles
"""Per-agent configuration profiles for swarm guardianship.

Each agent in a multi-agent system can have distinct safety thresholds,
tool permissions, and resource budgets. ``AgentProfile`` provides
role-based defaults with full override capability.

Usage::

    from director_ai.agentic.agent_profile import AgentProfile

    profile = AgentProfile.for_role("researcher")
    # AgentProfile(agent_id='researcher-0', role='researcher',
    #              coherence_threshold=0.65, max_steps=100, ...)

    # Custom overrides
    profile = AgentProfile(
        agent_id="med-reviewer",
        role="reviewer",
        coherence_threshold=0.85,
        allowed_tools=["search", "cite"],
    )
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypedDict

__all__ = ["AgentProfile", "ROLE_DEFAULTS"]

# Role → default overrides. Keys must match AgentProfile field names.
ROLE_DEFAULTS: dict[str, dict[str, object]] = {
    "researcher": {
        "coherence_threshold": 0.65,
        "max_steps": 100,
        "max_tokens": 500_000,
        "max_wall_seconds": 600.0,
        "escalation_policy": "warn",
    },
    "summariser": {
        "coherence_threshold": 0.72,
        "max_steps": 30,
        "max_tokens": 200_000,
        "max_wall_seconds": 120.0,
        "escalation_policy": "halt",
    },
    "coder": {
        "coherence_threshold": 0.55,
        "max_steps": 200,
        "max_tokens": 1_000_000,
        "max_wall_seconds": 900.0,
        "escalation_policy": "warn",
    },
    "reviewer": {
        "coherence_threshold": 0.80,
        "max_steps": 50,
        "max_tokens": 300_000,
        "max_wall_seconds": 300.0,
        "escalation_policy": "halt",
    },
    "planner": {
        "coherence_threshold": 0.60,
        "max_steps": 40,
        "max_tokens": 250_000,
        "max_wall_seconds": 180.0,
        "escalation_policy": "warn",
    },
    "executor": {
        "coherence_threshold": 0.70,
        "max_steps": 150,
        "max_tokens": 800_000,
        "max_wall_seconds": 600.0,
        "escalation_policy": "halt",
    },
}

_COUNTER: dict[str, int] = {}


class _ProfileFields(TypedDict, total=False):
    """The :class:`AgentProfile` fields a mapping supplies, each type-checked."""

    agent_id: str
    role: str
    coherence_threshold: float
    allowed_tools: list[str]
    max_steps: int
    max_tokens: int
    max_wall_seconds: float
    escalation_policy: str


_FIELD_NAMES = frozenset(_ProfileFields.__annotations__)


def _text(name: str, value: object) -> str:
    """Return ``value`` when it is a ``str``; refuse any other type."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _real(name: str, value: object) -> float:
    """Return ``value`` as a float when it is an int or float, never a bool."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    return float(value)


def _count(name: str, value: object) -> int:
    """Return ``value`` when it is an int, never a bool."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _tools(value: object, *, tuple_allowed: bool) -> list[str]:
    """Return ``value`` as a new list of str; refuse any other value.

    Parameters
    ----------
    value : object
        The ``allowed_tools`` value.
    tuple_allowed : bool
        Whether a tuple is taken as well as a list. Overrides and decoded
        data may carry a tuple; the dataclass field itself is a list.

    Returns
    -------
    list[str]
        A new list holding the same tool names.

    Raises
    ------
    TypeError
        If ``value`` is not a list (or an allowed tuple), or an item is not a
        str. The message names the first such item by index.
    """
    if not (isinstance(value, list) or (tuple_allowed and isinstance(value, tuple))):
        raise TypeError(
            f"allowed_tools must be a list of str, got {type(value).__name__}"
        )
    tools: list[str] = []
    for index, tool in enumerate(value):
        if not isinstance(tool, str):
            raise TypeError(
                f"allowed_tools[{index}] must be a str, got {type(tool).__name__}"
            )
        tools.append(tool)
    return tools


def _profile_fields(values: Mapping[str, object]) -> _ProfileFields:
    """Return the profile fields in ``values`` with their declared types.

    Parameters
    ----------
    values : Mapping[str, object]
        Field names mapped to values, as overrides or decoded JSON give them.

    Returns
    -------
    _ProfileFields
        The fields present in ``values``. An absent field keeps its default.

    Raises
    ------
    TypeError
        If a key is not a profile field, or a value has another type.
    """
    unknown = sorted(set(values) - _FIELD_NAMES)
    if unknown:
        raise TypeError(f"AgentProfile has no field {unknown[0]!r}")
    fields: _ProfileFields = {}
    if "agent_id" in values:
        fields["agent_id"] = _text("agent_id", values["agent_id"])
    if "role" in values:
        fields["role"] = _text("role", values["role"])
    if "coherence_threshold" in values:
        fields["coherence_threshold"] = _real(
            "coherence_threshold", values["coherence_threshold"]
        )
    if "allowed_tools" in values:
        fields["allowed_tools"] = _tools(values["allowed_tools"], tuple_allowed=True)
    if "max_steps" in values:
        fields["max_steps"] = _count("max_steps", values["max_steps"])
    if "max_tokens" in values:
        fields["max_tokens"] = _count("max_tokens", values["max_tokens"])
    if "max_wall_seconds" in values:
        fields["max_wall_seconds"] = _real(
            "max_wall_seconds", values["max_wall_seconds"]
        )
    if "escalation_policy" in values:
        fields["escalation_policy"] = _text(
            "escalation_policy", values["escalation_policy"]
        )
    return fields


def _next_id(role: str) -> str:
    """Generate sequential agent IDs such as ``researcher-0`` and ``researcher-1``."""
    n = _COUNTER.get(role, 0)
    _COUNTER[role] = n + 1
    return f"{role}-{n}"


@dataclass(frozen=True)
class AgentProfile:
    """Immutable per-agent configuration.

    Parameters
    ----------
    agent_id : str
        Unique identifier for this agent instance.
    role : str
        Semantic role (``"researcher"``, ``"summariser"``, ``"coder"``, etc.).
        Used for default threshold selection and swarm metrics grouping.
    coherence_threshold : float
        Minimum coherence score to approve output (0–1).
    allowed_tools : list[str]
        Tool names this agent is permitted to call. Empty list means
        unrestricted.
    max_steps : int
        Maximum agentic loop iterations before forced halt.
    max_tokens : int
        Token budget (prompt + completion) before forced halt.
    max_wall_seconds : float
        Wall-clock timeout in seconds.
    escalation_policy : str
        What happens when threshold is breached:
        ``"warn"`` — log warning, continue.
        ``"halt"`` — stop agent immediately.
        ``"quarantine"`` — halt and notify SwarmGuardian.

    Raises
    ------
    TypeError
        If a field has another type than the one declared here. A bool is
        no number, and ``allowed_tools`` must be a list of str.
    ValueError
        If the policy is unknown, the threshold is outside [0, 1] or NaN,
        a budget is not positive, or ``max_wall_seconds`` is NaN or infinite.
    """

    agent_id: str = ""
    role: str = "general"
    coherence_threshold: float = 0.60
    allowed_tools: list[str] = field(default_factory=list)
    max_steps: int = 50
    max_tokens: int = 500_000
    max_wall_seconds: float = 300.0
    escalation_policy: str = "warn"

    def __post_init__(self) -> None:
        """Validate every field's type, then the policy, threshold and budgets."""
        _text("agent_id", self.agent_id)
        _text("role", self.role)
        _real("coherence_threshold", self.coherence_threshold)
        _tools(self.allowed_tools, tuple_allowed=False)
        _count("max_steps", self.max_steps)
        _count("max_tokens", self.max_tokens)
        _real("max_wall_seconds", self.max_wall_seconds)
        _text("escalation_policy", self.escalation_policy)
        if self.escalation_policy not in ("warn", "halt", "quarantine"):
            raise ValueError(
                f"escalation_policy must be 'warn', 'halt', or 'quarantine', "
                f"got {self.escalation_policy!r}"
            )
        if not 0.0 <= self.coherence_threshold <= 1.0:
            raise ValueError(
                f"coherence_threshold must be in [0, 1], got {self.coherence_threshold}"
            )
        # These feed LoopMonitor, where max_tokens == 0 divides by zero; reject
        # non-positive budgets at the profile boundary too.
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
        # LoopMonitor halts on ``elapsed > max_wall_seconds``, which is never
        # true for NaN or infinity, so both are refused with the non-positive.
        if not (math.isfinite(self.max_wall_seconds) and self.max_wall_seconds > 0):
            raise ValueError(
                "max_wall_seconds must be a finite number > 0, "
                f"got {self.max_wall_seconds}"
            )

    @classmethod
    def for_role(cls, role: str, **overrides: object) -> AgentProfile:
        """Create a profile with role-based defaults.

        Looks up ``ROLE_DEFAULTS[role]`` for sensible defaults, then
        applies any keyword overrides on top.

        Parameters
        ----------
        role : str
            One of the predefined roles or a custom string.
        **overrides
            Any ``AgentProfile`` field to override.

        Returns
        -------
        AgentProfile

        Raises
        ------
        TypeError
            If an override is not a profile field or has another type.
        ValueError
            If a value is out of its range.
        """
        values: dict[str, object] = dict(ROLE_DEFAULTS.get(role, {}))
        values["role"] = role
        if "agent_id" not in overrides:
            values["agent_id"] = _next_id(role)
        values.update(overrides)
        return cls(**_profile_fields(values))

    def to_dict(self) -> dict[str, object]:
        """Serialise to a plain dict (JSON-safe)."""
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "coherence_threshold": self.coherence_threshold,
            "allowed_tools": list(self.allowed_tools),
            "max_steps": self.max_steps,
            "max_tokens": self.max_tokens,
            "max_wall_seconds": self.max_wall_seconds,
            "escalation_policy": self.escalation_policy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> AgentProfile:
        """Deserialise from a plain dict, ignoring keys that are not fields.

        Parameters
        ----------
        data : Mapping[str, object]
            Decoded fields, as :meth:`to_dict` writes them.

        Returns
        -------
        AgentProfile

        Raises
        ------
        TypeError
            If a field's value has another type.
        ValueError
            If a value is out of its range.
        """
        return cls(
            **_profile_fields(
                {name: value for name, value in data.items() if name in _FIELD_NAMES}
            )
        )
