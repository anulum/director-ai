# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Tests for ``director_ai.agentic.agent_profile``.

Covers construction, role defaults, validation, field types, serialisation,
factory methods, and edge cases.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable

import pytest

import director_ai.agentic.agent_profile as profile_module
from director_ai.agentic.agent_profile import ROLE_DEFAULTS, AgentProfile

# ── Construction ────────────────────────────────────────────────────────


class TestConstruction:
    """Direct construction keeps defaults and the given fields."""

    def test_defaults(self) -> None:
        """An agent id alone gives the general defaults."""
        p = AgentProfile(agent_id="a1")
        assert p.role == "general"
        assert p.coherence_threshold == 0.60
        assert p.max_steps == 50
        assert p.escalation_policy == "warn"
        assert p.allowed_tools == []

    def test_custom_fields(self) -> None:
        """Every given field is kept as given."""
        p = AgentProfile(
            agent_id="med-1",
            role="reviewer",
            coherence_threshold=0.85,
            allowed_tools=["search", "cite"],
            max_steps=20,
            escalation_policy="halt",
        )
        assert p.agent_id == "med-1"
        assert p.role == "reviewer"
        assert p.coherence_threshold == 0.85
        assert p.allowed_tools == ["search", "cite"]
        assert p.max_steps == 20

    def test_frozen(self) -> None:
        """A profile's fields cannot be reassigned."""
        p = AgentProfile(agent_id="a1")
        name = "role"
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(p, name, "changed")
        assert p.role == "general"


# ── Validation ──────────────────────────────────────────────────────────


class TestValidation:
    """Out-of-range values are refused at construction."""

    def test_invalid_escalation_policy(self) -> None:
        """An unknown escalation policy is refused."""
        with pytest.raises(ValueError, match="escalation_policy"):
            AgentProfile(agent_id="a1", escalation_policy="invalid")

    def test_threshold_too_high(self) -> None:
        """A coherence threshold above one is refused."""
        with pytest.raises(ValueError, match="coherence_threshold"):
            AgentProfile(agent_id="a1", coherence_threshold=1.5)

    def test_threshold_too_low(self) -> None:
        """A coherence threshold below zero is refused."""
        with pytest.raises(ValueError, match="coherence_threshold"):
            AgentProfile(agent_id="a1", coherence_threshold=-0.1)

    def test_threshold_boundary_zero(self) -> None:
        """A coherence threshold of exactly zero is accepted."""
        p = AgentProfile(agent_id="a1", coherence_threshold=0.0)
        assert p.coherence_threshold == 0.0

    def test_threshold_boundary_one(self) -> None:
        """A coherence threshold of exactly one is accepted."""
        p = AgentProfile(agent_id="a1", coherence_threshold=1.0)
        assert p.coherence_threshold == 1.0

    def test_all_valid_policies(self) -> None:
        """Each of the three escalation policies is accepted."""
        for policy in ("warn", "halt", "quarantine"):
            p = AgentProfile(agent_id="a1", escalation_policy=policy)
            assert p.escalation_policy == policy

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("max_tokens", 0),
            ("max_tokens", -1),
            ("max_steps", 0),
            ("max_wall_seconds", 0.0),
            ("max_wall_seconds", -5.0),
        ],
    )
    def test_non_positive_budgets_rejected(self, field: str, value: float) -> None:
        """A budget of zero or less is refused by name."""
        # Regression: max_tokens=0 reached LoopMonitor and divided by zero.
        with pytest.raises(ValueError, match=field):
            AgentProfile.from_dict({"agent_id": "a1", field: value})

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("coherence_threshold", float("nan")),
            ("coherence_threshold", float("inf")),
            ("max_wall_seconds", float("nan")),
            ("max_wall_seconds", float("inf")),
        ],
        ids=["threshold-nan", "threshold-inf", "time-nan", "time-inf"],
    )
    def test_a_non_finite_threshold_or_time_budget_is_refused(
        self, field: str, value: float
    ) -> None:
        """NaN and infinity are refused by name, so the loop limits stay real."""
        with pytest.raises(ValueError, match=field):
            AgentProfile.from_dict({"agent_id": "a1", field: value})


# ── Field types ─────────────────────────────────────────────────────────


class TestFieldTypes:
    """Every way in refuses a field value of the wrong type by name."""

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("agent_id", 7),
            ("role", None),
            ("coherence_threshold", "0.7"),
            ("coherence_threshold", True),
            ("allowed_tools", "search"),
            ("allowed_tools", ["search", 3]),
            ("max_steps", "50"),
            ("max_steps", True),
            ("max_tokens", 1.5),
            ("max_wall_seconds", "60"),
            ("escalation_policy", 1),
        ],
    )
    def test_from_dict_refuses_a_wrong_type(self, field: str, value: object) -> None:
        """Decoded data with a value of the wrong type is refused."""
        with pytest.raises(TypeError, match=field):
            AgentProfile.from_dict({"agent_id": "a1", field: value})

    def test_for_role_refuses_a_wrong_type(self) -> None:
        """An override of the wrong type is refused."""
        with pytest.raises(TypeError, match="max_steps"):
            AgentProfile.for_role("coder", max_steps="many")

    def test_for_role_refuses_an_unknown_field(self) -> None:
        """An override that names no field is refused."""
        with pytest.raises(TypeError, match="no field 'budget'"):
            AgentProfile.for_role("coder", budget=10)

    def test_construction_refuses_a_wrong_type(self) -> None:
        """Direct construction checks the same types at run time."""
        # Called through an untyped callable, the way decoded or dynamic
        # arguments reach it: the runtime check is what is under test here.
        construct: Callable[..., AgentProfile] = AgentProfile
        with pytest.raises(TypeError, match="allowed_tools"):
            construct(agent_id="a1", allowed_tools=("search",))
        with pytest.raises(TypeError, match="max_steps"):
            construct(agent_id="a1", max_steps=True)

    def test_a_tool_that_is_no_str_is_named_by_index(self) -> None:
        """Both ways in name the first tool that is not a str."""
        construct: Callable[..., AgentProfile] = AgentProfile
        decoded = {"agent_id": "a1", "allowed_tools": ["search", 3]}
        with pytest.raises(
            TypeError, match=r"allowed_tools\[1\] must be a str, got int"
        ):
            AgentProfile.from_dict(decoded)
        with pytest.raises(TypeError, match=r"allowed_tools\[0\] must be a str"):
            construct(agent_id="a1", allowed_tools=[None])

    def test_every_profile_field_is_read_from_a_mapping(self) -> None:
        """Both mapping ways in accept every dataclass field, so none is dropped.

        ``for_role`` takes the role as its argument and every other field as
        an override.
        """
        original = AgentProfile(
            agent_id="f1",
            role="reviewer",
            coherence_threshold=0.9,
            allowed_tools=["cite"],
            max_steps=7,
            max_tokens=9,
            max_wall_seconds=3.0,
            escalation_policy="halt",
        )
        written = original.to_dict()
        names = {item.name for item in dataclasses.fields(AgentProfile)}
        assert set(written) == names
        assert names == profile_module._FIELD_NAMES
        assert AgentProfile.from_dict(written) == original
        overrides = {name: value for name, value in written.items() if name != "role"}
        assert AgentProfile.for_role("reviewer", **overrides) == original
        for name, value in overrides.items():
            overridden = AgentProfile.for_role("general", **{name: value})
            assert overridden.to_dict()[name] == value

    def test_mappings_take_a_tuple_of_tools_as_a_list(self) -> None:
        """``from_dict`` and ``for_role`` store a tuple of tools as a list."""
        decoded = AgentProfile.from_dict({"agent_id": "a1", "allowed_tools": ("a",)})
        overridden = AgentProfile.for_role("coder", allowed_tools=("a", "b"))
        assert decoded.allowed_tools == ["a"]
        assert overridden.allowed_tools == ["a", "b"]

    def test_an_integer_threshold_is_stored_as_a_float(self) -> None:
        """A whole-number threshold from decoded data becomes a float."""
        p = AgentProfile.from_dict({"agent_id": "a1", "coherence_threshold": 1})
        assert p.coherence_threshold == 1.0
        assert isinstance(p.coherence_threshold, float)

    def test_a_profile_keeps_its_own_copy_of_the_tools(self) -> None:
        """Changing the caller's tool list later leaves the profile unchanged."""
        decoded_tools = ["search"]
        overridden_tools = ["cite"]
        decoded = AgentProfile.from_dict(
            {"agent_id": "a1", "allowed_tools": decoded_tools}
        )
        overridden = AgentProfile.for_role("coder", allowed_tools=overridden_tools)

        decoded_tools.append("shell")
        overridden_tools.append("shell")

        assert decoded.allowed_tools == ["search"]
        assert overridden.allowed_tools == ["cite"]

    def test_decoded_data_without_an_agent_id_keeps_the_default(self) -> None:
        """A mapping without ``agent_id`` gives the field's default, an empty id.

        Every field absent from the mapping keeps its default, as for any
        other field; ``from_dict`` generates no id, unlike ``for_role``.
        """
        p = AgentProfile.from_dict({"role": "coder", "max_steps": 7})
        assert p == AgentProfile(role="coder", max_steps=7)
        assert p.agent_id == ""


# ── Role Defaults ───────────────────────────────────────────────────────


class TestRoleDefaults:
    """``for_role`` applies each role's defaults, then the overrides."""

    def test_researcher_defaults(self) -> None:
        """The researcher role has its own threshold and budget."""
        p = AgentProfile.for_role("researcher")
        assert p.role == "researcher"
        assert p.coherence_threshold == 0.65
        assert p.max_steps == 100
        assert p.escalation_policy == "warn"

    def test_summariser_defaults(self) -> None:
        """The summariser role halts and has a short budget."""
        p = AgentProfile.for_role("summariser")
        assert p.coherence_threshold == 0.72
        assert p.max_steps == 30
        assert p.escalation_policy == "halt"

    def test_coder_defaults(self) -> None:
        """The coder role has a low threshold and a long budget."""
        p = AgentProfile.for_role("coder")
        assert p.coherence_threshold == 0.55
        assert p.max_steps == 200

    def test_reviewer_defaults(self) -> None:
        """The reviewer role has the highest threshold."""
        p = AgentProfile.for_role("reviewer")
        assert p.coherence_threshold == 0.80

    def test_planner_defaults(self) -> None:
        """The planner role keeps the general threshold."""
        p = AgentProfile.for_role("planner")
        assert p.coherence_threshold == 0.60

    def test_executor_defaults(self) -> None:
        """The executor role has its own threshold."""
        p = AgentProfile.for_role("executor")
        assert p.coherence_threshold == 0.70

    def test_all_roles_have_required_fields(self) -> None:
        """Every predefined role gives an in-range profile."""
        for role in ROLE_DEFAULTS:
            p = AgentProfile.for_role(role)
            assert p.role == role
            assert 0.0 <= p.coherence_threshold <= 1.0
            assert p.max_steps > 0
            assert p.max_tokens > 0
            assert p.max_wall_seconds > 0

    def test_unknown_role_uses_general_defaults(self) -> None:
        """A role with no defaults keeps the general ones."""
        p = AgentProfile.for_role("alien")
        assert p.role == "alien"
        assert p.coherence_threshold == 0.60
        assert p.max_steps == 50

    def test_override_role_defaults(self) -> None:
        """An override replaces one default and keeps the others."""
        p = AgentProfile.for_role("researcher", coherence_threshold=0.90)
        assert p.role == "researcher"
        assert p.coherence_threshold == 0.90
        assert p.max_steps == 100

    def test_custom_agent_id(self) -> None:
        """An explicit agent id is kept."""
        p = AgentProfile.for_role("coder", agent_id="my-coder")
        assert p.agent_id == "my-coder"


# ── Auto-ID Generation ─────────────────────────────────────────────────


def _number(agent_id: str) -> int:
    return int(agent_id.rsplit("-", 1)[1])


class TestAutoId:
    """Generated agent ids count up per role."""

    def test_sequential_ids(self) -> None:
        """Two generated ids of one role are consecutive."""
        role = "test_unique_role_for_sequence"
        first = AgentProfile.for_role(role).agent_id
        second = AgentProfile.for_role(role).agent_id
        assert first.startswith(f"{role}-")
        assert _number(second) == _number(first) + 1

    def test_for_role_generates_id(self) -> None:
        """Without an agent id, one is generated from the role."""
        p = AgentProfile.for_role("summariser")
        assert p.agent_id.startswith("summariser-")

    def test_an_explicit_id_does_not_use_a_number(self) -> None:
        """An explicit agent id leaves the role's sequence unchanged."""
        role = "test_unique_role_for_explicit_id"
        before = AgentProfile.for_role(role).agent_id
        AgentProfile.for_role(role, agent_id="named")
        after = AgentProfile.for_role(role).agent_id
        assert _number(after) == _number(before) + 1


# ── Serialisation ───────────────────────────────────────────────────────


class TestSerialisation:
    """``to_dict`` and ``from_dict`` round-trip a profile."""

    def test_to_dict(self) -> None:
        """Every field is written under its own name."""
        p = AgentProfile(
            agent_id="s1",
            role="summariser",
            coherence_threshold=0.72,
            allowed_tools=["search"],
            max_steps=30,
            max_tokens=200_000,
            max_wall_seconds=120.0,
            escalation_policy="halt",
        )
        d = p.to_dict()
        assert d["agent_id"] == "s1"
        assert d["role"] == "summariser"
        assert d["coherence_threshold"] == 0.72
        assert d["allowed_tools"] == ["search"]
        assert d["max_steps"] == 30
        assert d["escalation_policy"] == "halt"

    def test_from_dict(self) -> None:
        """Every decoded field is read back."""
        d: dict[str, object] = {
            "agent_id": "r1",
            "role": "reviewer",
            "coherence_threshold": 0.85,
            "allowed_tools": ["cite"],
            "max_steps": 20,
            "max_tokens": 100_000,
            "max_wall_seconds": 60.0,
            "escalation_policy": "halt",
        }
        p = AgentProfile.from_dict(d)
        assert p.agent_id == "r1"
        assert p.role == "reviewer"
        assert p.coherence_threshold == 0.85

    def test_roundtrip(self) -> None:
        """A written profile reads back equal."""
        original = AgentProfile.for_role("coder", agent_id="c1")
        restored = AgentProfile.from_dict(original.to_dict())
        assert original == restored

    def test_json_roundtrip(self) -> None:
        """A profile survives JSON encoding and decoding."""
        original = AgentProfile.for_role("reviewer", agent_id="j0", allowed_tools=["x"])
        restored = AgentProfile.from_dict(json.loads(json.dumps(original.to_dict())))
        assert original == restored

    def test_from_dict_ignores_extra_keys(self) -> None:
        """Keys that are not fields are ignored."""
        d: dict[str, object] = {
            "agent_id": "x",
            "role": "general",
            "extra_key": "ignored",
        }
        p = AgentProfile.from_dict(d)
        assert p.agent_id == "x"

    def test_to_dict_is_json_safe(self) -> None:
        """The written dict encodes as JSON."""
        p = AgentProfile.for_role("researcher", agent_id="j1")
        s = json.dumps(p.to_dict())
        assert "j1" in s
