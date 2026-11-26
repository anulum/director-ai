# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — trajectory safety specifications are typed LTL formulas
"""Trajectory safety specifications must be LTL formulas, checked on entry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import pytest

from director_ai.core.config import DirectorConfig
from director_ai.core.temporal_logic import (
    Formula,
    G,
    TrajectorySafetyMonitor,
    and_,
    atom,
    default_agent_safety_specs,
    not_,
    or_,
)
from director_ai.guard import ProductionGuard


def _violations(monitor: TrajectorySafetyMonitor) -> list[object]:
    """Return the names of the violated specifications in ``monitor``'s report."""
    violations = monitor.report()["violations"]
    assert isinstance(violations, list)
    return violations


def test_default_specifications_are_formulas() -> None:
    """Every built-in specification is a formula a monitor can run."""
    specs = default_agent_safety_specs()

    assert specs
    assert all(isinstance(formula, Formula) for formula in specs.values())
    rows = TrajectorySafetyMonitor(specs).report()["specs"]
    assert isinstance(rows, list)
    names: set[object] = set()
    for row in rows:
        assert isinstance(row, dict)
        names.add(row["name"])
    assert names == set(specs)


def test_any_mapping_of_formulas_is_accepted() -> None:
    """A read-only mapping of formulas runs like a dict of them."""
    specs = MappingProxyType({"never_p": G(not_(atom("p")))})

    monitor = TrajectorySafetyMonitor(specs)
    monitor.observe({"p"})

    assert _violations(monitor) == ["never_p"]


def test_a_specification_that_is_not_a_formula_is_refused_by_name() -> None:
    """An unparsed formula string is refused when the monitor is built."""
    specs: Mapping[str, object] = {
        "never_calls_external_api": G(not_(atom("external_api_call"))),
        "written_as_text": "G !external_api_call",
    }
    build: Callable[..., TrajectorySafetyMonitor] = TrajectorySafetyMonitor

    with pytest.raises(TypeError, match="'written_as_text' must be a Formula, got str"):
        build(specs)


def test_the_guard_monitor_refuses_the_same_specification() -> None:
    """The guard's trajectory monitor checks the specifications it is given."""
    guard = ProductionGuard(DirectorConfig(use_nli=False, llm_provider="mock"))
    monitor_for: Callable[..., TrajectorySafetyMonitor] = guard.trajectory_monitor

    with pytest.raises(TypeError, match="'plain' must be a Formula, got int"):
        monitor_for({"plain": 1})


def test_the_guard_monitor_runs_formula_specifications() -> None:
    """The guard's trajectory monitor runs the formulas it is given."""
    guard = ProductionGuard(DirectorConfig(use_nli=False, llm_provider="mock"))

    monitor = guard.trajectory_monitor({"never_p": G(not_(atom("p")))})
    monitor.observe({"p"})

    assert _violations(monitor) == ["never_p"]


def test_nested_conjunctions_and_disjunctions_flatten() -> None:
    """Nested ``and_`` and ``or_`` operands flatten into one level."""
    a, b, c = atom("a"), atom("b"), atom("c")

    assert and_(and_(a, b), c) == and_(a, b, c)
    assert or_(a, or_(b, c)) == or_(a, b, c)
    assert and_(or_(a, b), c) != and_(a, b, c)
    assert or_(and_(a, b), c) != or_(a, b, c)
