# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the ReDoS guard walks every construct that nests a pattern
"""The ReDoS guard finds a nested unbounded repeat inside any construct."""

from __future__ import annotations

import importlib
import re
import warnings

import pytest

from director_ai.core.safety import _regex_guard
from director_ai.core.safety._regex_guard import ensure_safe_pattern


@pytest.mark.parametrize(
    "pattern",
    [
        r"(a)?(?(1)(b+)+$|c)",
        r"(a)?(?(1)c|(b+)+$)",
        r"(a)?(?(1)(?:x|(b+)+)$)",
        r"((a+))+",
        r"x|(a+)+",
        r"(?=(a+)+$)",
        r"(?!(a+)+$)",
        r"(?>(a+)+)b",
        r"(a+?)+$",
        r"(a++)+$",
        r"(a{1,300})+$",
        r"(a+){2,}$",
    ],
    ids=[
        "conditional-yes-arm",
        "conditional-no-arm",
        "conditional-branch",
        "nested-groups",
        "branch",
        "lookahead",
        "negative-lookahead",
        "atomic-group",
        "lazy-inner",
        "possessive-inner",
        "bound-above-floor",
        "open-outer-bound",
    ],
)
def test_a_nested_unbounded_repeat_is_refused_in_every_construct(
    pattern: str,
) -> None:
    """Each construct that holds a subpattern is walked for the shape."""
    with pytest.raises(ValueError, match="nests an unbounded repeat"):
        ensure_safe_pattern(pattern, source="test")


@pytest.mark.parametrize(
    "pattern",
    [
        r"(a)?(?(1)b+|c)",
        r"(a)?(?(1)b)",
        r"(a{1,64})+$",
        r"(?:ab)+c",
        r"(?=a+)b+",
        r"[a-z]+@[a-z]+\.com",
    ],
    ids=[
        "conditional-single-repeat",
        "conditional-without-no-arm",
        "bound-below-floor",
        "plain-repeat",
        "lookahead-beside-repeat",
        "email-like",
    ],
)
def test_a_pattern_without_the_shape_compiles(pattern: str) -> None:
    """A pattern with no unbounded repeat inside another one is compiled."""
    compiled = ensure_safe_pattern(pattern, source="test")

    assert isinstance(compiled, re.Pattern)
    assert compiled.pattern == pattern


def test_a_repeat_whose_bound_cannot_be_read_counts_as_unbounded() -> None:
    """An unknown parser shape for a repeat fails closed."""
    children, unbounded = _regex_guard._nested("MAX_REPEAT", (0, "many", None))

    assert children == []
    assert unbounded is True
    assert _regex_guard._nested("MAX_REPEAT", (0, 5)) == ([], True)


def test_a_construct_of_another_shape_holds_no_subpattern() -> None:
    """Arguments of an unexpected shape give no subpatterns to walk."""
    assert _regex_guard._nested("SUBPATTERN", ("not", "a", "group")) == ([], False)
    assert _regex_guard._nested("BRANCH", None) == ([], False)
    assert _regex_guard._nested("LITERAL", 97) == ([], False)


def test_the_typed_parser_alias_is_the_runtime_parser() -> None:
    """``sre_parse``, which types the guard, re-exports ``re._parser`` itself.

    The guard is type-checked against the ``sre_parse`` stub and runs on
    ``re._parser``. This holds only while ``sre_parse`` hands out the same
    objects, so a Python that changed that fails here.
    """
    runtime = importlib.import_module("re._parser")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        typed = importlib.import_module("sre_parse")

    assert vars(_regex_guard)["_sre_parser"] is runtime
    assert typed.parse is runtime.parse
    assert typed.SubPattern is runtime.SubPattern
    assert typed.MAXREPEAT is runtime.MAXREPEAT
