# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — ReDoS guard for operator-supplied regexes

"""Validate operator-supplied regexes before compilation (KIMI-B).

Policy YAML patterns and sanitiser ``extra_patterns``/``allowlist``
entries come from deployment configuration — a semi-trusted source.
A pattern like ``(a+)+$`` compiles fine but backtracks catastrophically
on crafted input, so every such pattern passes through
:func:`ensure_safe_pattern`, which rejects the classic ReDoS shape:
an unbounded repeat nested inside another unbounded repeat. Bound the
inner repetition (``(?:a{1,64})+`` style) or restructure the pattern
to clear the guard; the error says which construct was rejected.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

# The package floor is Python 3.11, where the sre parser lives at
# re._parser (private but stable across 3.11-3.13; the guard's tests
# exercise it on every supported version in CI). The type stubs describe
# it under its public alias sre_parse, which on 3.11+ re-exports
# re._parser unchanged and warns on import, so only the type checker
# reads that name.
if TYPE_CHECKING:
    import sre_parse as _sre_parser
else:
    from re import _parser as _sre_parser

__all__ = ["ensure_safe_pattern"]

#: Operator patterns have no business being longer than this.
_MAX_PATTERN_LENGTH = 4096

#: A bounded repeat above this count is treated as unbounded — ``{2,4000}``
#: backtracks just as catastrophically as ``+`` when nested.
_UNBOUNDED_FLOOR = 256

#: The parser's repeat constructs: greedy, lazy and possessive.
_REPEATS = frozenset({"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"})


def ensure_safe_pattern(
    pattern: str,
    *,
    source: str,
    flags: int = 0,
) -> re.Pattern[str]:
    """Validate and compile one operator-supplied regex.

    Parameters
    ----------
    pattern : str
        The regex text from configuration.
    source : str
        Human-readable origin (policy name, sanitiser category) used in
        error messages.
    flags : int
        Flags forwarded to :func:`re.compile`.

    Returns
    -------
    re.Pattern[str]
        The compiled pattern.

    Raises
    ------
    ValueError
        If the pattern does not compile, exceeds the length bound, or
        contains an unbounded repeat nested inside another unbounded
        repeat (the catastrophic-backtracking shape).
    """
    if len(pattern) > _MAX_PATTERN_LENGTH:
        raise ValueError(
            f"regex for {source} is {len(pattern)} chars long "
            f"(limit {_MAX_PATTERN_LENGTH})"
        )
    try:
        parsed = _sre_parser.parse(pattern, flags)
    except re.error as exc:
        raise ValueError(f"invalid regex for {source}: {exc}") from exc
    if _has_nested_unbounded_repeat(parsed, inside_unbounded=False):
        raise ValueError(
            f"regex for {source} nests an unbounded repeat inside another "
            "unbounded repeat (catastrophic backtracking, e.g. '(a+)+'); "
            "bound the repetition, e.g. '{1,64}'"
        )
    return re.compile(pattern, flags)


def _items(arg: object, size: int) -> tuple[object, ...]:
    """Return ``arg`` when it is a tuple of ``size`` items, else ``()``."""
    if isinstance(arg, tuple) and len(arg) == size:
        items: tuple[object, ...] = arg
        return items
    return ()


def _subpatterns(*values: object) -> list[_sre_parser.SubPattern]:
    """Return the values that are parsed subpatterns, in order.

    A list of subpatterns, as a branch holds, is flattened. Other values,
    such as the ``None`` of a conditional group without a "no" branch, are
    skipped.
    """
    found: list[_sre_parser.SubPattern] = []
    for value in values:
        if isinstance(value, _sre_parser.SubPattern):
            found.append(value)
        elif isinstance(value, list):
            alternatives: list[object] = value
            found.extend(_subpatterns(*alternatives))
    return found


def _nested(name: str, arg: object) -> tuple[list[_sre_parser.SubPattern], bool]:
    """Return the subpatterns nested in one parsed construct.

    Parameters
    ----------
    name : str
        The construct's opcode name, such as ``"MAX_REPEAT"``.
    arg : object
        The construct's argument from the parser.

    Returns
    -------
    tuple[list[SubPattern], bool]
        The nested subpatterns, and whether the construct is a repeat
        without a usable bound. A repeat whose bound is not an int counts
        as unbounded, so a parser shape the guard does not know fails
        closed.
    """
    if name in _REPEATS:
        items = _items(arg, 3)
        bound = items[1] if items else None
        unbounded = (
            not isinstance(bound, int)
            or bound == _sre_parser.MAXREPEAT
            or bound >= _UNBOUNDED_FLOOR
        )
        return _subpatterns(*items[2:]), unbounded
    if name == "SUBPATTERN":
        return _subpatterns(*_items(arg, 4)[3:]), False
    if name == "BRANCH":
        return _subpatterns(*_items(arg, 2)[1:]), False
    if name in ("ASSERT", "ASSERT_NOT"):
        return _subpatterns(*_items(arg, 2)[1:]), False
    if name == "GROUPREF_EXISTS":
        return _subpatterns(*_items(arg, 3)[1:]), False
    if name == "ATOMIC_GROUP":
        return _subpatterns(arg), False
    return [], False


def _has_nested_unbounded_repeat(
    parsed: _sre_parser.SubPattern, *, inside_unbounded: bool
) -> bool:
    """Walk one parsed subpattern for the nested-unbounded-repeat shape.

    Every construct that holds a subpattern is walked: repeats, groups,
    branches, lookarounds, atomic groups and both arms of a conditional
    group.
    """
    for op, arg in parsed.data:
        children, unbounded = _nested(str(op), arg)
        if unbounded and inside_unbounded:
            return True
        for child in children:
            if _has_nested_unbounded_repeat(
                child, inside_unbounded=inside_unbounded or unbounded
            ):
                return True
    return False
