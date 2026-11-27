# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the benchmark constants keep their own docstrings
"""``RESULTS_ENV`` and ``COMMIT_REVISION`` are each documented by their own string.

Readers and documentation tools take a bare string right after an assignment
as that name's documentation, PEP 257's attribute docstring. The revision pin
put ``COMMIT_REVISION`` and its docstring between ``RESULTS_ENV`` and its
string, which then read as a second docstring of ``COMMIT_REVISION``. This
check pairs each assignment in ``benchmarks/_common.py`` with the string
directly after it. Both the displaced order and a swapped order fail it.
"""

from __future__ import annotations

import ast
from itertools import pairwise
from pathlib import Path

COMMON = Path(__file__).resolve().parents[1] / "benchmarks" / "_common.py"


def _attribute_docstrings(source: str) -> dict[str, str]:
    """Return each module-level name with the string directly after its assignment.

    Parameters
    ----------
    source : str
        Python source text.

    Returns
    -------
    dict[str, str]
        Each name assigned at module level and followed directly by a string
        statement, bound to that string.
    """
    documented: dict[str, str] = {}
    for before, statement in pairwise(ast.parse(source).body):
        if (
            isinstance(before, ast.Assign)
            and isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Constant)
            and isinstance(statement.value.value, str)
        ):
            for target in before.targets:
                if isinstance(target, ast.Name):
                    documented[target.id] = statement.value.value
    return documented


def test_the_pairing_follows_the_string_directly_after_each_name() -> None:
    """A string after another string documents nothing new."""
    source = (
        'FIRST = "a"\n'
        'SECOND = "b"\n'
        '"""Documents SECOND."""\n'
        '"""Detached from FIRST."""\n'
    )
    assert _attribute_docstrings(source) == {"SECOND": "Documents SECOND."}


def test_the_results_variable_and_the_revision_pattern_keep_their_docstrings() -> None:
    """Each of the two constants is documented by its own string."""
    documented = _attribute_docstrings(COMMON.read_text(encoding="utf-8"))
    assert "benchmark results" in documented["RESULTS_ENV"]
    assert "commit id" in documented["COMMIT_REVISION"]
