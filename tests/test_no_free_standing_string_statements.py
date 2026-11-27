# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — no tracked Python file has a free-standing string statement
"""Every string statement is a docstring or documents the assignment above it.

Readers and documentation tools take a bare string right after an assignment as
that name's documentation: PEP 257's attribute docstring. PEP 257 also admits
additional docstrings, a string right after another docstring. This repository
refuses those, because a moved assignment turns a detached attribute docstring
into exactly one, and nothing in the syntax tells them apart. That is how
``benchmarks/_common.py`` once lost ``RESULTS_ENV``'s documentation.

The rule, read from the syntax tree across every statement list (including
nested ``if``/``elif``/``else``, loops, ``with``, ``try``/``except``/``finally``,
and ``match``/``case`` suites): a string statement is allowed only as the first
statement of a module, class or function body (its docstring) or directly after
an assignment or an annotated assignment (an attribute docstring). The scan
covers every tracked Python file via NUL-delimited ``git ls-files -z`` and
names each refusal as ``path:line``.
"""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_DOCSTRING_SCOPES = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _is_string_expr(statement: ast.stmt) -> bool:
    """Return whether ``statement`` is a bare string expression statement."""
    return (
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Constant)
        and isinstance(statement.value.value, str)
    )


def _statement_suites(node: ast.AST) -> Iterator[tuple[list[ast.stmt], bool]]:
    """Yield ``(statements, allows_leading_docstring)`` for every statement list on ``node``."""
    for field, value in ast.iter_fields(node):
        if (
            isinstance(value, list)
            and value
            and all(isinstance(item, ast.stmt) for item in value)
        ):
            allows_docstring = field == "body" and isinstance(node, _DOCSTRING_SCOPES)
            yield value, allows_docstring


def free_strings(source: str, path: str) -> list[str]:
    """Return ``path:line`` for each string statement the rule refuses.

    Parameters
    ----------
    source : str
        Python source text.
    path : str
        The name used in each refusal.

    Returns
    -------
    list[str]
        One ``path:line`` per refused string statement, in line order.
    """
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        for statements, allows_docstring in _statement_suites(node):
            for index, statement in enumerate(statements):
                if not _is_string_expr(statement):
                    continue
                if index == 0:
                    if not allows_docstring:
                        lines.append(statement.lineno)
                    continue
                if not isinstance(statements[index - 1], (ast.Assign, ast.AnnAssign)):
                    lines.append(statement.lineno)
    return [f"{path}:{line}" for line in sorted(lines)]


def _tracked_python_files(root: Path) -> list[str]:
    """Return all tracked ``*.py`` paths under ``root`` using NUL-delimited Git output."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [path for path in listed.stdout.split("\0") if path]


def test_a_docstring_detached_by_a_moved_assignment_is_refused() -> None:
    """The RESULTS_ENV shape: a new assignment pushed between a name and its string."""
    source = (
        '"""Module docstring."""\n'
        "import re\n"
        'RESULTS_ENV = "DIRECTOR_BENCHMARK_RESULTS_DIR"\n'
        'COMMIT_REVISION = re.compile(r"[0-9a-f]{40}")\n'
        '"""A full Git commit id."""\n'
        '"""Environment variable naming the results directory."""\n'
    )
    assert free_strings(source, "benchmarks/_common.py") == ["benchmarks/_common.py:6"]


def test_additional_docstrings_and_strings_after_other_statements_are_refused() -> None:
    """A second docstring and a string after an import, a call or a definition fail."""
    source = (
        '"""Module docstring."""\n'
        '"""Additional module docstring."""\n'
        "import os\n"
        '"""After an import."""\n'
        "class Settings:\n"
        '    """Class docstring."""\n'
        "    def run(self) -> None:\n"
        '        """Method docstring."""\n'
        "        os.getcwd()\n"
        '        """After a call."""\n'
        '    """After a method."""\n'
    )
    assert free_strings(source, "pkg/mod.py") == [
        "pkg/mod.py:2",
        "pkg/mod.py:4",
        "pkg/mod.py:10",
        "pkg/mod.py:11",
    ]


def test_nested_statement_suites_refuse_free_standing_strings() -> None:
    """Nested if/else, try/except/finally, loop, with and match/case suites refuse bare strings."""
    source = (
        '"""Module docstring."""\n'
        "def inspect(flag: bool, value: int, ctx: object) -> None:\n"
        '    """Function docstring."""\n'
        "    if flag:\n"
        '        """Leading string in if."""\n'
        "    else:\n"
        "        abs(value)\n"
        '        """After call in else."""\n'
        "    try:\n"
        '        """Leading string in try."""\n'
        "    except ValueError:\n"
        "        abs(value)\n"
        '        """After call in except."""\n'
        "    finally:\n"
        '        """Leading string in finally."""\n'
        "    match value:\n"
        "        case 1:\n"
        "            abs(value)\n"
        '            """After call in match case."""\n'
        "        case _:\n"
        '            """Leading string in wildcard case."""\n'
    )
    assert free_strings(source, "pkg/nested.py") == [
        "pkg/nested.py:5",
        "pkg/nested.py:8",
        "pkg/nested.py:10",
        "pkg/nested.py:13",
        "pkg/nested.py:15",
        "pkg/nested.py:19",
        "pkg/nested.py:21",
    ]


def test_docstrings_and_attribute_docstrings_pass() -> None:
    """Body docstrings in every scope and strings after assignments (top-level or nested) pass."""
    source = (
        '"""Module docstring."""\n'
        "LIMIT = 3\n"
        '"""Documents LIMIT."""\n'
        "NAME: str = 'guard'\n"
        '"""Documents NAME."""\n'
        "if LIMIT > 0:\n"
        "    CONDITIONAL = 1\n"
        '    """Documents CONDITIONAL inside if."""\n'
        "try:\n"
        "    FALLBACK: str = 'ok'\n"
        '    """Documents FALLBACK inside try."""\n'
        "except RuntimeError:\n"
        "    RECOVERED = 'no'\n"
        '    """Documents RECOVERED inside except."""\n'
        "match LIMIT:\n"
        "    case 3:\n"
        "        MATCHED: int = 3\n"
        '        """Documents MATCHED inside match case."""\n'
        "class Settings:\n"
        '    """Class docstring."""\n'
        "    size = 1\n"
        '    """Documents size."""\n'
        "    label: str = 'x'\n"
        '    """Documents label."""\n'
        "    def run(self) -> None:\n"
        '        """Method docstring."""\n'
        "async def serve() -> None:\n"
        '    """Coroutine docstring."""\n'
        "def build() -> None:\n"
        '    """Function docstring."""\n'
    )
    assert free_strings(source, "pkg/mod.py") == []


def test_tracked_python_files_handles_paths_with_spaces(tmp_path: Path) -> None:
    """NUL-delimited Git listing preserves tracked Python file paths containing spaces."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    spaced = tmp_path / "dir with space" / "my module.py"
    spaced.parent.mkdir(parents=True)
    spaced.write_text('"""Module docstring."""\n', encoding="utf-8")
    subprocess.run(
        ["git", "add", "dir with space/my module.py"], cwd=tmp_path, check=True
    )
    assert _tracked_python_files(tmp_path) == ["dir with space/my module.py"]


def test_no_tracked_python_file_has_a_free_standing_string() -> None:
    """Every tracked Python file follows the rule; any refusal is named path:line."""
    tracked = _tracked_python_files(ROOT)
    assert len(tracked) > 1000
    refused = [
        refusal
        for path in tracked
        for refusal in free_strings((ROOT / path).read_text(encoding="utf-8"), path)
    ]
    assert refused == []
