# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — added review directives

"""Report newly added suppression directives and test bypasses in a Git range."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

from tools.quality_ratchet_baseline import resolve_commit

_ADDED = ">"
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_REVIEW_MARKER = re.compile(
    r"""
    \#\s*(?:
        pragma\s*:
        | (?:(?: ruff | flake8 )\s*:\s*)? noqa\b
        | (?: type\s*:\s*ignore | nosec | pylint\s*:\s*disable
             | fmt\s*:\s*off | pyright\s*:\s*ignore )\b
    )
    | (?: // | /\*+ | ^\s*\* )\s*
        (?: @ts-(?:ignore|expect-error) | eslint-disable | nolint )\b
    | \#\s*!?\[\s*allow\s*\(
    | \bmark\.(?:skipif|skip|xfail)\b
    | \bpytest\.(?:skip|xfail|importorskip)\s*\(
    | \b(?:skipif|xfail|importorskip)\s*\(
    """,
    re.IGNORECASE | re.VERBOSE,
)


def _added_markers(patch: str) -> Iterator[tuple[str, int, str]]:
    """Yield each changed line containing a directive, with its Git location.

    Parameters
    ----------
    patch : str
        Zero-context Git diff whose addition indicator is greater-than.

    Yields
    ------
    tuple[str, int, str]
        Git-rendered path, new source line number, and added source text.
    """
    path = ""
    line_number = 0
    for line in patch.split("\n"):
        if line.startswith("+++ "):
            path = line[4:].removesuffix("\t")
        elif (hunk := _HUNK.match(line)) is not None:
            line_number = int(hunk[1])
        elif line.startswith(_ADDED):
            added = line[1:]
            if _REVIEW_MARKER.search(added):
                yield path, line_number, added
            line_number += 1


def main(argv: list[str] | None = None) -> int:
    """Report proposed directives in the selected pair of committed revisions.

    Parameters
    ----------
    argv : list[str] or None
        Explicit arguments, or process arguments when omitted.

    Returns
    -------
    int
        Zero for a clean range, one for added directives, or two for failure
        to inspect the requested range.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Git commit before the reviewed change")
    parser.add_argument("head", help="Git commit after the reviewed change")
    parser.add_argument("--root", type=Path, default=Path("."), help="Git checkout")
    arguments = parser.parse_args(argv)
    try:
        base = resolve_commit(arguments.root, arguments.base)
        head = resolve_commit(arguments.root, arguments.head)
        diff = subprocess.run(
            [
                "git",
                "--no-replace-objects",
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                "--no-prefix",
                "--no-relative",
                "--submodule=short",
                "--find-renames",
                "--unified=0",
                "--inter-hunk-context=0",
                f"--output-indicator-new={_ADDED}",
                "--output-indicator-old=-",
                "--output-indicator-context= ",
                base,
                head,
                "--",
            ],
            cwd=arguments.root,
            capture_output=True,
            check=True,
            timeout=60,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Could not inspect review range: {error}", file=sys.stderr)
        return 2

    found = False
    for path, line_number, added in _added_markers(
        diff.stdout.decode("utf-8", errors="replace")
    ):
        print(f"{path}:{line_number}: {added}")
        found = True
    return int(found)


if __name__ == "__main__":
    sys.exit(main())
