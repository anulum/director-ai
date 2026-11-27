# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — coverage for real serve subprocesses
"""Merge coverage from serve and its real workers into the active test partition."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from coverage import Coverage, CoverageData


def _child_configuration(parent: Coverage, root: Path) -> str:
    """Carry the active measurement scope across the change of working directory."""
    settings = [
        "[tool.coverage.run]",
        f"branch = {json.dumps(parent.get_option('run:branch'))}",
        "parallel = true",
        "sigterm = true",
    ]
    for option in ("source", "source_dirs", "source_pkgs", "include", "omit"):
        values = parent.get_option(f"run:{option}")
        if not isinstance(values, list):
            continue
        if option == "source":
            values = [
                str(root / value) if (root / value).is_dir() else value
                for value in values
            ]
        elif option == "source_dirs":
            values = [str(root / value) for value in values]
        elif option in ("include", "omit"):
            values = [
                value if value.startswith(("*", "?")) else str(root / value)
                for value in values
            ]
        settings.append(f"{option} = {json.dumps(values).replace('$', '$$')}")
    context = parent.get_option("run:context")
    if isinstance(context, str):
        settings.append(f"context = {json.dumps(context).replace('$', '$$')}")
    return "\n".join(settings) + "\n"


@contextmanager
def covered_serve_environment(
    tmp_path: Path, environment: dict[str, str]
) -> Iterator[dict[str, str]]:
    """Trace workers spawned by a serve witness inside an active parallel run.

    Parameters
    ----------
    tmp_path : Path
        The witness's private test directory.
    environment : dict[str, str]
        The prepared child environment.

    Yields
    ------
    dict[str, str]
        Environment for the actual serve command. On exit the child databases
        are merged into the parent after the caller stops the process group.
    """
    parent = Coverage.current()
    if (
        parent is None
        or not parent.get_option("run:parallel")
        or "COVERAGE_PROCESS_CONFIG" in environment
        or "COVERAGE_PROCESS_START" in environment
    ):
        yield environment
        return

    root = Path.cwd()
    with TemporaryDirectory(prefix="serve-coverage-", dir=tmp_path) as directory:
        work = Path(directory)
        config = work / "coverage.toml"
        config.write_text(_child_configuration(parent, root), encoding="utf-8")
        (work / "sitecustomize.py").write_text(
            "from coverage import process_startup\nprocess_startup()\n",
            encoding="utf-8",
        )
        python_path = [directory]
        if existing_path := environment.get("PYTHONPATH"):
            python_path.append(existing_path)
        yield {
            **environment,
            "COVERAGE_FILE": str(work / ".coverage"),
            "COVERAGE_PROCESS_START": str(config),
            "PYTHONPATH": os.pathsep.join(python_path),
        }
        relative_files = parent.get_option("run:relative_files")

        def parent_filename(filename: str) -> str:
            """Use the same file keys as the parent coverage database."""
            path = Path(filename)
            if relative_files and path.is_relative_to(root):
                return str(path.relative_to(root))
            return filename

        combined = parent.get_data()
        for fragment in sorted(work.glob(".coverage.*")):
            child = CoverageData(basename=str(fragment))
            child.read()
            combined.update(child, map_path=parent_filename)
