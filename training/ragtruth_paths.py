# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — where the RAGTruth diagnostic scripts find a run's files
"""Resolve the RAGTruth diagnostic scripts' default paths from one run directory.

The scripts read and write files of one RAGTruth run (its probability caches,
evaluation results and review packets). They used to default to one
workstation's absolute paths. Now each default lies under the directory named by
:data:`RUN_DIR_ENV`; with that unset, a path the caller does not pass is
refused with a message that names both ways to supply it.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

RUN_DIR_ENV = "DIRECTOR_RAGTRUTH_RUN_DIR"
"""Environment variable naming the RAGTruth run directory the defaults lie under."""


def run_path(relative: str) -> Path | None:
    """Return ``relative`` under the run directory, or ``None`` when it is unset."""
    root = os.environ.get(RUN_DIR_ENV, "").strip()
    return Path(root) / relative if root else None


def require_paths(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *names: str
) -> None:
    """Refuse the run when any path argument in ``names`` is still unset.

    Each name is an ``argparse`` destination. An unset one was neither passed
    nor derivable from :data:`RUN_DIR_ENV`; ``parser.error`` then exits with
    status 2 and says how to supply it.
    """
    missing = [
        "--" + name.replace("_", "-") for name in names if getattr(args, name) is None
    ]
    if missing:
        parser.error(
            f"{', '.join(missing)} required: pass them, or set {RUN_DIR_ENV} "
            "to the RAGTruth run directory"
        )
