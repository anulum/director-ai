# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — compatibility import path tests
"""The compatibility import paths resolve to the canonical modules.

Twenty-eight modules under ``director_ai.core`` keep an older import path
working: each replaces itself in ``sys.modules`` with the canonical module.
Type checkers cannot see through that, so tests import the canonical paths.
These tests keep the old paths honest:

- each old path is the same module object as its canonical one;
- every name the canonical module exports is reachable through the old path;
- the table below is the whole set, so a new or removed compatibility module
  cannot go unnoticed.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

import director_ai

COMPAT_PATHS: dict[str, str] = {
    "director_ai.core._heuristics": "director_ai.core.scoring._heuristics",
    "director_ai.core.async_streaming": "director_ai.core.runtime.async_streaming",
    "director_ai.core.audit": "director_ai.core.safety.audit",
    "director_ai.core.backends": "director_ai.core.scoring.backends",
    "director_ai.core.batch": "director_ai.core.runtime.batch",
    "director_ai.core.doc_chunker": "director_ai.core.retrieval.doc_chunker",
    "director_ai.core.doc_parser": "director_ai.core.retrieval.doc_parser",
    "director_ai.core.doc_registry": "director_ai.core.retrieval.doc_registry",
    "director_ai.core.embedding_tuner": "director_ai.core.retrieval.embedding_tuner",
    "director_ai.core.finetune": "director_ai.core.training.finetune",
    "director_ai.core.finetune_benchmark": "director_ai.core.training.finetune_benchmark",
    "director_ai.core.finetune_validator": "director_ai.core.training.finetune_validator",
    "director_ai.core.kernel": "director_ai.core.runtime.kernel",
    "director_ai.core.knowledge": "director_ai.core.retrieval.knowledge",
    "director_ai.core.lite_scorer": "director_ai.core.scoring.lite_scorer",
    "director_ai.core.meta_classifier": "director_ai.core.scoring.meta_classifier",
    "director_ai.core.nli": "director_ai.core.scoring.nli",
    "director_ai.core.policy": "director_ai.core.safety.policy",
    "director_ai.core.review_queue": "director_ai.core.runtime.review_queue",
    "director_ai.core.sanitizer": "director_ai.core.safety.sanitizer",
    "director_ai.core.scorer": "director_ai.core.scoring.scorer",
    "director_ai.core.session": "director_ai.core.runtime.session",
    "director_ai.core.sharded_nli": "director_ai.core.scoring.sharded_nli",
    "director_ai.core.streaming": "director_ai.core.runtime.streaming",
    "director_ai.core.training.tuner": "director_ai.core.calibration.tuner",
    "director_ai.core.tuner": "director_ai.core.calibration.tuner",
    "director_ai.core.vector_store": "director_ai.core.retrieval.vector_store",
    "director_ai.core.verified_scorer": "director_ai.core.scoring.verified_scorer",
}
"""Each compatibility path and the canonical module it resolves to."""

_PAIRS = sorted(COMPAT_PATHS.items())
_SRC = Path(director_ai.__file__).resolve().parent


def _aliased_target(path: Path) -> str | None:
    """Return the module a compatibility file resolves to, or ``None``.

    A compatibility file assigns ``_real = <importlib>.import_module("...")``
    and then ``_sys.modules[__name__] = _real``. Any other file is ``None``.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    target: str | None = None
    replaces_itself = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "import_module"
            and value.args
            and isinstance(value.args[0], ast.Constant)
            and isinstance(value.args[0].value, str)
        ):
            target = value.args[0].value
        if ast.unparse(node.targets[0]) == "_sys.modules[__name__]":
            replaces_itself = True
    return target if replaces_itself else None


def test_the_table_lists_every_compatibility_module() -> None:
    """The table equals the compatibility modules found in the package."""
    found: dict[str, str] = {}
    for path in sorted(_SRC.rglob("*.py")):
        target = _aliased_target(path)
        if target is not None:
            dotted = ".".join(path.relative_to(_SRC.parent).with_suffix("").parts)
            found[dotted] = target

    assert found == COMPAT_PATHS


@pytest.mark.parametrize(("old", "new"), _PAIRS, ids=[old for old, _ in _PAIRS])
def test_the_old_path_is_the_canonical_module(old: str, new: str) -> None:
    """Importing the old path gives the canonical module object itself."""
    assert importlib.import_module(old) is importlib.import_module(new)


@pytest.mark.parametrize(("old", "new"), _PAIRS, ids=[old for old, _ in _PAIRS])
def test_every_exported_name_is_reachable_through_the_old_path(
    old: str, new: str
) -> None:
    """Each name the canonical module exports is the same object via the old path."""
    canonical = importlib.import_module(new)
    exported = getattr(canonical, "__all__", None)
    names = (
        list(exported)
        if exported is not None
        else [name for name in vars(canonical) if not name.startswith("_")]
    )
    old_module = importlib.import_module(old)

    assert names, f"{new} exports nothing to check"
    for name in names:
        assert getattr(old_module, name) is getattr(canonical, name), name
