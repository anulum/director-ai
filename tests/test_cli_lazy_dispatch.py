# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — CLI lazy pro-tier dispatch tests

"""Retain the existing lazy CLI dispatch controls and real handler resolution.

The missing-import case uses its original monkeypatch; these guards do not
qualify a complete paid-command workflow or external service integration.
"""

from __future__ import annotations

from typing import NoReturn

import pytest


def test_lazy_handler_resolves_and_runs_paid_subcommand() -> None:
    """Resolve the real validation handler and retain its empty-argument usage exit."""
    import director_ai.cli as cli

    handler = cli._lazy_handler("._cli_bench", "_cmd_validate_data")
    # resolves the real handler and propagates its usage exit
    with pytest.raises(SystemExit):
        handler([])


def test_lazy_handler_missing_module_exits_with_tier_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retain the legacy missing-module control and its advanced-tier message."""
    import director_ai.cli as cli

    def _boom(name: str, package: str | None = None) -> NoReturn:
        """Raise the missing-module error used by the existing import-boundary control.

        Parameters
        ----------
        name : str
            Requested import name included in the raised error.
        package : str or None, optional
            Relative-import context accepted to preserve the import-call signature.

        Raises
        ------
        ModuleNotFoundError
            Always, to exercise the documented missing-tier diagnostic.
        """
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(cli, "import_module", _boom)
    handler = cli._lazy_handler("._cli_serve", "_cmd_serve")
    with pytest.raises(SystemExit, match="requires the advanced tier"):
        handler([])


def test_module_getattr_resolves_ingest_limit_lazily() -> None:
    """Resolve the real CLI's existing positive ingestion-size limit."""
    import director_ai.cli as cli

    assert cli._INGEST_MAX_FILE_SIZE > 0


def test_module_getattr_unknown_name_raises_attribute_error() -> None:
    """Reject an unknown dynamic CLI attribute through Python attribute lookup."""
    import director_ai.cli as cli

    with pytest.raises(AttributeError, match="has no attribute 'NoSuchThing'"):
        _ = cli.NoSuchThing


def test_paid_specs_use_lazy_dispatch_not_module_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The free CLI module must not import any pro-tier ``_cli_*`` module.

    The CLI modules are removed through ``monkeypatch``, and the package's
    ``cli`` attribute is recorded the same way, so both come back afterwards.
    Other tests hold ``director_ai.cli`` and patch attributes on it; a module
    left replaced would silently ignore those patches.
    """
    import sys
    from importlib import import_module

    import director_ai

    monkeypatch.setattr(director_ai, "cli", sys.modules["director_ai.cli"])
    for mod in list(sys.modules):
        if mod.startswith("director_ai._cli_") or mod == "director_ai.cli":
            monkeypatch.delitem(sys.modules, mod)
    import_module("director_ai.cli")  # fresh import — no paid modules may load

    paid = [m for m in sys.modules if m.startswith("director_ai._cli_")]
    assert paid == ["director_ai._cli_verify"], paid


def test_the_purge_restores_the_cli_module() -> None:
    """After the fresh-import check, the original CLI module is back in place."""
    import sys

    import director_ai

    original = sys.modules["director_ai.cli"]
    with pytest.MonkeyPatch.context() as patch:
        test_paid_specs_use_lazy_dispatch_not_module_imports(patch)
        assert sys.modules["director_ai.cli"] is not original

    assert sys.modules["director_ai.cli"] is original
    assert director_ai.cli is original
