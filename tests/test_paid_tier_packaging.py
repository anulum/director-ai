# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — paid-tier packaging parity tests
"""Parity tests for the open-core tier split of 2026-07-16.

The free/paid wheel boundary is declared in four places that must agree:
the root ``pyproject.toml`` exclude list (whole paid packages), the pro and
full ``pyproject.toml`` include lists, ``MANIFEST.in`` (sdist), and
``packages/paid_tier_manifest.json`` (paid single modules + labs split,
consumed by the ``setup.py`` build hooks and the wheel check scripts).
These tests pin the parity so the boundary cannot drift silently.
"""

from __future__ import annotations

import importlib.util
import json
import re
import tomllib
from pathlib import Path
from types import ModuleType

import pytest
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
MANIFEST = json.loads(
    (ROOT / "packages" / "paid_tier_manifest.json").read_text(encoding="utf-8")
)


def _find_config(pyproject: Path) -> dict[str, list[str]]:
    """Read the existing setuptools package-discovery table from a project file.

    Parameters
    ----------
    pyproject : Path
        TOML project file for the free, pro or full distribution.

    Returns
    -------
    dict[str, list[str]]
        Existing find table whose include and exclude lists define package scope.
    """
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    config: dict[str, list[str]] = data["tool"]["setuptools"]["packages"]["find"]
    return config


ROOT_EXCLUDE = set(_find_config(ROOT / "pyproject.toml")["exclude"])
PRO_INCLUDE = set(
    _find_config(ROOT / "packages" / "director-ai-pro" / "pyproject.toml")["include"]
)
FULL_INCLUDE = set(
    _find_config(ROOT / "packages" / "director-ai-full" / "pyproject.toml")["include"]
)
LABS = set(MANIFEST["labs_packages"])
PAID_MODULES = list(MANIFEST["paid_modules"])


def test_every_paid_module_exists_in_the_source_tree() -> None:
    """Require every manifest-listed paid module to exist in the source checkout."""
    missing = [m for m in PAID_MODULES if not (SRC / m).is_file()]
    assert not missing, f"manifest lists absent modules: {missing}"


def test_paid_modules_are_not_inside_excluded_packages() -> None:
    """Avoid redundant single-module entries already covered by package exclusions."""
    prefixes = [g.rstrip("*").replace(".", "/") + "/" for g in ROOT_EXCLUDE]
    redundant = [m for m in PAID_MODULES if any(m.startswith(p) for p in prefixes)]
    assert not redundant, f"modules already covered by a package exclude: {redundant}"


def test_paid_modules_never_name_a_parent_init() -> None:
    """Keep package initialisers whole instead of splitting them across tiers."""
    inits = [m for m in PAID_MODULES if m.endswith("__init__.py")]
    assert not inits, f"manifest must not slice package __init__ files: {inits}"


def test_full_wheel_includes_exactly_the_excluded_packages() -> None:
    """Match full-package declarations to all free-package exclusions."""
    assert FULL_INCLUDE == ROOT_EXCLUDE, (
        "full include must mirror the root exclude;"
        f" only-in-full={sorted(FULL_INCLUDE - ROOT_EXCLUDE)}"
        f" only-in-root={sorted(ROOT_EXCLUDE - FULL_INCLUDE)}"
    )


def test_pro_wheel_is_full_minus_labs() -> None:
    """Match the pro include declaration to full packages minus the labs set."""
    assert LABS <= FULL_INCLUDE, sorted(LABS - FULL_INCLUDE)
    assert PRO_INCLUDE == FULL_INCLUDE - LABS, (
        "pro include must be the full include minus the labs set;"
        f" unexpected={sorted(PRO_INCLUDE ^ (FULL_INCLUDE - LABS))}"
    )


def test_every_excluded_package_exists_in_the_source_tree() -> None:
    """Require each excluded package glob to resolve to a real source directory."""
    missing = [
        g for g in ROOT_EXCLUDE if not (SRC / g.rstrip("*").replace(".", "/")).is_dir()
    ]
    assert not missing, f"exclude globs without a source package: {missing}"


def test_sdist_manifest_mirrors_the_wheel_boundary() -> None:
    """Require the paid boundary and repository-only CI exclusions in the sdist."""
    text = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    pruned = set(re.findall(r"^prune (\S+)$", text, re.M))
    expected_prunes = {"src/" + g.rstrip("*").replace(".", "/") for g in ROOT_EXCLUDE}
    assert pruned == expected_prunes, (
        f"missing prunes={sorted(expected_prunes - pruned)}"
        f" stale prunes={sorted(pruned - expected_prunes)}"
    )

    excluded = set(re.findall(r"^exclude (\S+)$", text, re.M))
    repository_only_tests = {"tests/test_npm_audit_gate.py"}
    assert all((ROOT / path).is_file() for path in repository_only_tests)
    expected_excludes = {"src/" + m for m in PAID_MODULES} | repository_only_tests
    assert excluded == expected_excludes, (
        f"missing excludes={sorted(expected_excludes - excluded)}"
        f" stale excludes={sorted(excluded - expected_excludes)}"
    )

    for shim in ("packages/tier_build_hooks.py", "packages/paid_tier_manifest.json"):
        assert f"include {shim}" in text, f"sdist must carry {shim}"


def test_free_package_data_does_not_leak_proto_stubs() -> None:
    """Keep paid protocol and typing-stub patterns out of free package data."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package_data = data["tool"]["setuptools"]["package-data"]["director_ai"]
    leaks = [g for g in package_data if "proto" in g or g.endswith(".pyi")]
    assert not leaks, f"root package-data would leak paid stub files: {leaks}"


def test_no_busl_headered_file_escapes_the_paid_boundary() -> None:
    """Every LicenseRef-BUSL-1.1-ANULUM-TDM file under ``src/`` must be paid-tier only.

    A BUSL-headered module that is neither inside an excluded package nor a
    paid single module would ship in the Apache-2.0 free wheel — the exact
    leak that shipped ``core/scoring/temporal_refresh.py`` in 3.18.0. This
    guard fails the build before such a file can reach the public wheel.
    """
    excluded_pkg_dirs = [
        (SRC / g.rstrip("*").replace(".", "/")).resolve() for g in ROOT_EXCLUDE
    ]
    paid_module_files = {(SRC / m).resolve() for m in PAID_MODULES}

    leaks: list[str] = []
    for py in (SRC / "director_ai").rglob("*.py"):
        if "__pycache__" in py.parts:
            continue
        first_line = py.read_text(encoding="utf-8", errors="replace").partition("\n")[0]
        if first_line.endswith("LicenseRef-BUSL-1.1-ANULUM-TDM"):
            resolved = py.resolve()
            in_pkg = any(d in resolved.parents for d in excluded_pkg_dirs)
            if not in_pkg and resolved not in paid_module_files:
                leaks.append(str(py.relative_to(SRC)))
    assert not leaks, f"BUSL files outside the paid boundary (would ship free): {leaks}"


def test_paid_single_modules_are_filtered_from_the_free_wheel_by_exact_path() -> None:
    """Every paid single module is dropped from the free wheel by exact path.

    The BUSL-header guard cannot catch an **Apache-2.0-headed** paid module
    that the manifest forgets — e.g. ``core/verified_scorer.py`` (paid) has
    an Apache header, so only its manifest membership keeps it out of the
    free wheel. This asserts the free build hook filters each manifest path
    by its exact dotted name, and pins the two same-basename modules whose
    tiers differ so a directory-level exclusion can never sweep the wrong
    one:

    * ``director_ai/core/verified_scorer.py`` — PAID (filtered from free)
    * ``director_ai/core/scoring/verified_scorer.py`` — FREE (ships)
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "tier_build_hooks", ROOT / "packages" / "tier_build_hooks.py"
    )
    assert spec is not None and spec.loader is not None
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    filtered = hooks.FreeTierBuildPy._paid_names

    paid_verified = "director_ai/core/verified_scorer.py"
    free_verified = "director_ai/core/scoring/verified_scorer.py"
    assert paid_verified in PAID_MODULES, "paid verified_scorer must be filtered"
    assert free_verified not in PAID_MODULES, "free scoring verified_scorer must ship"
    assert (SRC / paid_verified).is_file() and (SRC / free_verified).is_file()
    assert "director_ai.core.verified_scorer" in filtered
    assert "director_ai.core.scoring.verified_scorer" not in filtered

    for mod in PAID_MODULES:
        dotted = mod[: -len(".py")].replace("/", ".")
        assert dotted in filtered, f"paid module not filtered from free wheel: {mod}"


def test_build_hooks_agree_with_the_manifest() -> None:
    """Compare the loaded native build hooks with the exact paid-module manifest."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "tier_build_hooks", ROOT / "packages" / "tier_build_hooks.py"
    )
    assert spec is not None and spec.loader is not None
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)

    assert hooks.paid_module_paths() == frozenset(PAID_MODULES)
    assert "director_ai.server" in hooks.paid_module_names()
    assert hooks.FreeTierBuildPy._paid_names == hooks.paid_module_names()


def _load_hooks() -> ModuleType:
    """Load ``packages/tier_build_hooks.py`` as the three ``setup.py`` files do."""
    spec = importlib.util.spec_from_file_location(
        "tier_build_hooks", ROOT / "packages" / "tier_build_hooks.py"
    )
    assert spec is not None and spec.loader is not None
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    return hooks


def test_the_free_build_filters_paid_modules_from_real_setuptools_output(
    tmp_path: Path,
) -> None:
    """The free hook reads setuptools' real module listing and drops paid modules."""
    hooks = _load_hooks()
    package_dir = tmp_path / "director_ai"
    package_dir.mkdir()
    for name in ("__init__.py", "server.py", "free_module.py"):
        (package_dir / name).write_text("", encoding="utf-8")
    distribution = Distribution()
    distribution.script_name = str(tmp_path / "setup.py")
    command = hooks.FreeTierBuildPy(distribution)

    found = command.find_package_modules("director_ai", str(package_dir))

    names = {(package, module) for package, module, _path in found}
    assert names == {("director_ai", "__init__"), ("director_ai", "free_module")}
    assert all(isinstance(path, str) for _package, _module, path in found)


@pytest.mark.parametrize(
    ("listing", "message"),
    [
        (("director_ai", "module", "file.py"), "must return a list"),
        ([("director_ai", "module")], "item 0 must be a"),
        ([("director_ai", "a", "a.py"), "b.py"], "item 1 must be a"),
        ([("director_ai", 7, "file.py")], "item 0 must hold three str"),
    ],
    ids=["not-a-list", "pair", "not-a-tuple", "not-str"],
)
def test_a_setuptools_listing_of_another_shape_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, listing: object, message: str
) -> None:
    """The untyped setuptools result is checked item by item, not trusted."""
    hooks = _load_hooks()

    def find_package_modules(self: build_py, package: str, package_dir: str) -> object:
        """Return the listing under test instead of globbing the package."""
        return listing

    monkeypatch.setattr(build_py, "find_package_modules", find_package_modules)
    distribution = Distribution()
    distribution.script_name = str(tmp_path / "setup.py")
    command = hooks.FreeTierBuildPy(distribution)

    with pytest.raises(TypeError, match=message):
        command.find_package_modules("director_ai", str(tmp_path))
