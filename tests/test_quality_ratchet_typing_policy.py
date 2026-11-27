# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the closed rules of a typing-policy transition
"""A ``typing_policy`` transition admits one edit and refuses every other.

The edit adds exact package patterns, for optional extras, to an existing
``ignore_missing_imports`` override. Each test breaks one rule: another
configuration path or override key, a new or a non-ignoring override, a pattern
wider than one package, a core or unprovided distribution, a drop of another
code or of another package, an undeclared drop hidden by ``Any``, a rising
marker count, and the entry's own members and approvals. The typing profiles'
identities also hold the MyPy settings their adapter renders from the file;
those tests render them with the adapter itself, so the records are the ones a
real edit produces.
"""

from __future__ import annotations

import os
import subprocess
import tomllib
from pathlib import Path

import pytest

from tests.quality_ratchet_configuration_support import configuration_entry, sha
from tools.quality_ratchet_contracts import Finding, Snapshot
from tools.quality_ratchet_succession import (
    ABSENT,
    TYPING_POLICY_REASON,
    preimage_changes,
    preimage_identity,
)
from tools.quality_ratchet_succession_check import compare_transition
from tools.quality_ratchet_succession_parse import parse_transition
from tools.quality_ratchet_typing import _configuration
from tools.quality_ratchet_typing_policy import (
    added_packages,
    drop_refusals,
    marker_count,
    optional_refusals,
    rendered_refusals,
    typing_refusals,
)

BASE_TOML = """
[project]
name = "director-ai"
dependencies = ["numpy>=1.24"]

[project.optional-dependencies]
finetune = ["torch>=2.8", "scikit-learn>=1.3"]

[tool.mypy]
strict = true

[[tool.mypy.overrides]]
module = "benchmarks.wasm_overhead_bench"
ignore_errors = false

[[tool.mypy.overrides]]
module = ["anthropic", "torch", "torch.*"]
ignore_missing_imports = true
"""
ADDED_TOML = BASE_TOML.replace(
    '["anthropic", "torch", "torch.*"]',
    '["anthropic", "sklearn", "sklearn.*", "torch", "torch.*"]',
)
MISSING = 'Cannot find implementation or library stub for module named "{}"'
PACKAGES = {"sklearn": "scikit-learn"}


def _toml(text: str) -> dict[str, object]:
    """Parse TOML text."""
    return tomllib.loads(text)


def _typing_entry(drops: list[dict[str, object]] | None = None) -> dict[str, object]:
    """Return a valid typing-policy entry over the two pyproject versions."""
    entry = configuration_entry(
        "python-types", before=BASE_TOML.encode(), after=ADDED_TOML.encode()
    )
    entry["reason"] = TYPING_POLICY_REASON
    entry["configuration_paths"] = {"pyproject.toml": ["/tool/mypy/overrides"]}
    entry["typing_packages"] = dict(PACKAGES)
    entry["drops"] = drops or []
    return entry


def _drop(
    path: str, rule: str = "import-not-found", line: int = 3
) -> dict[str, object]:
    """Return a declared drop of one finding key."""
    return {
        "path": path,
        "rule": rule,
        "line": line,
        "column": 5,
        "cell": None,
        "changelog_digest": sha(b"scikit-learn 1.9.1 wheel file list"),
    }


def _snapshot(
    identity: str, findings: tuple[Finding, ...], sources: dict[str, str]
) -> Snapshot:
    """Return a python-types snapshot."""
    return Snapshot("python-types", identity, sources, findings, True)


# ── the configuration diff ───────────────────────────────────────────────


def test_adding_an_optional_package_passes() -> None:
    """``sklearn`` and ``sklearn.*`` added to the ignoring override qualify."""
    packages, refusals = added_packages(_toml(BASE_TOML), _toml(ADDED_TOML))
    assert (packages, refusals) == (("sklearn",), ())
    assert optional_refusals(_toml(ADDED_TOML), packages, PACKAGES) == ()


def test_another_mypy_key_is_refused() -> None:
    """A changed global mypy key is another configuration path."""
    candidate = ADDED_TOML.replace("strict = true", "strict = false")
    _, refusals = added_packages(_toml(BASE_TOML), _toml(candidate))
    assert (
        "Typing policy changed another configuration path: pyproject.toml /tool/mypy/strict"
        in refusals
    )


def test_another_key_of_the_override_is_refused() -> None:
    """``follow_imports`` beside the added patterns is refused."""
    candidate = ADDED_TOML.replace(
        "ignore_missing_imports = true",
        'ignore_missing_imports = true\nfollow_imports = "skip"',
    )
    _, refusals = added_packages(_toml(BASE_TOML), _toml(candidate))
    assert "Typing policy changed another key of override 1: follow_imports" in refusals


def test_a_new_override_list_is_refused() -> None:
    """Adding a new override list, even an ignoring one, is refused."""
    candidate = (
        BASE_TOML
        + '\n[[tool.mypy.overrides]]\nmodule = ["sklearn"]\nignore_missing_imports = true\n'
    )
    _, refusals = added_packages(_toml(BASE_TOML), _toml(candidate))
    assert "Typing policy added or removed an override list" in refusals


def test_an_override_that_does_not_ignore_missing_imports_is_refused() -> None:
    """Patterns may only be added to an ``ignore_missing_imports = true`` override."""
    candidate = BASE_TOML.replace(
        'module = "benchmarks.wasm_overhead_bench"',
        'module = ["benchmarks.wasm_overhead_bench", "sklearn"]',
    )
    _, refusals = added_packages(_toml(BASE_TOML), _toml(candidate))
    assert (
        "Typing policy changed an override without ignore_missing_imports: 0"
        in refusals
    )


@pytest.mark.parametrize(
    "pattern", ["*", "sklearn.linear_model", "sklearn.*.svm", "sk*"]
)
def test_a_pattern_wider_than_one_package_is_refused(pattern: str) -> None:
    """Only ``pkg`` or ``pkg.*`` may be added."""
    candidate = BASE_TOML.replace('["anthropic",', f'["anthropic", "{pattern}",')
    _, refusals = added_packages(_toml(BASE_TOML), _toml(candidate))
    assert f"Typing policy pattern is wider than one package: {pattern}" in refusals


def test_a_removed_pattern_is_refused() -> None:
    """The existing patterns stay, in order."""
    candidate = BASE_TOML.replace(
        '["anthropic", "torch", "torch.*"]', '["sklearn", "torch", "torch.*"]'
    )
    _, refusals = added_packages(_toml(BASE_TOML), _toml(candidate))
    assert "Typing policy removed or reordered a pattern: override 1" in refusals


def test_an_edit_that_adds_nothing_is_refused() -> None:
    """Without an added pattern there is no typing-policy edit."""
    _, refusals = added_packages(_toml(BASE_TOML), _toml(BASE_TOML))
    assert "Typing policy changes no override list" in refusals


def test_a_reshaped_module_list_adds_nothing() -> None:
    """Rewriting a module string as a one-item list adds no package."""
    base = BASE_TOML.replace(
        'module = ["anthropic", "torch", "torch.*"]', 'module = "anthropic"'
    )
    reshaped = BASE_TOML.replace(
        'module = ["anthropic", "torch", "torch.*"]', 'module = ["anthropic"]'
    )
    packages, refusals = added_packages(_toml(base), _toml(reshaped))
    assert (packages, refusals) == ((), ("Typing policy adds no package",))


def test_a_core_dependency_is_refused() -> None:
    """A package of a core dependency is not optional."""
    candidate = BASE_TOML.replace('["anthropic",', '["anthropic", "numpy",')
    packages, _ = added_packages(_toml(BASE_TOML), _toml(candidate))
    refusals = optional_refusals(_toml(candidate), packages, {"numpy": "numpy"})
    assert refusals == ("Typing policy package is a core dependency: numpy",)


def test_a_package_that_no_extra_provides_is_refused() -> None:
    """A package must come from a distribution that an optional extra names."""
    candidate = BASE_TOML.replace('["anthropic",', '["anthropic", "pandas",')
    packages, _ = added_packages(_toml(BASE_TOML), _toml(candidate))
    refusals = optional_refusals(_toml(candidate), packages, {"pandas": "pandas"})
    assert refusals == ("Typing policy package is no optional extra: pandas",)


def test_recorded_distributions_must_match_the_added_packages() -> None:
    """The record maps exactly the added packages."""
    refusals = optional_refusals(_toml(ADDED_TOML), ("sklearn",), {})
    assert "Typing policy packages differ from the recorded distributions" in refusals


# ── the entry and its drops ──────────────────────────────────────────────


def test_a_valid_entry_parses() -> None:
    """The typing entry keeps its paths, packages and both approvals."""
    transition = parse_transition(_typing_entry([_drop("benchmarks/a.py")]))
    assert transition.reason == TYPING_POLICY_REASON
    assert transition.configuration_paths == {
        "pyproject.toml": ("/tool/mypy/overrides",)
    }
    assert transition.typing_packages == PACKAGES
    assert transition.rigor_approval_digest is not None
    assert [drop.key.rule for drop in transition.drops] == ["import-not-found"]


def test_a_drop_of_another_code_cannot_be_declared() -> None:
    """The ``Any`` shadow: an attr-defined finding may not be declared dropped."""
    with pytest.raises(ValueError, match="another code than a missing stub"):
        parse_transition(_typing_entry([_drop("benchmarks/a.py", rule="attr-defined")]))


def test_the_statistics_approval_is_required() -> None:
    """There is no single-approval path for a typing-policy entry."""
    entry = _typing_entry()
    entry["rigor_approval_digest"] = None
    with pytest.raises(ValueError):
        parse_transition(entry)


@pytest.mark.parametrize(
    ("member", "value", "message"),
    [
        (
            "configuration_paths",
            {"pyproject.toml": ["/tool/mypy"]},
            "records only the override list",
        ),
        ("canary", {}, "has no canary"),
        ("typing_packages", {}, "Invalid typing-policy packages"),
    ],
    ids=["paths", "canary", "packages"],
)
def test_an_entry_with_other_members_is_refused(
    member: str, value: object, message: str
) -> None:
    """Paths other than the override list, a canary, or no packages are refused."""
    entry = _typing_entry()
    entry[member] = value
    with pytest.raises(ValueError, match=message):
        parse_transition(entry)


def test_a_drop_of_another_package_is_refused() -> None:
    """A declared drop must name an import of an added package."""
    transition = parse_transition(_typing_entry([_drop("benchmarks/a.py")]))
    original = _snapshot(
        transition.old_identity,
        (
            Finding(
                "benchmarks/a.py", "import-not-found", 3, 5, MISSING.format("pandas")
            ),
        ),
        {"benchmarks/a.py": "a" * 64},
    )
    assert drop_refusals(transition, original, ("sklearn",)) == (
        "Typing policy drop is not an import of an added package: benchmarks/a.py:3",
    )
    named = _snapshot(
        transition.old_identity,
        (
            Finding(
                "benchmarks/a.py",
                "import-not-found",
                3,
                5,
                MISSING.format("sklearn.svm"),
            ),
        ),
        {"benchmarks/a.py": "a" * 64},
    )
    assert drop_refusals(transition, named, ("sklearn",)) == ()


def test_an_undeclared_finding_hidden_by_any_is_refused() -> None:
    """When an attr-defined finding vanishes with the override, the comparison refuses it."""
    transition = parse_transition(_typing_entry([_drop("benchmarks/a.py")]))
    sources = {"benchmarks/a.py": "a" * 64}
    original = _snapshot(
        transition.old_identity,
        (
            Finding(
                "benchmarks/a.py", "import-not-found", 3, 5, MISSING.format("sklearn")
            ),
            Finding(
                "benchmarks/a.py", "attr-defined", 9, 1, 'Module has no attribute "fit"'
            ),
        ),
        sources,
    )
    current = _snapshot(transition.new_identity, (), sources)
    assert "Unchanged source lost an undeclared native finding: benchmarks/a.py" in (
        compare_transition(original, current, transition)
    )


# ── the markers and the whole check ──────────────────────────────────────


def _git(root: Path, *args: str) -> str:
    """Run git in ``root`` with a fixed identity; return its output."""
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    done = subprocess.run(
        ["git", *args], cwd=root, env=env, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def test_markers_are_counted_per_line_in_tracked_python(tmp_path: Path) -> None:
    """Comment markers and no_type_check decorators count; other text does not."""
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.py").write_text(
        "import x  # type: ignore[import-untyped]\n"
        "y = 1  # noqa: F401\n"
        "@no_type_check\n"
        "def f(): ...\n"
        "@typing.no_type_check\n"
        "def g(): ...\n"
        'text = "no coverage here"\n',
        encoding="utf-8",
    )
    (tmp_path / "notes.md").write_text("# type: ignore\n", encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "c")
    head = _git(tmp_path, "rev-parse", "HEAD")
    assert marker_count(tmp_path, head) == 4
    assert marker_count(tmp_path, None) == 4


def test_a_rising_marker_count_is_refused() -> None:
    """More markers after the edit than before is refused for every entry."""
    transition = parse_transition(_typing_entry())
    snapshot = _snapshot(transition.old_identity, (), {})
    refusals = typing_refusals(
        [transition],
        (BASE_TOML.encode(), ADDED_TOML.encode()),
        (5, 6),
        {"python-types": snapshot},
    )
    assert refusals == (
        "python-types: Typing policy raised the suppression markers: 5 -> 6",
    )


def test_the_whole_check_passes_for_the_sklearn_edit() -> None:
    """The reviewed edit, its drop and fewer markers give no refusal."""
    transition = parse_transition(_typing_entry([_drop("benchmarks/a.py")]))
    original = _snapshot(
        transition.old_identity,
        (
            Finding(
                "benchmarks/a.py",
                "import-not-found",
                3,
                5,
                MISSING.format("sklearn.linear_model"),
            ),
        ),
        {"benchmarks/a.py": "a" * 64},
    )
    refusals = typing_refusals(
        [transition],
        (BASE_TOML.encode(), ADDED_TOML.encode()),
        (8, 6),
        {"python-types": original},
    )
    assert refusals == ()


# ── the rendered settings of the typing profiles ─────────────────────────


def _preimage(entry: dict[str, object], member: str) -> dict[str, object]:
    """Return one of an entry's preimages."""
    value = entry[member]
    assert isinstance(value, dict)
    return value


def _rendered(tmp_path: Path, text: str) -> str:
    """Return the MyPy settings the typing adapters render for ``text``."""
    root = (tmp_path / sha(text.encode())[:16]).resolve()
    root.mkdir(exist_ok=True)
    (root / "pyproject.toml").write_text(text, encoding="utf-8")
    return _configuration(root)


def _rendered_entry(
    tmp_path: Path,
    profile: str,
    after: str = ADDED_TOML,
    packages: dict[str, str] | None = None,
) -> dict[str, object]:
    """Return a typing entry whose preimages hold the really rendered settings."""
    entry = configuration_entry(
        profile, before=BASE_TOML.encode(), after=after.encode()
    )
    old = _preimage(entry, "old_preimage")
    new = _preimage(entry, "new_preimage")
    old["configuration"] = _rendered(tmp_path, BASE_TOML)
    new["configuration"] = _rendered(tmp_path, after)
    changed = []
    for change in preimage_changes(old, new):
        item: dict[str, object] = {"path": change.path}
        if change.old is not ABSENT:
            item["old"] = change.old
        if change.new is not ABSENT:
            item["new"] = change.new
        changed.append(item)
    entry.update(
        {
            "reason": TYPING_POLICY_REASON,
            "old_identity": preimage_identity(old),
            "new_identity": preimage_identity(new),
            "changed_fields": changed,
            "configuration_paths": {"pyproject.toml": ["/tool/mypy/overrides"]},
            "typing_packages": dict(packages or PACKAGES),
            "drops": [],
        }
    )
    return entry


@pytest.mark.parametrize("profile", ["python-types", "notebook-types"])
def test_the_rendered_settings_of_the_sklearn_edit_parse(
    tmp_path: Path, profile: str
) -> None:
    """A real edit changes the rendered settings too, and the record parses."""
    transition = parse_transition(_rendered_entry(tmp_path, profile))
    assert {change.path for change in transition.changed_fields} == {
        "/configuration",
        "/configuration_hashes/pyproject.toml",
    }


def test_rendered_patterns_of_an_undeclared_package_are_refused(
    tmp_path: Path,
) -> None:
    """The rendered header may gain only the declared packages' patterns."""
    after = BASE_TOML.replace('"anthropic",', '"anthropic", "requests",')
    with pytest.raises(ValueError, match="rendered other module patterns: requests"):
        parse_transition(_rendered_entry(tmp_path, "python-types", after))


def test_a_typing_entry_must_change_pyproject(tmp_path: Path) -> None:
    """Rendered settings that change without the file's digest are refused."""
    entry = _rendered_entry(tmp_path, "python-types")
    new = _preimage(entry, "new_preimage")
    old = _preimage(entry, "old_preimage")
    new["configuration_hashes"] = old["configuration_hashes"]
    entry["new_identity"] = preimage_identity(new)
    fields = entry["changed_fields"]
    assert isinstance(fields, list)
    entry["changed_fields"] = [
        item for item in fields if item["path"] == "/configuration"
    ]
    with pytest.raises(ValueError, match="must change pyproject.toml"):
        parse_transition(entry)


HEADER = "[mypy-anthropic,torch,torch.*]"
SETTINGS = f"[mypy]\nstrict = True\n\n{HEADER}\nignore_missing_imports = true\n"


def test_adding_the_declared_patterns_to_the_header_passes() -> None:
    """Both patterns of the package, inserted in order, give no refusal."""
    after = SETTINGS.replace(HEADER, "[mypy-anthropic,sklearn,sklearn.*,torch,torch.*]")
    assert rendered_refusals(SETTINGS, after, ["sklearn"]) == ()


@pytest.mark.parametrize(
    ("after", "refusal"),
    [
        (
            SETTINGS.replace("strict = True", "strict = False"),
            "changed a rendered setting, not a header",
        ),
        (
            SETTINGS + "\nwarn_unreachable = True",
            "changed the rendered settings' lines",
        ),
        (
            SETTINGS.replace(HEADER, "[mypy-sklearn,torch,torch.*,anthropic]"),
            "rendered other module patterns",
        ),
        (
            SETTINGS.replace(
                HEADER, "[mypy-anthropic,sklearn.linear_model,torch,torch.*]"
            ),
            "rendered other module patterns: sklearn.linear_model",
        ),
        (
            SETTINGS.replace(
                "ignore_missing_imports = true", "ignore_errors = true"
            ).replace(HEADER, "[mypy-anthropic,sklearn,torch,torch.*]"),
            "a section that does not ignore missing imports",
        ),
    ],
)
def test_other_rendered_changes_are_refused(after: str, refusal: str) -> None:
    """Another setting, another shape, order or pattern, or section is refused."""
    assert any(
        refusal in item for item in rendered_refusals(SETTINGS, after, ["sklearn"])
    )


def test_rendered_settings_that_are_not_text_are_refused() -> None:
    """A missing or non-text leaf is refused."""
    assert rendered_refusals(None, SETTINGS, ["sklearn"]) == (
        "Typing policy rendered settings are not text",
    )
