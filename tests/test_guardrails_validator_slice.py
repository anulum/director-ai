# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the Guardrails AI adapter's declared validator slice
"""Keep the adapter's declared Guardrails AI slice equal to the stated table.

The contract lane checks the table against the installed package. This main
lane checks the adapter's ``TYPE_CHECKING`` declaration against the same table,
the comparison itself, and the registered class's base order.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

import pytest

from director_ai.integrations.guardrails_ai import (
    _checked_validator_class,
    _DirectorAICoherence,
    build_guardrails_validator_class,
)
from tests.test_guardrails_ai_integration import _install_fake_guardrails
from tools.guardrails_contract_tests.validator_slice import (
    ADAPTER,
    DECLARED_MEMBERS,
    VALIDATOR_SLICE,
    declared_parameters,
    declared_slice,
    mismatches,
    signature_parameters,
)

ROOT = Path(__file__).resolve().parents[1]


def test_the_adapter_declares_exactly_the_stated_validator_slice() -> None:
    """The ``TYPE_CHECKING`` ``_ValidatorBase`` states the table's kinds and defaults."""
    declared = declared_slice((ROOT / ADAPTER).read_text(encoding="utf-8"))
    stated = {member: VALIDATOR_SLICE[member] for member in DECLARED_MEMBERS.values()}

    assert mismatches(stated, declared) == []


class _StatedBase:
    """A base with the stated ``Validator`` methods."""

    def __init__(self, on_fail: object = None, **kwargs: object) -> None:
        """Take the failure action and the validator's arguments."""

    def _validate(self, value: object, metadata: dict[str, object]) -> object:
        """Return the value."""
        return value


class _KeywordOnlyBase:
    """A base whose ``on_fail`` is keyword-only."""

    def __init__(self, *, on_fail: object = None, **kwargs: object) -> None:
        """Take the failure action by keyword only."""


class _OtherDefaultBase:
    """A base whose ``on_fail`` has another default."""

    def __init__(self, on_fail: object = "noop", **kwargs: object) -> None:
        """Take the failure action with another default."""


def test_a_base_with_the_stated_methods_matches_the_table() -> None:
    """Reading a real class's signatures gives the table's entries."""
    actual = {
        "Validator.__init__": signature_parameters(_StatedBase.__init__),
        "Validator._validate": signature_parameters(_StatedBase._validate),
    }
    stated = {member: VALIDATOR_SLICE[member] for member in actual}

    assert mismatches(stated, actual) == []


@pytest.mark.parametrize(
    "init",
    [_KeywordOnlyBase.__init__, _OtherDefaultBase.__init__],
    ids=["kind", "default"],
)
def test_a_base_of_another_kind_or_default_is_named(
    init: Callable[..., object],
) -> None:
    """A changed parameter kind or default is reported for its member."""
    actual = {"Validator.__init__": signature_parameters(init)}
    stated = {"Validator.__init__": VALIDATOR_SLICE["Validator.__init__"]}

    found = mismatches(stated, actual)

    assert len(found) == 1
    assert found[0].startswith("Validator.__init__ differs: stated ")


def test_missing_and_unstated_members_are_named() -> None:
    """A member absent from either side is reported by name."""
    stated = {"Validator.__init__": VALIDATOR_SLICE["Validator.__init__"]}
    actual = {"register_validator": VALIDATOR_SLICE["register_validator"]}

    assert mismatches(stated, actual) == [
        "Validator.__init__ is missing",
        "register_validator is not stated",
    ]


def test_every_parameter_kind_is_read_from_the_syntax_tree() -> None:
    """Positional-only, defaults, variadics and keyword-only are all read."""
    function = ast.parse("def f(a, /, b, c=1, *args, d, e=None, **kwargs): pass").body[
        0
    ]
    assert isinstance(function, ast.FunctionDef)

    assert declared_parameters(function) == (
        ("a", "POSITIONAL_ONLY", None),
        ("b", "POSITIONAL_OR_KEYWORD", None),
        ("c", "POSITIONAL_OR_KEYWORD", "1"),
        ("args", "VAR_POSITIONAL", None),
        ("d", "KEYWORD_ONLY", None),
        ("e", "KEYWORD_ONLY", "None"),
        ("kwargs", "VAR_KEYWORD", None),
    )


@pytest.mark.parametrize(
    "source",
    [
        "class _ValidatorBase:\n    pass\n",
        "if DEBUG:\n    class _ValidatorBase:\n        pass\n",
        "if TYPE_CHECKING:\n    class Other:\n        pass\n",
    ],
    ids=["outside-type-checking", "another-condition", "another-class"],
)
def test_a_source_without_the_declaration_is_refused(source: str) -> None:
    """Only a module-level ``if TYPE_CHECKING:`` ``_ValidatorBase`` is read."""
    with pytest.raises(ValueError, match="declares no TYPE_CHECKING _ValidatorBase"):
        declared_slice(source)


class _Validator:
    """A stand-in for Guardrails AI's ``Validator``."""


class _Composed(_DirectorAICoherence, _Validator):
    """A class of both required bases."""


class _AdapterOnly(_DirectorAICoherence):
    """A class without the Guardrails AI base."""


@pytest.mark.parametrize(
    "composed",
    [None, object(), _Validator, _AdapterOnly],
    ids=["none", "an-instance", "validator-only", "adapter-only"],
)
def test_a_composition_without_both_bases_is_refused(composed: object) -> None:
    """The registered class must be a class deriving from both bases."""
    with pytest.raises(TypeError, match="must derive from _DirectorAICoherence"):
        _checked_validator_class(composed, _Validator)


def test_a_composition_of_both_bases_is_returned() -> None:
    """A class deriving from both bases is returned unchanged."""
    assert _checked_validator_class(_Composed, _Validator) is _Composed


def test_the_registered_class_puts_the_adapter_before_the_validator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cooperative ``__init__`` reaches the package's ``Validator`` last."""
    _install_fake_guardrails(monkeypatch)
    from guardrails.validators import Validator

    validator_class = build_guardrails_validator_class(name="director-ai-slice-mro")

    assert validator_class.__mro__ == (
        validator_class,
        _DirectorAICoherence,
        Validator,
        object,
    )
