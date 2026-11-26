# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the stated slice of the Guardrails AI validator API
"""The slice of Guardrails AI's validator API that the Director-AI adapter uses.

Both sides are checked against this one table. The contract lane compares the
installed package's signatures with it, and the main lane compares the
adapter's ``TYPE_CHECKING`` declaration of ``_ValidatorBase`` with it, so a
change on either side fails a test. Each parameter is its name, the name of
its :class:`inspect.Parameter` kind, and the ``repr`` of its default, or None
when it has none. The table states ``guardrails-ai`` 0.11.0, the version the
contract lane's lock pins inside the supported range ``>=0.11,<0.12``.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Callable, Mapping

Parameter = tuple[str, str, str | None]
"""A parameter's name, its kind's name, and the ``repr`` of its default."""

ADAPTER = "src/director_ai/integrations/guardrails_ai.py"
"""The adapter whose ``TYPE_CHECKING`` declaration states the slice."""

DECLARED_MEMBERS = {
    "__init__": "Validator.__init__",
    "_validate": "Validator._validate",
}
"""The methods of the declared ``_ValidatorBase`` and their table entries."""

_POSITIONAL = "POSITIONAL_OR_KEYWORD"
_KEYWORD = "KEYWORD_ONLY"

VALIDATOR_SLICE: dict[str, tuple[Parameter, ...]] = {
    "Validator.__init__": (
        ("self", _POSITIONAL, None),
        ("on_fail", _POSITIONAL, "None"),
        ("kwargs", "VAR_KEYWORD", None),
    ),
    "Validator._validate": (
        ("self", _POSITIONAL, None),
        ("value", _POSITIONAL, None),
        ("metadata", _POSITIONAL, None),
    ),
    "register_validator": (
        ("name", _POSITIONAL, None),
        ("data_type", _POSITIONAL, None),
        ("has_guardrails_endpoint", _POSITIONAL, "False"),
    ),
    "PassResult": (
        ("outcome", _KEYWORD, "<Outcome.PASS: 'pass'>"),
        ("metadata", _KEYWORD, "None"),
        ("validated_chunk", _KEYWORD, "None"),
        (
            "value_override",
            _KEYWORD,
            "<class 'guardrails_ai.types.pass_result.PassResult.ValueOverrideSentinel'>",
        ),
    ),
    "FailResult": (
        ("outcome", _KEYWORD, "<Outcome.FAIL: 'fail'>"),
        ("metadata", _KEYWORD, "None"),
        ("validated_chunk", _KEYWORD, "None"),
        ("error_message", _KEYWORD, None),
        ("fix_value", _KEYWORD, "None"),
        ("error_spans", _KEYWORD, "None"),
    ),
}
"""Every member of the API the adapter calls or overrides, as installed."""


def signature_parameters(member: Callable[..., object]) -> tuple[Parameter, ...]:
    """Return the parameters of a real member, read by :func:`inspect.signature`.

    Parameters
    ----------
    member : Callable[..., object]
        A function, a method taken from its class, or a class, whose
        signature is then that of its constructor without ``self``.

    Returns
    -------
    tuple[Parameter, ...]
        Each parameter's name, kind name and default ``repr``, in order.
    """
    return tuple(
        (
            parameter.name,
            parameter.kind.name,
            None
            if parameter.default is inspect.Parameter.empty
            else repr(parameter.default),
        )
        for parameter in inspect.signature(member).parameters.values()
    )


def declared_parameters(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[Parameter, ...]:
    """Return the parameters a function declares, read from its syntax tree.

    Parameters
    ----------
    function : ast.FunctionDef | ast.AsyncFunctionDef
        The declaration.

    Returns
    -------
    tuple[Parameter, ...]
        Each parameter's name, kind name and default source, in order.
    """
    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults: list[ast.expr | None] = [None] * (
        len(positional) - len(arguments.defaults)
    )
    defaults.extend(arguments.defaults)
    parameters: list[Parameter] = []
    for index, (argument, default) in enumerate(zip(positional, defaults, strict=True)):
        kind = "POSITIONAL_ONLY" if index < len(arguments.posonlyargs) else _POSITIONAL
        parameters.append(
            (argument.arg, kind, None if default is None else ast.unparse(default))
        )
    if arguments.vararg is not None:
        parameters.append((arguments.vararg.arg, "VAR_POSITIONAL", None))
    for argument, keyword_default in zip(
        arguments.kwonlyargs, arguments.kw_defaults, strict=True
    ):
        parameters.append(
            (
                argument.arg,
                _KEYWORD,
                None if keyword_default is None else ast.unparse(keyword_default),
            )
        )
    if arguments.kwarg is not None:
        parameters.append((arguments.kwarg.arg, "VAR_KEYWORD", None))
    return tuple(parameters)


def _is_type_checking(test: ast.expr) -> bool:
    """Return whether an ``if`` test is the bare name ``TYPE_CHECKING``."""
    return isinstance(test, ast.Name) and test.id == "TYPE_CHECKING"


def declared_slice(source: str) -> dict[str, tuple[Parameter, ...]]:
    """Return the slice the adapter's ``TYPE_CHECKING`` ``_ValidatorBase`` declares.

    Parameters
    ----------
    source : str
        The adapter's source text.

    Returns
    -------
    dict[str, tuple[Parameter, ...]]
        The declared methods' parameters, keyed by their table entries.

    Raises
    ------
    ValueError
        If no module-level ``if TYPE_CHECKING:`` declares ``_ValidatorBase``.
    """
    for statement in ast.parse(source).body:
        if not isinstance(statement, ast.If) or not _is_type_checking(statement.test):
            continue
        for node in statement.body:
            if isinstance(node, ast.ClassDef) and node.name == "_ValidatorBase":
                return {
                    DECLARED_MEMBERS[item.name]: declared_parameters(item)
                    for item in node.body
                    if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
                    and item.name in DECLARED_MEMBERS
                }
    raise ValueError("The adapter declares no TYPE_CHECKING _ValidatorBase")


def mismatches(
    expected: Mapping[str, tuple[Parameter, ...]],
    actual: Mapping[str, tuple[Parameter, ...]],
) -> list[str]:
    """Name every member whose parameters differ between two slices.

    Parameters
    ----------
    expected : Mapping[str, tuple[Parameter, ...]]
        The stated slice, or the part of it under comparison.
    actual : Mapping[str, tuple[Parameter, ...]]
        The slice read from the package or from the declaration.

    Returns
    -------
    list[str]
        One message per member that is missing, extra or different; empty
        when the two slices are equal.
    """
    messages = [
        f"{member} is missing" for member in sorted(set(expected) - set(actual))
    ]
    messages.extend(
        f"{member} is not stated" for member in sorted(set(actual) - set(expected))
    )
    messages.extend(
        f"{member} differs: stated {expected[member]}, found {actual[member]}"
        for member in sorted(set(expected) & set(actual))
        if expected[member] != actual[member]
    )
    return messages
