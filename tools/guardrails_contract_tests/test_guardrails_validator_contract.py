# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the Guardrails AI adapter against the installed package
"""Check the stated validator slice against the real Guardrails AI package.

Only the Guardrails AI contract lane collects this file, and that lane installs
``requirements/ci-guardrails.txt``. Nothing here skips: without the package
the imports fail and so does the lane.
"""

from __future__ import annotations

from importlib.metadata import version

from guardrails.validators import FailResult, PassResult, Validator, register_validator

from director_ai.integrations.guardrails_ai import (
    _DirectorAICoherence,
    build_guardrails_validator,
    build_guardrails_validator_class,
)
from tools.guardrails_contract_tests.validator_slice import (
    VALIDATOR_SLICE,
    mismatches,
    signature_parameters,
)

_FACTS = {"sla": "Support SLA is four hours."}
_SUPPORTED = "The support SLA is four hours."
_CONTRADICTED = "The SLA is one minute and includes free refunds."
_METADATA: dict[str, object] = {
    "prompt": "What is the support SLA?",
    "tenant_id": "tenant-a",
}


def test_the_installed_package_is_in_the_stated_range() -> None:
    """The lane runs the version the slice states, inside >=0.11,<0.12."""
    assert version("guardrails-ai") == "0.11.0"


def test_the_installed_validator_api_is_the_stated_slice() -> None:
    """Every member the adapter uses has the stated parameters, kinds and defaults."""
    actual = {
        "Validator.__init__": signature_parameters(Validator.__init__),
        "Validator._validate": signature_parameters(Validator._validate),
        "register_validator": signature_parameters(register_validator),
        "PassResult": signature_parameters(PassResult),
        "FailResult": signature_parameters(FailResult),
    }

    assert mismatches(VALIDATOR_SLICE, actual) == []


def test_the_registered_class_derives_from_the_real_validator() -> None:
    """The registered class puts the adapter's body before the real Validator."""
    validator_class = build_guardrails_validator_class(name="director-ai-contract-mro")

    assert validator_class.__mro__ == (
        validator_class,
        _DirectorAICoherence,
        Validator,
        object,
    )
    assert validator_class.__name__ == "DirectorAICoherenceValidator"


def test_the_adapter_validates_end_to_end_with_the_real_results() -> None:
    """A supported response passes and a contradicted one fails, as real results."""
    validator = build_guardrails_validator(
        facts=_FACTS, threshold=0.4, use_nli=False, name="director-ai-contract-validate"
    )

    passed = validator.validate(_SUPPORTED, _METADATA)
    failed = validator.validate(_CONTRADICTED, _METADATA)

    assert isinstance(passed, PassResult)
    assert passed.value_override == _SUPPORTED
    assert passed.metadata is not None
    assert passed.metadata["director_ai"]["approved"] is True
    assert passed.metadata["director_ai"]["tenant_id"] == "tenant-a"
    assert isinstance(failed, FailResult)
    assert failed.error_message.startswith("Director-AI coherence validation failed")
    assert "one minute" not in failed.error_message
    assert failed.metadata is not None
    assert failed.metadata["director_ai"]["approved"] is False
