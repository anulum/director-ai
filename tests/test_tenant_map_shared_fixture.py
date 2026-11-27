# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the Python tenant-map loader against the fixture the Go gateway reads
"""The Python half of the shared API-key-to-tenant map fixture.

``tests/fixtures/api_key_tenant_maps.json`` lists maps, valid and invalid. The
Go gateway's ``config.ParseTenantMap`` test reads the same file, so the two
validators accept and refuse the same maps, with messages that share each
case's phrase. This is the Python half of the ruling's witness 008-W2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

import pytest

from director_ai.core.tenant_ids import load_api_key_tenant_map

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "api_key_tenant_maps.json"


class _Case(TypedDict, total=False):
    """One fixture entry; ``map`` is set when valid, ``error`` on most invalid ones."""

    name: str
    raw: str
    valid: bool
    map: dict[str, str]
    error: str


def _cases() -> list[_Case]:
    """Return the fixture's cases."""
    document = json.loads(FIXTURE.read_text(encoding="utf-8"))
    cases: list[_Case] = document["cases"]
    return cases


CASES = _cases()


def test_the_fixture_has_valid_and_invalid_cases() -> None:
    """Both kinds are present, so neither side can pass by refusing or accepting all."""
    kinds = {case["valid"] for case in CASES}

    assert kinds == {True, False}


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_python_loader_agrees_with_the_fixture(case: _Case) -> None:
    """A valid map loads as listed; an invalid one is refused with the listed phrase."""
    if case["valid"]:
        assert load_api_key_tenant_map(case["raw"]) == case["map"]
        return
    with pytest.raises(RuntimeError) as refused:
        load_api_key_tenant_map(case["raw"])
    if "error" in case:
        assert case["error"] in str(refused.value)
