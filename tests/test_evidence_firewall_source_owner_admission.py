# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — a chunk with a recorded owner passes the owner check
"""The evidence firewall admits a chunk whose source owner is recorded.

With ``require_source_owner`` set, a chunk passes the ``source_owner_known``
check only when it records an owner. The passing outcome had no test: the
coverage pattern ``pass`` matched ``passed=True`` on its return line and hid it.
Both outcomes are screened through ``EvidenceFirewall.screen``.
"""

from __future__ import annotations

import hashlib

from director_ai.core.evidence_firewall import (
    CheckOutcome,
    EvidenceFirewall,
    FirewallContext,
    FirewallPolicy,
    RetrievedChunk,
)

TEXT = "policy text"


def _chunk(**metadata: object) -> RetrievedChunk:
    """Return a signed chunk of tenant ``acme`` with no source owner, plus extra metadata.

    The base carries none of the owner aliases (``source_owner``, ``kb_source_key``,
    ``source_id``, ``source``, ``external_id``), so only ``metadata`` can add one.

    Parameters
    ----------
    **metadata : object
        Fields added to the signed chunk's metadata.

    Returns
    -------
    RetrievedChunk
        The chunk.
    """
    base: dict[str, object] = {
        "tenant_id": "acme",
        "kb_signature_verified": True,
        "text_sha256": hashlib.sha256(TEXT.encode("utf-8")).hexdigest(),
    }
    return RetrievedChunk(chunk_id="doc1", text=TEXT, metadata={**base, **metadata})


def _owner_outcome(chunk: RetrievedChunk) -> tuple[bool, CheckOutcome]:
    """Screen one chunk under a policy that requires a source owner.

    Parameters
    ----------
    chunk : RetrievedChunk
        The chunk screened.

    Returns
    -------
    tuple[bool, CheckOutcome]
        Whether it was admitted, and its ``source_owner_known`` outcome.
    """
    firewall = EvidenceFirewall(FirewallPolicy(require_source_owner=True))
    report = firewall.screen([chunk], FirewallContext(tenant_id="acme", now_unix=0.0))
    verdict = report.verdicts[0]
    outcome = next(o for o in verdict.outcomes if o.name == "source_owner_known")
    return verdict.admitted, outcome


def test_a_chunk_with_a_recorded_owner_passes_and_is_admitted() -> None:
    """A recorded owner passes the check with no failure code."""
    admitted, outcome = _owner_outcome(_chunk(source_owner="crm-export"))
    assert outcome.passed is True
    assert outcome.reason == ""
    assert admitted is True


def test_a_chunk_without_an_owner_fails_the_same_check() -> None:
    """Without an owner the same screen refuses the chunk as owner-unknown."""
    admitted, outcome = _owner_outcome(_chunk())
    assert outcome.passed is False
    assert outcome.reason == "source_owner_unknown"
    assert admitted is False
