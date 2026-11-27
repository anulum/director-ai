# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Competitor AggreFact suite tests
"""The competitor AggreFact suite marks mock results and refuses unbuilt backends.

The suite is imported as ``benchmarks.competitor_aggrefact_suite``. The tests
used to put ``benchmarks/`` itself on ``sys.path`` and import the module by its
bare name, behind a lint exception.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.competitor_aggrefact_suite import (
    GalileoBackend,
    MockBackend,
    run_suite,
)

_DATASET = (
    {
        "doc": "Water boils at 100 C at sea level.",
        "claim": "Water boils at 100 C at sea level.",
        "label": 1,
        "dataset": "unit",
    },
    {
        "doc": "Earth has one moon.",
        "claim": "Earth has three moons.",
        "label": 0,
        "dataset": "unit",
    },
)


def test_mock_backend_results_are_marked_test_only(tmp_path: Path) -> None:
    """A mock run is labelled test-only and carries no benchmark evidence."""
    output = tmp_path / "mock.json"

    payload = run_suite(MockBackend(), dataset=_DATASET, output=output)
    written = json.loads(output.read_text(encoding="utf-8"))

    assert payload["model"] == "mock:test-only"
    assert payload["benchmark_evidence"] is False
    assert payload["provenance"]["test_only"] is True
    assert payload["provenance"]["credentialed_real_api"] is False
    assert "not valid benchmark evidence" in payload["provenance"]["warning"]
    assert written["provenance"] == payload["provenance"]


def test_unimplemented_real_backend_produces_no_metrics() -> None:
    """A real backend that is not built yet raises instead of scoring."""
    with pytest.raises(NotImplementedError):
        run_suite(GalileoBackend(api_key="dummy"), dataset=_DATASET)
