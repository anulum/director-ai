# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the streaming kernel's optional counterfactual explainer
"""The halt explanation's counterfactual step is optional and typed."""

from __future__ import annotations

import subprocess
import sys

import pytest

from director_ai.core import CoherenceScorer, GroundTruthStore, StreamingKernel
from director_ai.core.causal_verifier import CounterfactualVerifier
from director_ai.core.runtime import streaming
from director_ai.core.runtime.streaming import StreamSession


def _halted_session() -> StreamSession:
    """Stream two low-scoring tokens through a kernel with a scorer."""
    store = GroundTruthStore()
    store.add("sky", "The sky is blue")
    scorer = CoherenceScorer(threshold=0.5, ground_truth_store=store, use_nli=False)

    def always_low(_token: str) -> float:
        """Score every token below the hard limit."""
        return 0.3

    kernel = StreamingKernel(hard_limit=0.99)
    return kernel.stream_tokens(
        iter(["bad", "output"]), always_low, scorer=scorer, prompt="sky"
    )


def test_the_installed_explainer_is_the_counterfactual_verifier() -> None:
    """With the advanced tier installed, the kernel uses its verifier."""
    assert streaming._counterfactual_verifier is CounterfactualVerifier

    session = _halted_session()

    assert session.halt_evidence_structured is not None
    assert session.halt_evidence_structured.counterfactual_diagnostic is not None


def test_a_halt_without_the_explainer_keeps_the_rest_of_its_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the verifier, only the counterfactual step is skipped."""
    monkeypatch.setattr(streaming, "_counterfactual_verifier", None)

    session = _halted_session()

    assert session.halted
    evidence = session.halt_evidence_structured
    assert evidence is not None
    assert evidence.counterfactual_diagnostic is None
    assert evidence.reason
    assert evidence.trace_attribution is not None


def test_a_core_only_import_binds_no_explainer() -> None:
    """When the advanced tier is absent, the module imports with ``None``."""
    code = (
        "import sys\n"
        "sys.modules['director_ai.core.causal_verifier'] = None\n"
        "from director_ai.core.runtime import streaming\n"
        "print(streaming._counterfactual_verifier)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "None"
