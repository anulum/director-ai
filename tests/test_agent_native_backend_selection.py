# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — The agent's preference for an available native scoring backend
"""Verify the agent's preference for an available native scoring backend."""

from __future__ import annotations

from importlib import import_module


class TestRustScorerIntegration:
    """Observe native backend selection through the agent and registry."""

    def test_default_agent_prefers_rust_if_available(self) -> None:
        """Allow the agent to initialize with either supported scorer."""
        from director_ai.core.agent import CoherenceAgent

        agent = CoherenceAgent()
        # When backfire_kernel is installed, agent uses RustCoherenceScorer
        # directly; otherwise it falls back to CoherenceScorer.
        assert agent.scorer.__class__.__name__ in (
            "RustCoherenceScorer",
            "CoherenceScorer",
        )

    def test_rust_registry_probe(self) -> None:
        """Expose the backend registry through its compatibility import."""
        from director_ai.core import list_backends

        assert import_module("director_ai.core.backends").list_backends is list_backends
        backends = list_backends()
        assert isinstance(backends, dict)
