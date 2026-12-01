# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — That score cache entries are scoped to their current generation
"""Verify that score cache entries are scoped to their current generation."""

from __future__ import annotations

from director_ai.core.cache import ScoreCache


class TestCacheGeneration:
    """Exercise lifecycle transitions between score cache generations."""

    def test_initial_generation_zero(self) -> None:
        """Start the cache at generation zero."""
        c = ScoreCache(max_size=16)
        assert c.generation == 0

    def test_invalidate_bumps_generation(self) -> None:
        """Advance the generation when invalidating scores."""
        c = ScoreCache(max_size=16)
        c.invalidate()
        assert c.generation == 1

    def test_old_generation_entry_evicted(self) -> None:
        """Hide entries written in a prior generation."""
        c = ScoreCache(max_size=16)
        c.put("q", "p", 0.8, 0.1, 0.2)
        assert c.get("q", "p") is not None
        c.invalidate()
        assert c.get("q", "p") is None

    def test_new_generation_entry_survives(self) -> None:
        """Return the entry added to the current generation."""
        c = ScoreCache(max_size=16)
        c.invalidate()
        c.put("q", "p", 0.8, 0.1, 0.2)
        assert c.get("q", "p") is not None

    def test_multiple_invalidations(self) -> None:
        """Advance the generation on each invalidation."""
        c = ScoreCache(max_size=16)
        c.put("q", "p", 0.8, 0.1, 0.2)
        c.invalidate()
        c.invalidate()
        c.invalidate()
        assert c.generation == 3
        assert c.get("q", "p") is None
        c.put("q", "p", 0.9, 0.0, 0.1)
        assert c.get("q", "p") is not None
