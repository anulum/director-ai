# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Optional vector metadata and access before any facts are added
"""Verify optional vector metadata and access before any facts are added."""

from __future__ import annotations

from importlib import import_module

from director_ai.core.retrieval.vector_store import (
    InMemoryBackend,
    VectorGroundTruthStore,
)


class TestVectorStoreMetadata:
    """Verify InMemoryBackend and VectorGroundTruthStore handle empty metadata."""

    def test_in_memory_add_with_none_metadata(self) -> None:
        """Store a vector entry when the caller omits metadata."""
        backend = InMemoryBackend()
        backend.add("doc1", "hello world", metadata=None)
        assert backend.count() == 1

    def test_in_memory_add_with_empty_metadata(self) -> None:
        """Store a vector entry with an empty metadata mapping."""
        backend = InMemoryBackend()
        backend.add("doc1", "hello world", metadata={})
        assert backend.count() == 1

    def test_vector_store_add_fact(self) -> None:
        """Add a fact through the store's public interface."""
        store = VectorGroundTruthStore()
        store.add_fact("test key", "test value")
        result = store.retrieve_context("test key")
        assert result is not None
        assert "test" in result

    def test_vector_store_starts_empty(self) -> None:
        """Create an empty store through either import path."""
        compatibility_module = import_module("director_ai.core.vector_store")
        assert compatibility_module.InMemoryBackend is InMemoryBackend
        assert compatibility_module.VectorGroundTruthStore is VectorGroundTruthStore
        store = VectorGroundTruthStore()
        assert store.backend.count() == 0
