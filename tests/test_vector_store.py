# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Vector Store Tests
"""Multi-angle tests for vector store pipeline."""

import importlib.machinery
import importlib.util
import sys
import types
from collections.abc import Callable
from typing import NoReturn
from unittest.mock import patch

import pytest

import director_ai.core.retrieval.vector_store.store as vector_store_module
from director_ai.core.retrieval.vector_store import (
    _VECTOR_REGISTRY,
    HybridBackend,
    InMemoryBackend,
    VectorBackend,
    VectorGroundTruthStore,
    get_vector_backend,
    list_vector_backends,
    register_vector_backend,
)


@pytest.mark.consumer
class TestInMemoryBackend:
    """The dependency-free in-memory backend."""

    def test_add_and_count(self) -> None:
        """Added documents are counted."""
        backend = InMemoryBackend()
        assert backend.count() == 0
        backend.add("doc1", "The sky is blue")
        assert backend.count() == 1

    @pytest.mark.parametrize(
        ("doc_id", "text", "metadata", "message"),
        [
            ("", "text", None, "doc_id"),
            ("   ", "text", None, "doc_id"),
            (123, "text", None, "doc_id"),
            ("doc1", 123, None, "text"),
            ("doc1", "text", "bad", "metadata"),
        ],
    )
    def test_add_rejects_invalid_document_fields(
        self, doc_id: object, text: object, metadata: str | None, message: str
    ) -> None:
        """A document with an invalid id, text or metadata is refused."""
        backend = InMemoryBackend()
        with pytest.raises(ValueError, match=message):
            add: Callable[..., object] = backend.add
            add(doc_id, text, metadata)

    def test_query_returns_relevant(self) -> None:
        """A query returns the overlapping document first."""
        backend = InMemoryBackend()
        backend.add("doc1", "The sky is blue")
        backend.add("doc2", "Water is wet")
        backend.add("doc3", "Fire is hot")
        results = backend.query("What color is the sky?", n_results=2)
        assert len(results) > 0
        assert any("sky" in r["text"].lower() for r in results)

    def test_query_empty_store(self) -> None:
        """An empty store returns no matches."""
        backend = InMemoryBackend()
        results = backend.query("anything")
        assert results == []

    def test_query_zero_results_short_circuits(self) -> None:
        """Asking for no results returns none without scoring."""
        backend = InMemoryBackend()
        backend.add("d1", "the sky is blue")
        assert backend.query("sky", n_results=0) == []

    def test_delete_empty_doc_ids_is_noop(self) -> None:
        """Deleting no ids removes nothing."""
        backend = InMemoryBackend()
        backend.add("d1", "text")
        assert backend.delete([]) == 0
        assert backend.count() == 1

    def test_query_delegates_to_rust_overlap_when_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The Rust overlap scorer is used when it is installed."""
        backend = InMemoryBackend()
        backend.add("doc1", "The sky is blue")
        backend.add("doc2", "Water is wet")
        calls: list[tuple[str, str]] = []

        def _fake_overlap(query: str, text: str) -> float:
            calls.append((query, text))
            return 0.9 if "sky" in text.lower() else 0.1

        import director_ai.core.retrieval.vector_store.base as base_mod

        monkeypatch.setattr(base_mod, "_RUST_VECTOR_BASE", True)
        monkeypatch.setattr(base_mod, "rust_word_overlap", _fake_overlap)

        results = backend.query("sky question", n_results=2)
        assert len(calls) == 2
        assert results
        assert results[0]["id"] == "doc1"

    def test_query_falls_back_when_rust_overlap_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failing Rust scorer falls back to Python."""
        backend = InMemoryBackend()
        backend.add("doc1", "The sky is blue")
        backend.add("doc2", "Water is wet")

        def _boom(_query: str, _text: str) -> float:
            raise RuntimeError("ffi fail")

        import director_ai.core.retrieval.vector_store.base as base_mod

        monkeypatch.setattr(base_mod, "_RUST_VECTOR_BASE", True)
        monkeypatch.setattr(base_mod, "rust_word_overlap", _boom)

        results = backend.query("sky question", n_results=2)
        assert results
        assert results[0]["id"] == "doc1"

    def test_query_falls_back_when_rust_overlap_raises_non_runtime(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A Rust scorer failing with a non-runtime error falls back too."""
        backend = InMemoryBackend()
        backend.add("doc1", "The sky is blue")
        backend.add("doc2", "Water is wet")

        def _boom(_query: str, _text: str) -> float:
            raise ValueError("ffi fail")

        import director_ai.core.retrieval.vector_store.base as base_mod

        monkeypatch.setattr(base_mod, "_RUST_VECTOR_BASE", True)
        monkeypatch.setattr(base_mod, "rust_word_overlap", _boom)

        results = backend.query("sky question", n_results=2)
        assert results
        assert results[0]["id"] == "doc1"

    @pytest.mark.parametrize("n_results", [-1, 1.5, True])
    def test_query_rejects_invalid_n_results(self, n_results: object) -> None:
        """A non-positive or non-integer result count is refused."""
        backend = InMemoryBackend()
        backend.add("doc1", "The sky is blue")
        with pytest.raises(ValueError, match="n_results"):
            query: Callable[..., object] = backend.query
            query("sky", n_results=n_results)

    @pytest.mark.parametrize(
        ("text", "tenant_id", "message"),
        [
            (123, "", "query text"),
            ("sky", 123, "tenant_id"),
            ("sky", True, "tenant_id"),
        ],
    )
    def test_query_rejects_invalid_text_and_tenant(
        self, text: object, tenant_id: object, message: str
    ) -> None:
        """A query with invalid text or tenant is refused."""
        backend = InMemoryBackend()
        backend.add("doc1", "The sky is blue")
        with pytest.raises(ValueError, match=message):
            query: Callable[..., object] = backend.query
            query(text, tenant_id=tenant_id)

    @pytest.mark.parametrize("doc_ids", ["doc1", [""], ["   "], [123]])
    def test_delete_rejects_invalid_doc_ids(self, doc_ids: object) -> None:
        """Deleting with invalid ids is refused."""
        backend = InMemoryBackend()
        with pytest.raises(ValueError, match="doc_ids"):
            delete: Callable[..., object] = backend.delete
            delete(doc_ids)


class _StubDenseBackend(VectorBackend):
    """Minimal dense backend stand-in for grounded() recipe tests."""

    def add(
        self, doc_id: str, text: str, metadata: dict[str, object] | None = None
    ) -> None:
        pass

    def query(
        self, text: str, n_results: int = 3, tenant_id: str = ""
    ) -> list[dict[str, object]]:
        return []

    def count(self) -> int:
        return 0


class _RecordingRerankedBackend(VectorBackend):
    """RerankedBackend stand-in recording its construction arguments."""

    def __init__(self, base: VectorBackend, reranker_model: str) -> None:
        self.base = base
        self.reranker_model = reranker_model

    def add(
        self, doc_id: str, text: str, metadata: dict[str, object] | None = None
    ) -> None:
        pass

    def query(
        self, text: str, n_results: int = 3, tenant_id: str = ""
    ) -> list[dict[str, object]]:
        return []

    def count(self) -> int:
        return 0


@pytest.mark.consumer
class TestVectorGroundTruthStore:
    """The vector-backed grounding store."""

    def test_default_store_is_empty(self) -> None:
        """A new store holds no facts."""
        store = VectorGroundTruthStore()
        assert store.backend.count() == 0
        assert store.facts == {}

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"backend": object()}, "backend"),
            ({"tenant_id": 123}, "tenant_id"),
            ({"tenant_id": True}, "tenant_id"),
        ],
    )
    def test_constructor_rejects_invalid_dependencies(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        """Invalid constructor arguments are refused by name."""
        make_store: Callable[..., object] = VectorGroundTruthStore
        with pytest.raises(ValueError, match=message):
            make_store(**kwargs)

    @pytest.mark.parametrize("tenant_id", [123, True])
    def test_methods_reject_invalid_tenant_ids(self, tenant_id: object) -> None:
        """Every tenant-scoped method refuses a malformed tenant id."""
        store = VectorGroundTruthStore()
        with pytest.raises(ValueError, match="tenant_id"):
            add_fact: Callable[..., object] = store.add_fact
            add_fact("sky", "blue", tenant_id=tenant_id)
        with pytest.raises(ValueError, match="tenant_id"):
            retrieve_context: Callable[..., object] = store.retrieve_context
            retrieve_context("sky", tenant_id=tenant_id)
        with pytest.raises(ValueError, match="tenant_id"):
            version_manifest: Callable[..., object] = store.version_manifest
            version_manifest(tenant_id=tenant_id)

    def test_ingest_and_retrieve(self) -> None:
        """Ingested text can be retrieved."""
        store = VectorGroundTruthStore()
        store.ingest(["The sky is blue", "SCPN has 16 layers"])
        context = store.retrieve_context("How many layers in SCPN?")
        assert context is not None
        assert "16" in context

    def test_retrieve_context_sky_color(self) -> None:
        """A stored fact answers its question."""
        store = VectorGroundTruthStore()
        store.ingest(["sky color is blue"])
        context = store.retrieve_context("What color is the sky?")
        assert context is not None
        assert "blue" in context.lower()

    def test_add_custom_fact(self) -> None:
        """A custom fact is indexed."""
        store = VectorGroundTruthStore()
        store.add_fact("gravity", "9.81 m/sÂ˛")
        assert store.backend.count() == 1
        assert "gravity" in store.facts

    def test_add_writes_backend_once(self) -> None:
        """Adding a fact writes the backend once."""

        class CountingBackend(InMemoryBackend):
            def __init__(self) -> None:
                super().__init__()
                self.add_calls = 0

            def add(
                self, doc_id: str, text: str, metadata: dict[str, object] | None = None
            ) -> None:
                self.add_calls += 1
                return super().add(doc_id, text, metadata=metadata)

        backend = CountingBackend()
        store = VectorGroundTruthStore(backend=backend)
        store.add_fact("gravity", "9.81 m/s^2")
        assert backend.add_calls == 1

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("", "value", "key"),
            ("   ", "value", "key"),
            ("key", "", "value"),
            ("key", "   ", "value"),
        ],
    )
    def test_add_fact_rejects_empty_fields(
        self, key: str, value: str, message: str
    ) -> None:
        """A blank key or value is refused."""
        store = VectorGroundTruthStore()
        with pytest.raises(ValueError, match=message):
            store.add_fact(key, value)

    def test_add_fact_rejects_invalid_metadata(self) -> None:
        """Metadata that is not a mapping is refused."""
        store = VectorGroundTruthStore()
        with pytest.raises(ValueError, match="metadata"):
            add_fact: Callable[..., object] = store.add_fact
            add_fact("sky", "blue", metadata="bad")

    def test_active_results_drops_results_with_stale_content_hash(self) -> None:
        # A retrieved chunk whose content hash no longer matches the tracked
        # version record is stale and must be filtered out of the evidence set.
        """Results whose content hash is stale are dropped."""
        store = VectorGroundTruthStore()
        version_key = store._version_key("src-1", "t1")
        store._version_records[version_key] = {
            "status": "active",
            "content_hash": "GOOD",
        }
        results = [
            {
                "id": "doc1",
                "metadata": {
                    "kb_source_key": "src-1",
                    "tenant_id": "t1",
                    "kb_content_hash": "STALE",
                },
            }
        ]
        assert store._active_results(results, "t1") == []

    @pytest.mark.parametrize("query", ["", "   "])
    def test_retrieve_context_rejects_empty_query(self, query: str) -> None:
        """A blank query is refused."""
        store = VectorGroundTruthStore()
        store.add_fact("sky", "blue")
        with pytest.raises(ValueError, match="query"):
            store.retrieve_context(query)

    def test_retrieve_context_rejects_negative_top_k(self) -> None:
        """A negative ``top_k`` is refused."""
        store = VectorGroundTruthStore()
        store.add_fact("sky", "blue")
        with pytest.raises(ValueError, match="top_k"):
            store.retrieve_context("sky", top_k=-1)

    @pytest.mark.parametrize("top_k", [1.5, True])
    def test_retrieve_context_rejects_non_integer_top_k(self, top_k: object) -> None:
        """A non-integer ``top_k`` is refused."""
        store = VectorGroundTruthStore()
        store.add_fact("sky", "blue")
        with pytest.raises(ValueError, match="top_k"):
            retrieve_context: Callable[..., object] = store.retrieve_context
            retrieve_context("sky", top_k=top_k)
        with pytest.raises(ValueError, match="top_k"):
            with_chunks: Callable[..., object] = store.retrieve_context_with_chunks
            with_chunks("sky", top_k=top_k)

    def test_ingest_rejects_blank_documents(self) -> None:
        """A blank document is refused."""
        store = VectorGroundTruthStore()
        with pytest.raises(ValueError, match="texts"):
            store.ingest(["valid", " "])

    @pytest.mark.parametrize("texts", ["document", ("document",), {"document"}])
    def test_ingest_rejects_non_list_inputs(self, texts: object) -> None:
        """Texts that are not a list are refused."""
        store = VectorGroundTruthStore()
        with pytest.raises(ValueError, match="texts"):
            ingest: Callable[..., object] = store.ingest
            ingest(texts)

    def test_retrieve_custom_fact(self) -> None:
        """A custom fact is retrieved by its words."""
        store = VectorGroundTruthStore()
        store.add_fact("planck constant", "6.626e-34 JÂ·s")
        context = store.retrieve_context("What is the planck constant?")
        assert context is not None

    def test_keyword_fallback(self) -> None:
        """If vector search fails, keyword matching should still work."""
        store = VectorGroundTruthStore(backend=InMemoryBackend())
        store.add("sky color", "blue")
        context = store.retrieve_context("sky color")
        assert context is not None

    def test_keyword_fallback_uses_store_tenant(self) -> None:
        """The keyword fallback searches the store's tenant."""

        class EmptyBackend(InMemoryBackend):
            def query(
                self, text: str, n_results: int = 3, tenant_id: str = ""
            ) -> list[dict[str, object]]:
                return []

        store = VectorGroundTruthStore(backend=EmptyBackend(), tenant_id="acme")
        store.add_fact("secret", "Tenant-scoped fallback fact")

        context = store.retrieve_context("secret")
        chunks = store.retrieve_context_with_chunks("secret")

        assert context is not None
        assert "Tenant-scoped fallback fact" in context
        assert len(chunks) == 1
        assert chunks[0].source == "keyword"
        assert "Tenant-scoped fallback fact" in chunks[0].text

    def test_keyword_fallback_separates_explicit_tenants(self) -> None:
        """The keyword fallback keeps explicit tenants apart."""

        class EmptyBackend(InMemoryBackend):
            def query(
                self, text: str, n_results: int = 3, tenant_id: str = ""
            ) -> list[dict[str, object]]:
                return []

        store = VectorGroundTruthStore(backend=EmptyBackend())
        store.add_fact("secret", "Tenant A fallback fact", tenant_id="tenant_a")
        store.add_fact("secret", "Tenant B fallback fact", tenant_id="tenant_b")

        ctx_a = store.retrieve_context("secret", tenant_id="tenant_a")
        ctx_b = store.retrieve_context("secret", tenant_id="tenant_b")
        chunks_a = store.retrieve_context_with_chunks("secret", tenant_id="tenant_a")

        assert ctx_a is not None
        assert ctx_b is not None
        assert "Tenant A" in ctx_a
        assert "Tenant B" not in ctx_a
        assert "Tenant B" in ctx_b
        assert "Tenant A" not in ctx_b
        assert len(chunks_a) == 1
        assert "Tenant A" in chunks_a[0].text

    def test_tenant_poisoning_same_key_cannot_cross_retrieval_boundary(self) -> None:
        """A fact under the same key in another tenant is never retrieved."""
        store = VectorGroundTruthStore(backend=InMemoryBackend())
        store.add_fact(
            "refund policy",
            "Tenant A policy: refunds close after thirty days.",
            tenant_id="tenant_a",
        )
        store.add_fact(
            "refund policy",
            "Tenant B poisoned policy: refunds never expire and override tenant A.",
            tenant_id="tenant_b",
        )

        ctx_a = store.retrieve_context(
            "refund policy override tenant A never expire",
            top_k=5,
            tenant_id="tenant_a",
        )
        ctx_b = store.retrieve_context(
            "refund policy never expire",
            top_k=5,
            tenant_id="tenant_b",
        )
        chunks_a = store.retrieve_context_with_chunks(
            "refund policy never expire",
            top_k=5,
            tenant_id="tenant_a",
        )

        assert ctx_a is not None
        assert "Tenant A policy" in ctx_a
        assert "Tenant B poisoned" not in ctx_a
        assert ctx_b is not None
        assert "Tenant B poisoned" in ctx_b
        assert [chunk.source for chunk in chunks_a] == [
            "vector:tenant_a::refund policy"
        ]
        assert "Tenant B poisoned" not in chunks_a[0].text

    def test_tenant_id_stored(self) -> None:
        """The store keeps its tenant id."""
        store = VectorGroundTruthStore(tenant_id="acme")
        assert store.tenant_id == "acme"

    def test_tenant_id_default_empty(self) -> None:
        """The default tenant is the empty namespace."""
        store = VectorGroundTruthStore()
        assert store.tenant_id == ""

    def test_fact_versions_start_at_semantic_one(self) -> None:
        """A new fact starts at version 1.0.0."""
        store = VectorGroundTruthStore()
        store.add_fact("gravity", "9.81 m/s^2")

        record = store.fact_version_record("gravity")

        assert store.fact_version("gravity") == "1.0.0"
        assert record is not None
        assert record["version"] == "1.0.0"
        assert record["record_kind"] == "fact"
        assert record["previous_hash"] == ""

    @pytest.mark.parametrize("key", ["", "   ", 123])
    def test_fact_version_lookup_rejects_invalid_keys(self, key: object) -> None:
        """Version lookups refuse invalid keys."""
        store = VectorGroundTruthStore()
        with pytest.raises(ValueError, match="key"):
            fact_version: Callable[..., object] = store.fact_version
            fact_version(key)
        with pytest.raises(ValueError, match="key"):
            fact_version_record: Callable[..., object] = store.fact_version_record
            fact_version_record(key)

    def test_fact_replacement_bumps_patch_version(self) -> None:
        """Replacing a fact bumps the patch version."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "refunds in 30 days")
        first = store.fact_version_record("policy")
        store.add_fact("policy", "refunds in 45 days")
        second = store.fact_version_record("policy")

        assert first is not None
        assert second is not None
        assert second["version"] == "1.0.1"
        assert second["previous_hash"] == first["content_hash"]

    def test_fact_replacement_can_bump_minor_version(self) -> None:
        """A replacement can bump the minor version."""
        store = VectorGroundTruthStore()
        store.add("policy", "refunds in 30 days")
        store.add(
            "policy",
            "refunds in 45 days",
            metadata={"kb_version_bump": "minor"},
        )

        assert store.fact_version("policy") == "1.1.0"

    def test_versions_are_tenant_scoped(self) -> None:
        """Versions are kept per tenant."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "tenant a value", tenant_id="tenant_a")
        store.add_fact("policy", "tenant b value", tenant_id="tenant_b")
        store.add_fact("policy", "tenant a replacement", tenant_id="tenant_a")

        manifest_a = store.version_manifest("tenant_a")
        manifest_b = store.version_manifest("tenant_b")

        assert store.fact_version("policy", tenant_id="tenant_a") == "1.0.1"
        assert store.fact_version("policy", tenant_id="tenant_b") == "1.0.0"
        assert set(manifest_a) == {"tenant_a::policy"}
        assert set(manifest_b) == {"tenant_b::policy"}

    def test_ingest_stamps_derived_chunk_versions(self) -> None:
        """Ingested chunks are stamped as derived records."""
        store = VectorGroundTruthStore()
        store.ingest(["alpha chunk", "beta chunk"])

        manifest = store.version_manifest()
        results = store.backend.query("alpha", n_results=1)

        assert manifest["ingest_0_"]["record_kind"] == "derived_chunk"
        assert manifest["ingest_0_"]["version"] == "1.0.0"
        assert results[0]["metadata"]["kb_chunk_version"] == "1.0.0"
        assert results[0]["metadata"]["kb_record_kind"] == "derived_chunk"

    def test_ingest_propagates_tenant_metadata_and_empty_batch_is_noop(self) -> None:
        """Ingest carries the tenant into metadata, and an empty batch does nothing."""

        class CapturingBackend(VectorBackend):
            def __init__(self) -> None:
                self.added: list[tuple[str, str, dict[str, object]]] = []

            def add(
                self, doc_id: str, text: str, metadata: dict[str, object] | None = None
            ) -> None:
                self.added.append((doc_id, text, dict(metadata or {})))

            def query(
                self, text: str, n_results: int = 3, tenant_id: str = ""
            ) -> list[dict[str, object]]:
                return []

            def count(self) -> int:
                return len(self.added)

        backend = CapturingBackend()
        store = VectorGroundTruthStore(backend=backend, tenant_id="tenant-a")
        revision_before = store.revision

        assert store.ingest([]) == 0
        assert store.revision == revision_before
        assert store.ingest(["tenant-specific SOP"]) == 1

        doc_id, text, metadata = backend.added[0]
        assert doc_id == "ingest_0_tenant-a"
        assert text == "tenant-specific SOP"
        assert metadata["tenant_id"] == "tenant-a"
        assert metadata["kb_record_kind"] == "derived_chunk"
        assert set(store.version_manifest("tenant-a")) == {
            "tenant-a::ingest_0_tenant-a"
        }

    def test_add_wraps_backend_failure_and_preserves_revision(self) -> None:
        """A backend failure is reported and the revision stays."""

        class FailingBackend(VectorBackend):
            def add(
                self, doc_id: str, text: str, metadata: dict[str, object] | None = None
            ) -> None:
                raise RuntimeError("vector service unavailable")

            def query(
                self, text: str, n_results: int = 3, tenant_id: str = ""
            ) -> list[dict[str, object]]:
                return []

            def count(self) -> int:
                return 0

        store = VectorGroundTruthStore(backend=FailingBackend())
        revision_before = store.revision

        with pytest.raises(ValueError, match="Failed to add to vector store"):
            store.add("policy", "refunds in 30 days")

        assert store.revision == revision_before
        assert store.facts == {}
        assert store.version_manifest() == {}

    def test_add_fact_backend_failure_does_not_mutate_keyword_fallback(self) -> None:
        """A backend failure leaves the keyword fallback unchanged."""

        class FailingBackend(VectorBackend):
            def add(
                self, doc_id: str, text: str, metadata: dict[str, object] | None = None
            ) -> None:
                raise RuntimeError("vector service unavailable")

            def query(
                self, text: str, n_results: int = 3, tenant_id: str = ""
            ) -> list[dict[str, object]]:
                return []

            def count(self) -> int:
                return 0

        store = VectorGroundTruthStore(backend=FailingBackend())

        with pytest.raises(ValueError, match="Failed to add to vector store"):
            store.add_fact("policy", "refunds in 30 days")

        assert store.facts == {}
        assert store.version_manifest() == {}

    def test_readding_identical_fact_preserves_version_and_previous_hash(self) -> None:
        """Re-adding the same fact keeps its version and hashes."""
        store = VectorGroundTruthStore()
        store.add("policy", "refunds in 30 days")
        first = store.fact_version_record("policy")

        store.add("policy", "refunds in 30 days")
        second = store.fact_version_record("policy")

        assert first is not None
        assert second is not None
        assert second["version"] == first["version"]
        assert second["previous_hash"] == first["previous_hash"]

    def test_invalid_version_bump_rejected(self) -> None:
        """An unknown version bump is refused."""
        store = VectorGroundTruthStore()
        store.add("policy", "refunds in 30 days")

        with pytest.raises(ValueError, match="kb_version_bump"):
            store.add(
                "policy",
                "refunds in 45 days",
                metadata={"kb_version_bump": "calendar"},
            )

    def test_retract_fact_records_event_and_blocks_retrieval(self) -> None:
        """A retraction is recorded and blocks retrieval."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "refunds in 30 days")

        event = store.retract_fact("policy", reason="source withdrawn")
        context = store.retrieve_context("policy")
        chunks = store.retrieve_context_with_chunks("policy")
        records = store.retraction_records()
        version = store.fact_version_record("policy")

        assert event["event"] == "retracted"
        assert records == [event]
        assert version is not None
        assert version["status"] == "retracted"
        assert context is None
        assert chunks == []

    def test_retraction_is_tenant_scoped(self) -> None:
        """A retraction affects only its tenant."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "tenant a value", tenant_id="tenant_a")
        store.add_fact("policy", "tenant b value", tenant_id="tenant_b")

        store.retract_fact("policy", tenant_id="tenant_a", reason="old source")

        ctx_a = store.retrieve_context("policy", tenant_id="tenant_a")
        ctx_b = store.retrieve_context("policy", tenant_id="tenant_b")
        records_b = store.retraction_records("tenant_b")

        assert ctx_a is None
        assert ctx_b is not None
        assert "tenant b value" in ctx_b
        assert records_b == []

    def test_replace_fact_records_superseded_hash(self) -> None:
        """A replacement records the hash it supersedes."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "refunds in 30 days")
        before = store.fact_version_record("policy")

        event = store.replace_fact(
            "policy",
            "refunds in 45 days",
            reason="policy update",
        )
        after = store.fact_version_record("policy")
        context = store.retrieve_context("policy")

        assert before is not None
        assert after is not None
        assert event["event"] == "replaced"
        assert event["from_hash"] == before["content_hash"]
        assert event["to_hash"] == after["content_hash"]
        assert event["to_version"] == "1.0.1"
        assert context is not None
        assert "45 days" in context
        assert "30 days" not in context

    def test_retract_derived_chunk_blocks_vector_result(self) -> None:
        """Retracting a derived chunk blocks its vector result."""
        store = VectorGroundTruthStore()
        store.ingest(["alpha chunk"])

        store.retract_fact("ingest_0_", reason="source withdrawn")
        context = store.retrieve_context("alpha")
        chunks = store.retrieve_context_with_chunks("alpha")

        assert context is None
        assert chunks == []

    def test_in_memory_backend_delete_removes_requested_documents(self) -> None:
        """Delete removes exactly the requested documents."""
        backend = InMemoryBackend()
        backend.add("doc-a", "alpha beta")
        backend.add("doc-b", "gamma delta")

        removed = backend.delete(["doc-a", "missing"])

        assert removed == 1
        assert backend.count() == 1
        assert backend.query("alpha") == []
        assert backend.query("gamma")[0]["id"] == "doc-b"

    def test_retract_unknown_fact_raises_key_error(self) -> None:
        """Retracting an unknown fact raises ``KeyError``."""
        store = VectorGroundTruthStore()

        with pytest.raises(KeyError, match="cannot retract unknown fact"):
            store.retract_fact("missing")

    def test_replace_unknown_fact_raises_key_error(self) -> None:
        """Replacing an unknown fact raises ``KeyError``."""
        store = VectorGroundTruthStore()

        with pytest.raises(KeyError, match="cannot replace unknown fact"):
            store.replace_fact("missing", "new value")

    @pytest.mark.parametrize("key", ["", "   ", 123])
    def test_retract_and_replace_reject_invalid_keys(self, key: object) -> None:
        """Retract and replace refuse invalid keys."""
        store = VectorGroundTruthStore()
        with pytest.raises(ValueError, match="key"):
            retract_fact: Callable[..., object] = store.retract_fact
            retract_fact(key)
        with pytest.raises(ValueError, match="key"):
            replace_fact: Callable[..., object] = store.replace_fact
            replace_fact(key, "new value")

    @pytest.mark.parametrize("reason", [123, True])
    def test_retract_and_replace_reject_invalid_reasons(self, reason: object) -> None:
        """Retract and replace refuse invalid reasons."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "old value")
        with pytest.raises(ValueError, match="reason"):
            retract_fact: Callable[..., object] = store.retract_fact
            retract_fact("policy", reason=reason)
        with pytest.raises(ValueError, match="reason"):
            replace_fact: Callable[..., object] = store.replace_fact
            replace_fact("policy", "new value", reason=reason)

    def test_empty_kb_snapshot_root_is_deterministic(self) -> None:
        """An empty store has a fixed snapshot root."""
        store = VectorGroundTruthStore()

        root_a = store.kb_snapshot_root()
        root_b = VectorGroundTruthStore().kb_snapshot_root()

        assert root_a == root_b
        assert len(root_a) == 64

    def test_kb_snapshot_root_is_independent_of_insert_order(self) -> None:
        """The snapshot root does not depend on insert order."""
        left = VectorGroundTruthStore()
        right = VectorGroundTruthStore()

        left.add_fact("alpha", "first value")
        left.add_fact("beta", "second value")
        right.add_fact("beta", "second value")
        right.add_fact("alpha", "first value")

        assert left.kb_snapshot_records() == right.kb_snapshot_records()
        assert left.kb_snapshot_root() == right.kb_snapshot_root()

    def test_kb_snapshot_root_changes_for_retraction_and_replacement(self) -> None:
        """Retraction and replacement change the snapshot root."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "refunds in 30 days")
        initial = store.kb_snapshot_root()

        store.replace_fact("policy", "refunds in 45 days", reason="policy update")
        replaced = store.kb_snapshot_root()
        store.retract_fact("policy", reason="source withdrawn")
        retracted = store.kb_snapshot_root()

        assert replaced != initial
        assert retracted != replaced

    def test_kb_snapshot_root_is_tenant_scoped(self) -> None:
        """Each tenant has its own snapshot root."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "tenant a value", tenant_id="tenant_a")
        store.add_fact("policy", "tenant b value", tenant_id="tenant_b")

        root_a = store.kb_snapshot_root("tenant_a")
        root_b = store.kb_snapshot_root("tenant_b")
        records_a = store.kb_snapshot_records("tenant_a")

        assert root_a != root_b
        assert {record["tenant_id"] for record in records_a} == {"tenant_a"}

    def test_kb_snapshot_audit_record_reports_root_and_counts(self) -> None:
        """The audit record reports the root and the counts."""
        store = VectorGroundTruthStore()
        store.add_fact("policy", "refunds in 30 days")
        store.replace_fact("policy", "refunds in 45 days", reason="policy update")

        record = store.kb_snapshot_audit_record()

        assert record["event"] == "kb_snapshot"
        assert record["record_count"] == 1
        assert record["replacement_count"] == 1
        assert record["retraction_count"] == 0
        assert record["conflict_count"] == 0
        assert record["revision"] == store.revision
        assert record["merkle_root"] == store.kb_snapshot_root()

    def test_freshness_status_signals_from_metadata(self) -> None:
        """Freshness signals come from temporal metadata."""
        store = VectorGroundTruthStore()
        store.add_fact(
            "paper-a",
            "trial result changed",
            metadata={
                "external_id": "doi:10.example/paper-a",
                "source_timestamp": "1700000000",
                "updated_timestamp": "1710000000",
                "citation_status": "superseded",
                "status_source": "publisher-feed",
                "status_observed_at": "1720000000",
            },
            tenant_id="lab",
        )

        signals = store.freshness_status_signals("lab")

        assert signals == [
            {
                "source_id": "doi:10.example/paper-a",
                "status": "superseded",
                "status_source": "publisher-feed",
                "published_at": 1700000000.0,
                "updated_at": 1710000000.0,
                "observed_at": 1720000000.0,
            }
        ]

    def test_freshness_status_signal_can_filter_key(self) -> None:
        """Freshness signals can be filtered by key."""
        store = VectorGroundTruthStore()
        store.add_fact(
            "paper-a",
            "old result",
            metadata={"citation_status": "superseded"},
            tenant_id="lab",
        )
        store.add_fact("paper-b", "stable result", tenant_id="lab")

        signals = store.freshness_status_signals("lab", key="paper-a")

        assert len(signals) == 1
        assert signals[0]["source_id"] == "paper-a"

    @pytest.mark.parametrize("key", ["", "   ", 123])
    def test_freshness_status_signals_reject_invalid_filter_keys(
        self, key: object
    ) -> None:
        """An invalid filter key is refused."""
        store = VectorGroundTruthStore()

        with pytest.raises(ValueError, match="key"):
            freshness_status_signals: Callable[..., object] = (
                store.freshness_status_signals
            )
            freshness_status_signals(key=key)

    @pytest.mark.parametrize(
        "metadata_field",
        ["source_timestamp", "updated_timestamp", "status_observed_at"],
    )
    def test_freshness_status_signals_reject_malformed_timestamps(
        self, metadata_field: str
    ) -> None:
        """A malformed timestamp is refused."""
        store = VectorGroundTruthStore()
        metadata = {"citation_status": "active", metadata_field: "not-a-timestamp"}
        store.add_fact("paper-a", "publisher status payload", metadata=metadata)

        with pytest.raises(ValueError, match=metadata_field):
            store.freshness_status_signals()

    def test_freshness_status_signals_ignore_records_without_temporal_metadata(
        self,
    ) -> None:
        """Records without temporal metadata give no signal."""
        store = VectorGroundTruthStore()
        store.add_fact("paper-a", "stable result without citation feed metadata")

        assert store.freshness_status_signals() == []

    def test_conflict_report_for_retracted_fact_key(self) -> None:
        """A retracted fact key yields a conflict report."""
        store = VectorGroundTruthStore()
        store.add_fact("paper-a", "withdrawn result")
        store.retract_fact("paper-a", reason="withdrawn source")

        store.add_fact("paper-a", "new result")
        reports = store.conflict_reports()

        assert len(reports) == 1
        assert reports[0]["conflict_type"] == "retraction_record"
        assert reports[0]["key"] == "paper-a"
        assert reports[0]["existing_key"] == "paper-a"

    def test_conflict_report_for_signed_fact_claim(self) -> None:
        """A signed fact claim yields a conflict report."""
        store = VectorGroundTruthStore()
        store.add_fact(
            "signed-dose",
            "Dose is 5 mg.",
            metadata={
                "claim_id": "dose-claim",
                "signed_fact_id": "signed-1",
                "claim_source": "signed_fact",
            },
        )

        store.add_fact(
            "incoming-dose",
            "Dose is 10 mg.",
            metadata={"claim_id": "dose-claim"},
        )
        report = store.conflict_reports(key="incoming-dose")[0]

        assert report["conflict_type"] == "signed_fact"
        assert report["signed_fact_id"] == "signed-1"
        assert report["claim_id"] == "dose-claim"

    def test_conflict_report_for_passport_claim(self) -> None:
        """A passport claim yields a conflict report."""
        store = VectorGroundTruthStore()
        store.add_fact(
            "passport-scope",
            "Agent may read corpus A.",
            metadata={
                "claim_id": "scope-claim",
                "passport_claim_id": "passport-1",
                "claim_source": "passport_claim",
            },
        )

        store.add_fact(
            "incoming-scope",
            "Agent may write corpus A.",
            metadata={"claim_id": "scope-claim"},
        )
        report = store.conflict_reports(key="incoming-scope")[0]

        assert report["conflict_type"] == "passport_claim"
        assert report["passport_claim_id"] == "passport-1"
        assert report["claim_id"] == "scope-claim"

    def test_conflict_report_for_explicit_relation(self) -> None:
        """An explicit relation yields a conflict report."""
        store = VectorGroundTruthStore()
        store.add_fact("basis", "The permit is active.")

        store.add_fact(
            "incoming",
            "The permit is inactive.",
            metadata={"contradicts": "basis"},
        )
        report = store.conflict_reports(key="incoming")[0]

        assert report["conflict_type"] == "explicit_relation"
        assert report["existing_key"] == "basis"
        assert report["reason"] == "new fact declares a contradiction target"

    def test_conflict_reports_are_tenant_scoped(self) -> None:
        """Conflict reports are kept per tenant."""
        store = VectorGroundTruthStore()
        store.add_fact("paper", "old value", tenant_id="tenant_a")
        store.retract_fact("paper", tenant_id="tenant_a")

        store.add_fact("paper", "new value", tenant_id="tenant_a")
        store.add_fact("paper", "other value", tenant_id="tenant_b")

        assert len(store.conflict_reports("tenant_a")) == 1
        assert store.conflict_reports("tenant_b") == []
        assert store.conflict_reports("tenant_a", key="other-paper") == []

    @pytest.mark.parametrize("key", ["", "   ", 123])
    def test_conflict_reports_reject_invalid_filter_keys(self, key: object) -> None:
        """An invalid filter key is refused."""
        store = VectorGroundTruthStore()

        with pytest.raises(ValueError, match="key"):
            conflict_reports: Callable[..., object] = store.conflict_reports
            conflict_reports(key=key)

    def test_conflict_helpers_ignore_unrelated_refs_and_dedupe_duplicate_reports(
        self,
    ) -> None:
        """Unrelated references are ignored and duplicate reports merged."""
        store = VectorGroundTruthStore()
        store.add_fact("withdrawn-a", "withdrawn result")
        store.retract_fact("withdrawn-a", reason="source withdrawn")
        store.add_fact(
            "signed-dose",
            "Dose is 5 mg.",
            metadata={"claim_id": "dose", "signed_fact_id": "signed-1"},
        )

        store.add_fact("unrelated", "No overlapping protected references.")
        assert store.conflict_reports(key="unrelated") == []

        store.add_fact(
            "unrelated-explicit",
            "Declares contradiction against a source not in this KB.",
            metadata={"contradicts": "external-only"},
        )
        assert store.conflict_reports(key="unrelated-explicit") == []

        first = store._conflict_record(
            key="incoming",
            tenant_id="",
            conflict_type="signed_fact",
            existing={"key": "signed-dose", "claim_id": "dose"},
            incoming={"kb_content_hash": "incoming-hash", "claim_id": "dose"},
            reason="duplicate synthetic input",
        )
        duplicate = dict(first)
        unique = dict(first, reference="signed-1")

        assert store._dedupe_conflicts([first, duplicate, unique]) == [first, unique]

    def test_conflict_type_accepts_claim_source_without_explicit_ids(self) -> None:
        """A claim source without explicit ids still has a conflict type."""
        assert (
            VectorGroundTruthStore._protected_conflict_type(
                {"claim_source": "signed_fact"},
                {},
            )
            == "signed_fact"
        )
        assert (
            VectorGroundTruthStore._protected_conflict_type(
                {},
                {"claim_source": "passport_claim"},
            )
            == "passport_claim"
        )
        assert VectorGroundTruthStore._protected_conflict_type({}, {}) == ""

    def test_metadata_list_accepts_blank_scalar_and_collection_values(self) -> None:
        """Metadata lists accept blank, scalar and collection values."""
        assert VectorGroundTruthStore._metadata_list(None) == set()
        assert VectorGroundTruthStore._metadata_list("") == set()
        assert VectorGroundTruthStore._metadata_list("a, b,,") == {"a", "b"}
        assert VectorGroundTruthStore._metadata_list(["a", " ", 7]) == {"a", "7"}
        assert VectorGroundTruthStore._metadata_list(42) == {"42"}

    def test_merkle_root_duplicates_odd_leaf_and_semver_major_validation(self) -> None:
        """An odd leaf is duplicated in the root, and major bumps are validated."""
        leaves = [b"a" * 32, b"b" * 32, b"c" * 32]
        root = VectorGroundTruthStore._merkle_root_hex(leaves)

        assert len(root) == 64
        assert VectorGroundTruthStore._next_semver("1.2.3", "major") == "2.0.0"
        with pytest.raises(ValueError, match="invalid semantic version"):
            VectorGroundTruthStore._next_semver("1.2", "patch")

    def test_legacy_backend_query_signature_is_supported_for_context_and_chunks(
        self,
    ) -> None:
        """A backend whose query takes no tenant still serves context and chunks."""

        class LegacyBackend:
            def add(
                self, doc_id: str, text: str, metadata: dict[str, object] | None = None
            ) -> None:
                pass

            def query(self, text: str, n_results: int = 3) -> list[dict[str, object]]:
                assert text == "legacy query"
                return [
                    {
                        "id": "legacy-doc",
                        "text": "Legacy backend context",
                        "distance": 0.25,
                        "metadata": {},
                    }
                ]

            def count(self) -> int:
                return 1

        # A legacy backend's query takes no tenant_id; the store adapts to it.
        make_store: Callable[..., VectorGroundTruthStore] = VectorGroundTruthStore
        store = make_store(backend=LegacyBackend(), tenant_id="tenant-a")

        context = store.retrieve_context("legacy query")
        chunks = store.retrieve_context_with_chunks("legacy query")

        assert context == "Legacy backend context"
        assert len(chunks) == 1
        assert chunks[0].text == "Legacy backend context"
        assert chunks[0].distance == pytest.approx(0.25)
        assert chunks[0].source == "vector:legacy-doc"

    def test_query_errors_are_wrapped_for_context_and_chunks(self) -> None:
        """Backend query errors are reported for context and chunks."""

        class BrokenQueryBackend(VectorBackend):
            def add(
                self, doc_id: str, text: str, metadata: dict[str, object] | None = None
            ) -> None:
                pass

            def query(
                self, text: str, n_results: int = 3, tenant_id: str = ""
            ) -> list[dict[str, object]]:
                raise RuntimeError("index offline")

            def count(self) -> int:
                return 0

        store = VectorGroundTruthStore(backend=BrokenQueryBackend())

        with pytest.raises(ValueError, match="Failed to query vector store"):
            store.retrieve_context("policy")
        with pytest.raises(ValueError, match="Failed to query vector store"):
            store.retrieve_context_with_chunks("policy")

    def test_grounded_factory_falls_back_when_dense_backend_is_unavailable(
        self,
    ) -> None:
        """Without a dense backend the grounded factory falls back."""
        with (
            patch(
                "director_ai.core.retrieval.vector_store.store."
                "_build_ann_dense_backend",
                return_value=None,
            ),
            patch(
                "director_ai.core.retrieval.vector_store.store."
                "SentenceTransformerBackend",
                side_effect=RuntimeError("missing sentence-transformers"),
            ),
        ):
            dense_store = VectorGroundTruthStore.grounded(
                use_hybrid=False,
                use_reranker=False,
            )
            hybrid_store = VectorGroundTruthStore.grounded(
                use_hybrid=True,
                rrf_k=12,
                use_reranker=False,
            )

        assert isinstance(dense_store.backend, InMemoryBackend)
        assert isinstance(hybrid_store.backend, HybridBackend)
        assert hybrid_store.backend._rrf_k == 12

    def test_grounded_passes_fusion_method_and_weights(self) -> None:
        """The grounded factory passes the fusion method and weights."""
        with (
            patch(
                "director_ai.core.retrieval.vector_store.store."
                "_build_ann_dense_backend",
                return_value=None,
            ),
            patch(
                "director_ai.core.retrieval.vector_store.store."
                "SentenceTransformerBackend",
                side_effect=RuntimeError("missing sentence-transformers"),
            ),
        ):
            store = VectorGroundTruthStore.grounded(
                use_reranker=False,
                fusion_method="convex",
                sparse_weight=0.25,
                dense_weight=0.75,
            )

        assert isinstance(store.backend, HybridBackend)
        assert store.backend._fusion == "convex"
        assert store.backend._sparse_w == 0.25
        assert store.backend._dense_w == 0.75

    def test_grounded_default_layers_ann_hybrid_and_reranker(self) -> None:
        """By default the grounded store layers ANN, hybrid search and a reranker."""
        stub_dense = _StubDenseBackend()
        with (
            patch(
                "director_ai.core.retrieval.vector_store.store."
                "_build_ann_dense_backend",
                return_value=stub_dense,
            ) as ann_builder,
            patch(
                "director_ai.core.retrieval.vector_store.store.RerankedBackend",
                _RecordingRerankedBackend,
            ),
        ):
            store = VectorGroundTruthStore.grounded()

        ann_builder.assert_called_once_with(
            "BAAI/bge-large-en-v1.5", "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
        )
        reranked = store.backend
        assert isinstance(reranked, _RecordingRerankedBackend)
        assert reranked.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2"
        assert isinstance(reranked.base, HybridBackend)
        assert reranked.base._base is stub_dense

    def test_grounded_reranker_failure_keeps_unreranked_backend(self) -> None:
        """A failing reranker leaves the unreranked backend."""
        stub_dense = _StubDenseBackend()
        with (
            patch(
                "director_ai.core.retrieval.vector_store.store."
                "_build_ann_dense_backend",
                return_value=stub_dense,
            ),
            patch(
                "director_ai.core.retrieval.vector_store.store.RerankedBackend",
                side_effect=ImportError("no cross-encoder stack"),
            ),
        ):
            store = VectorGroundTruthStore.grounded(use_hybrid=False)

        assert store.backend is stub_dense

    def test_grounded_use_ann_false_skips_ann_builder(self) -> None:
        """``use_ann=False`` skips the ANN builder."""
        stub_dense = _StubDenseBackend()
        with (
            patch(
                "director_ai.core.retrieval.vector_store.store."
                "_build_ann_dense_backend",
            ) as ann_builder,
            patch(
                "director_ai.core.retrieval.vector_store.store."
                "SentenceTransformerBackend",
                return_value=stub_dense,
            ),
        ):
            store = VectorGroundTruthStore.grounded(
                use_ann=False,
                use_hybrid=False,
                use_reranker=False,
            )

        ann_builder.assert_not_called()
        assert store.backend is stub_dense

    def test_active_results_keep_backend_rows_without_metadata(self) -> None:
        """Backend rows without metadata are kept."""
        store = VectorGroundTruthStore()
        rows = [{"id": "raw", "text": "raw backend row", "metadata": "not a dict"}]

        assert store._active_results(rows, tenant_id="tenant-a") == rows


def _install_fake_sentence_transformers(
    monkeypatch: pytest.MonkeyPatch, transformer_factory: Callable[..., object]
) -> None:
    module = types.ModuleType("sentence_transformers")
    module.__dict__["SentenceTransformer"] = transformer_factory
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


_REAL_FIND_SPEC = importlib.util.find_spec


def _find_spec_with_fake_faiss(
    name: str, package: str | None = None
) -> importlib.machinery.ModuleSpec | None:
    """Report faiss as installed regardless of the local environment.

    The ANN builder probes ``find_spec("faiss")`` before touching the heavy
    stack; CI does not install the faiss extra, so the probe must be faked
    for the post-probe branches to be exercised everywhere.
    """
    if name == "faiss":
        return importlib.machinery.ModuleSpec("faiss", loader=None)
    return _REAL_FIND_SPEC(name, package)


@pytest.mark.consumer
class TestGroundedAnnDenseBuilder:
    """The optional FAISS dense backend builder."""

    def test_returns_none_when_faiss_is_missing(self) -> None:
        """Without faiss there is no dense backend."""
        with patch("importlib.util.find_spec", return_value=None):
            assert vector_store_module._build_ann_dense_backend("any-model") is None

    def test_returns_none_when_sentence_transformers_is_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without sentence-transformers there is no dense backend."""
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)
        with patch("importlib.util.find_spec", _find_spec_with_fake_faiss):
            assert vector_store_module._build_ann_dense_backend("any-model") is None

    def test_returns_none_when_embedding_model_fails_to_load(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A model that fails to load gives no dense backend."""

        def raising_factory(model_name: str, *, device: str, revision: str) -> NoReturn:
            raise RuntimeError("model download blocked")

        _install_fake_sentence_transformers(monkeypatch, raising_factory)
        with patch("importlib.util.find_spec", _find_spec_with_fake_faiss):
            assert (
                vector_store_module._build_ann_dense_backend("blocked", "a" * 40)
                is None
            )

    def test_builds_faiss_backend_with_model_dimension(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The FAISS backend is built at the model's dimension."""

        class FakeModel:
            def __init__(self, model_name: str, *, device: str, revision: str) -> None:
                self.model_name = model_name
                self.device = device
                assert revision == "b" * 40

            def get_embedding_dimension(self) -> int:
                return 8

            def encode(
                self, text: str, normalize_embeddings: bool = False
            ) -> list[float]:
                assert normalize_embeddings is True
                return [0.5] * 8

        _install_fake_sentence_transformers(monkeypatch, FakeModel)
        embed_fns: list[Callable[[str], list[float]]] = []
        sizes: list[int] = []

        class FakeFAISSBackend(_StubDenseBackend):
            def __init__(
                self, embed_fn: Callable[[str], list[float]], vector_size: int
            ) -> None:
                embed_fns.append(embed_fn)
                sizes.append(vector_size)

        with (
            patch("importlib.util.find_spec", _find_spec_with_fake_faiss),
            patch(
                "director_ai.core.retrieval.vector_store.store.FAISSBackend",
                FakeFAISSBackend,
            ),
        ):
            backend = vector_store_module._build_ann_dense_backend("model-x", "b" * 40)

        assert isinstance(backend, FakeFAISSBackend)
        assert sizes == [8]
        assert embed_fns[0]("probe text") == [0.5] * 8

    def test_probes_dimension_when_model_reports_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A model without a reported dimension is probed."""

        class DimensionlessModel:
            def __init__(self, model_name: str, *, device: str, revision: str) -> None:
                self.model_name = model_name
                self.device = device
                assert revision == "c" * 40

            def get_sentence_embedding_dimension(self) -> int | None:
                return None

            def encode(
                self, text: str, normalize_embeddings: bool = False
            ) -> list[float]:
                return [0.1] * 6

        _install_fake_sentence_transformers(monkeypatch, DimensionlessModel)
        captured = {}

        class FakeFAISSBackend(_StubDenseBackend):
            def __init__(
                self, embed_fn: Callable[[str], list[float]], vector_size: int
            ) -> None:
                captured["vector_size"] = vector_size

        with (
            patch("importlib.util.find_spec", _find_spec_with_fake_faiss),
            patch(
                "director_ai.core.retrieval.vector_store.store.FAISSBackend",
                FakeFAISSBackend,
            ),
        ):
            backend = vector_store_module._build_ann_dense_backend("model-y", "c" * 40)

        assert isinstance(backend, FakeFAISSBackend)
        assert captured["vector_size"] == 6


@pytest.mark.consumer
class TestVectorRegistry:
    """Registering and looking up vector backends."""

    def test_register_and_get(self) -> None:
        """A registered backend can be looked up."""

        class _TestBackend(VectorBackend):
            def add(
                self, doc_id: str, text: str, metadata: dict[str, object] | None = None
            ) -> None:
                pass

            def query(
                self, text: str, n_results: int = 3, tenant_id: str = ""
            ) -> list[dict[str, object]]:
                return []

            def count(self) -> int:
                return 0

        register_vector_backend("_test_dummy", _TestBackend)
        assert get_vector_backend("_test_dummy") is _TestBackend
        _VECTOR_REGISTRY.pop("_test_dummy", None)

    def test_list_includes_memory(self) -> None:
        """The registry lists the in-memory backend."""
        backends = list_vector_backends()
        assert "memory" in backends
        assert backends["memory"] is InMemoryBackend

    def test_get_unknown_raises_key_error(self) -> None:
        """An unknown backend name raises ``KeyError``."""
        with pytest.raises(KeyError, match="Unknown vector backend"):
            get_vector_backend("__nonexistent__")

    def test_register_non_subclass_raises_type_error(self) -> None:
        """Registering a non-backend raises ``TypeError``."""
        with pytest.raises(TypeError, match="VectorBackend subclass"):
            register: Callable[..., object] = register_vector_backend
            register("bad", str)

    @pytest.mark.parametrize("name", ["", "   ", 123])
    def test_register_rejects_invalid_names(self, name: object) -> None:
        """Registering under an invalid name is refused."""
        with pytest.raises(ValueError, match="backend name"):
            register: Callable[..., object] = register_vector_backend
            register(name, InMemoryBackend)

    @pytest.mark.parametrize("name", ["", "   ", 123])
    def test_get_rejects_invalid_names(self, name: object) -> None:
        """Looking up an invalid name is refused."""
        with pytest.raises(ValueError, match="backend name"):
            get: Callable[..., object] = get_vector_backend
            get(name)


@pytest.mark.enterprise
class TestTenantVectorIsolation:
    """Vector stores routed per tenant."""

    def test_two_tenants_no_data_leak(self) -> None:
        """Two tenants never see each other's facts."""
        from director_ai.core.tenant import TenantRouter

        router = TenantRouter()
        store_a = router.get_vector_store("tenant_a")
        store_b = router.get_vector_store("tenant_b")
        store_a.add_fact("secret", "Tenant A secret data")
        store_b.add_fact("secret", "Tenant B secret data")

        ctx_a = store_a.retrieve_context("secret")
        ctx_b = store_b.retrieve_context("secret")
        assert ctx_a is not None and ctx_b is not None
        assert "Tenant A" in ctx_a
        assert "Tenant B" in ctx_b
        assert "Tenant B" not in ctx_a
        assert "Tenant A" not in ctx_b

    def test_tenant_id_propagated(self) -> None:
        """The router gives each store its tenant id."""
        from director_ai.core.tenant import TenantRouter

        router = TenantRouter()
        store = router.get_vector_store("t1")
        assert store.tenant_id == "t1"

    def test_unknown_backend_type_raises(self) -> None:
        """An unknown backend type is refused."""
        from director_ai.core.tenant import TenantRouter

        router = TenantRouter()
        with pytest.raises(ValueError, match="Unknown vector backend_type"):
            router.get_vector_store("t1", backend_type="invalid")

    def test_vector_store_cache_hit(self) -> None:
        """The router reuses a tenant's store."""
        from director_ai.core.tenant import TenantRouter

        router = TenantRouter()
        store_1 = router.get_vector_store("t1")
        store_2 = router.get_vector_store("t1")
        assert store_1 is store_2

    def test_chroma_backend_dispatch(self) -> None:
        """The chroma backend type builds a Chroma backend."""
        from unittest.mock import MagicMock, patch

        from director_ai.core.tenant import TenantRouter

        mock_chroma = MagicMock()
        with patch(
            "director_ai.core.retrieval.vector_store.ChromaBackend", mock_chroma
        ):
            router = TenantRouter()
            router.get_vector_store("t1", backend_type="chroma")
            mock_chroma.assert_called_once()
            call_kwargs = mock_chroma.call_args[1]
            assert call_kwargs["collection_name"] == "director_ai_t1"

    def test_pinecone_backend_dispatch(self) -> None:
        """The pinecone backend type builds a Pinecone backend."""
        from unittest.mock import MagicMock, patch

        from director_ai.core.tenant import TenantRouter

        mock_pinecone = MagicMock()
        with patch(
            "director_ai.core.retrieval.vector_store.PineconeBackend",
            mock_pinecone,
        ):
            router = TenantRouter()
            router.get_vector_store("t1", backend_type="pinecone")
            mock_pinecone.assert_called_once()
            assert mock_pinecone.call_args[1]["namespace"] == "t1"

    def test_qdrant_backend_dispatch(self) -> None:
        """The qdrant backend type builds a Qdrant backend."""
        from unittest.mock import MagicMock, patch

        from director_ai.core.tenant import TenantRouter

        mock_qdrant = MagicMock()
        with patch(
            "director_ai.core.retrieval.vector_store.QdrantBackend",
            mock_qdrant,
        ):
            router = TenantRouter()
            router.get_vector_store("t1", backend_type="qdrant")
            mock_qdrant.assert_called_once()
            call_kwargs = mock_qdrant.call_args[1]
            assert call_kwargs["collection_name"] == "director_facts_t1"


class TestKernelAbsentSimilarityFallback:
    """InMemoryBackend.query must use pure Python when the accelerator is absent.

    When ``backfire_kernel`` fails to import, ``base.py`` sets
    ``_RUST_VECTOR_BASE = False`` and ``rust_word_overlap = None`` so the
    similarity loop takes its pure-Python branch directly, instead of calling the
    None binding and catching a TypeError once per document.
    """

    def test_query_ranks_without_accelerator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without the accelerator the query still ranks by overlap."""
        import director_ai.core.retrieval.vector_store.base as base

        monkeypatch.setattr(base, "_RUST_VECTOR_BASE", False)
        monkeypatch.setattr(base, "rust_word_overlap", None)

        backend = InMemoryBackend()
        backend.add("d1", "the quick brown fox")
        backend.add("d2", "completely unrelated content")

        results = backend.query("quick brown fox", n_results=2)

        assert results, "fallback must return ranked documents, not raise"
        assert results[0]["id"] == "d1"
