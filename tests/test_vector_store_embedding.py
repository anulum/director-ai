# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — embedding vector backend tests
"""The sentence-transformer and Chroma vector backends, against fake libraries."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from director_ai.core.retrieval.vector_store.embedding import (
    ChromaBackend,
    SentenceTransformerBackend,
    _DirectorChromaEmbeddingAdapter,
    _normalise_chroma_embedding_function,
)


def _install_sentence_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install a fake ``sentence_transformers`` whose model embeds by keyword."""
    module = types.ModuleType("sentence_transformers")

    class FakeSentenceTransformer:
        """A model with the real ``encode(text, normalize_embeddings=False)``."""

        def __init__(
            self, model_name: str, *, device: str, revision: str | None
        ) -> None:
            self.model_name = model_name
            self.device = device
            assert revision is None

        def encode(self, text: str, normalize_embeddings: bool = False) -> list[float]:
            """Return a unit vector chosen by a keyword of the text."""
            assert normalize_embeddings is True
            if "opposite" in text:
                return [-1.0, 0.0]
            if "vertical" in text:
                return [0.0, 1.0]
            return [1.0, 0.0]

    module.__dict__["SentenceTransformer"] = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_sentence_transformer_backend_requires_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without sentence-transformers the backend raises an actionable ImportError."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    with pytest.raises(ImportError, match="sentence-transformers"):
        SentenceTransformerBackend()


def test_sentence_transformer_backend_add_query_count_and_delete(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Documents are added, queried per tenant, counted and deleted by id list."""
    _install_sentence_transformer(monkeypatch)
    backend = SentenceTransformerBackend(str(tmp_path))

    assert backend.query("anything") == []
    backend.add("doc-a", "alpha policy", {"tenant_id": "tenant-a"})
    backend.add("doc-b", "vertical policy", {"tenant_id": "tenant-b"})
    backend.add("doc-c", "opposite policy", {"tenant_id": "tenant-a"})

    assert backend.count() == 3
    tenant_results = backend.query("alpha question", n_results=3, tenant_id="tenant-a")
    assert [row["id"] for row in tenant_results] == ["doc-a"]
    assert backend.query("alpha question", tenant_id="missing") == []
    assert [
        row["id"] for row in backend.query("opposite question", tenant_id="tenant-a")
    ] == ["doc-c"]

    delete: Callable[..., object] = backend.delete
    with pytest.raises(ValueError, match="doc_ids must be a list"):
        delete("doc-a")
    with pytest.raises(ValueError, match="non-empty strings"):
        backend.delete(["doc-a", " "])
    assert backend.delete([]) == 0
    assert backend.delete(["doc-a", "missing"]) == 1
    assert backend.count() == 2


def test_sentence_transformer_backend_accepts_injected_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An injected embedding model is used without the optional dependency."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)

    class InjectedModel:
        """An injected model with the real ``encode`` signature."""

        def encode(self, text: str, normalize_embeddings: bool = False) -> list[float]:
            """Return a vertical or horizontal unit vector."""
            assert normalize_embeddings is True
            return [0.0, 1.0] if "vertical" in text else [1.0, 0.0]

    backend = SentenceTransformerBackend(model=InjectedModel())

    backend.add("doc-a", "alpha policy")
    backend.add("doc-b", "vertical policy")
    assert [row["id"] for row in backend.query("alpha question")] == ["doc-a"]


def test_sentence_transformer_backend_rejects_model_without_encode() -> None:
    """A model whose ``encode`` is not callable is refused."""

    class NotAModel:
        """An object whose ``encode`` is a plain attribute."""

        encode = "not callable"

    build: Callable[..., SentenceTransformerBackend] = SentenceTransformerBackend
    with pytest.raises(ValueError, match="callable encode method"):
        build(model=NotAModel())


class _FakeCollection:
    """A Chroma collection that records what it is given."""

    def __init__(self) -> None:
        self.added: list[dict[str, object]] = []
        self.deleted: list[list[str]] = []
        self.query_result: dict[str, object] = {}
        self._count = 0

    def add(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, object]],
    ) -> None:
        """Record an added batch."""
        self.added.append({"ids": ids, "documents": documents, "metadatas": metadatas})
        self._count += len(ids)

    def query(
        self,
        *,
        query_texts: list[str],
        n_results: int,
        where: dict[str, object] | None,
    ) -> dict[str, object]:
        """Return the prepared query result."""
        return self.query_result

    def count(self) -> int:
        """Return the number of stored documents."""
        return self._count

    def delete(self, *, ids: list[str]) -> None:
        """Record a deleted batch."""
        self.deleted.append(ids)
        self._count = max(self._count - len(ids), 0)


class _FakeChromaClient:
    """A Chroma client with one recorded collection."""

    def __init__(self) -> None:
        self.collection = _FakeCollection()
        self.create_kwargs: dict[str, object] = {}

    def get_or_create_collection(self, **kwargs: object) -> _FakeCollection:
        """Record the collection arguments and return the collection."""
        self.create_kwargs = kwargs
        return self.collection


class _FakeEmbeddingFunction:
    """Chroma's sentence-transformer embedding function, by model name."""

    def __init__(self, *, model_name: str) -> None:
        self.model_name = model_name


@dataclass
class _ChromaCalls:
    """What the fake ``chromadb`` module was asked to build."""

    client: _FakeChromaClient | None = None
    persistent_path: str | None = None

    @property
    def last_client(self) -> _FakeChromaClient:
        """Return the client built last; a test reads it only after a build."""
        assert self.client is not None
        return self.client


def _install_chroma(
    monkeypatch: pytest.MonkeyPatch,
    *,
    include_embedding_function: bool = True,
) -> _ChromaCalls:
    """Install a fake ``chromadb`` and return the record of what it built."""
    calls = _ChromaCalls()
    chromadb = types.ModuleType("chromadb")

    def client_factory() -> _FakeChromaClient:
        calls.client = _FakeChromaClient()
        return calls.client

    def persistent_factory(*, path: str) -> _FakeChromaClient:
        calls.persistent_path = path
        calls.client = _FakeChromaClient()
        return calls.client

    chromadb.__dict__["Client"] = client_factory
    chromadb.__dict__["PersistentClient"] = persistent_factory
    monkeypatch.setitem(sys.modules, "chromadb", chromadb)

    if include_embedding_function:
        utils = types.ModuleType("chromadb.utils")
        embedding_functions = types.ModuleType("chromadb.utils.embedding_functions")

        embedding_functions.__dict__["SentenceTransformerEmbeddingFunction"] = (
            _FakeEmbeddingFunction
        )
        monkeypatch.setitem(sys.modules, "chromadb.utils", utils)
        monkeypatch.setitem(
            sys.modules,
            "chromadb.utils.embedding_functions",
            embedding_functions,
        )
    else:
        monkeypatch.delitem(sys.modules, "chromadb.utils", raising=False)
        monkeypatch.delitem(
            sys.modules, "chromadb.utils.embedding_functions", raising=False
        )

    return calls


def test_chroma_backend_requires_optional_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without chromadb the backend raises an actionable ImportError."""
    monkeypatch.setitem(sys.modules, "chromadb", None)

    with pytest.raises(ImportError, match="ChromaDB backend"):
        ChromaBackend()


def test_chroma_backend_add_query_count_delete_and_embedding_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A persistent Chroma backend adds, queries, counts and deletes with its embedder."""
    calls = _install_chroma(monkeypatch)

    backend = ChromaBackend(
        collection_name="tenant_facts",
        persist_directory="/tmp/chroma",
        embedding_model="local-embedder",
    )
    client = calls.last_client
    collection = client.collection

    assert calls.persistent_path == "/tmp/chroma"
    assert collection.count() == 0
    assert backend.query("policy") == []

    backend.add("doc-a", "alpha", {"tenant_id": "tenant-a"})
    collection.query_result = {
        "documents": [["alpha"]],
        "metadatas": [[{"tenant_id": "tenant-a"}]],
        "ids": [["doc-a"]],
        "distances": [[0.2]],
    }

    results = backend.query("policy", n_results=5, tenant_id="tenant-a")

    assert collection.added == [
        {
            "ids": ["doc-a"],
            "documents": ["alpha"],
            "metadatas": [{"tenant_id": "tenant-a"}],
        }
    ]
    assert client.create_kwargs["name"] == "tenant_facts"
    function = client.create_kwargs["embedding_function"]
    assert isinstance(function, _FakeEmbeddingFunction)
    assert function.model_name == "local-embedder"
    assert results == [
        {
            "id": "doc-a",
            "text": "alpha",
            "metadata": {"tenant_id": "tenant-a"},
            "distance": 0.2,
        }
    ]
    assert backend.count() == 1
    assert backend.delete(["doc-a"]) == 1
    assert collection.deleted == [["doc-a"]]


def test_chroma_backend_defaults_and_delete_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defaults need no embedding function; deletion takes only non-empty id lists."""
    calls = _install_chroma(monkeypatch, include_embedding_function=False)
    default_backend = ChromaBackend()
    default_collection = calls.last_client.collection
    assert "embedding_function" not in calls.last_client.create_kwargs
    assert default_backend.count() == 0
    assert default_collection.count() == 0

    backend = ChromaBackend(embedding_model="missing-extra")
    collection = calls.last_client.collection
    collection._count = 2
    collection.query_result = {"documents": [["alpha"]]}

    assert backend.query("policy") == [
        {"id": "doc_0", "text": "alpha", "metadata": {}, "distance": 0.0}
    ]
    delete: Callable[..., object] = backend.delete
    with pytest.raises(ValueError, match="doc_ids must be a list"):
        delete("doc-a")
    with pytest.raises(ValueError, match="non-empty strings"):
        backend.delete([""])
    assert backend.delete([]) == 0


def _local_embedder(input: list[str]) -> list[list[float]]:
    """Embed each text as its length on the first axis."""
    return [[float(len(text)), 0.0] for text in input]


def test_chroma_embedding_adapter_wraps_local_callable() -> None:
    """The adapter wraps a local embedder as a full Chroma embedding function."""
    adapter = _DirectorChromaEmbeddingAdapter(_local_embedder)

    assert adapter(["ab", "c"]) == [[2.0, 0.0], [1.0, 0.0]]
    assert adapter.embed_query(["abc"]) == [[3.0, 0.0]]
    assert adapter.name() == "director-ai-local-embedding"
    assert adapter.default_space() == "l2"
    assert adapter.supported_spaces() == ["cosine", "l2", "ip"]
    assert adapter.get_config() == {"provider": "director-ai-local-embedding"}
    assert adapter.is_legacy() is False


def test_chroma_embedding_adapter_rejects_config_deserialisation() -> None:
    """The adapter cannot be rebuilt from a stored config."""
    with pytest.raises(ValueError, match="must be provided at runtime"):
        _DirectorChromaEmbeddingAdapter.build_from_config(
            {"provider": "director-ai-local-embedding"},
        )


def test_normalise_chroma_embedding_function_passes_through_full_providers() -> None:
    """A full embedding provider is passed through unchanged."""
    adapter = _DirectorChromaEmbeddingAdapter(_local_embedder)

    assert _normalise_chroma_embedding_function(adapter) is adapter


def test_normalise_chroma_embedding_function_wraps_plain_callables() -> None:
    """A plain callable is wrapped in the adapter."""
    normalised = _normalise_chroma_embedding_function(_local_embedder)

    assert isinstance(normalised, _DirectorChromaEmbeddingAdapter)
    assert normalised(["xy"]) == [[2.0, 0.0]]


def test_chroma_backend_rejects_model_and_function_together(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An embedding model name and an embedding function are mutually exclusive."""
    _install_chroma(monkeypatch)

    with pytest.raises(ValueError, match="mutually exclusive"):
        ChromaBackend(
            embedding_model="local-embedder",
            embedding_function=_local_embedder,
        )


def test_chroma_backend_normalises_injected_embedding_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An injected plain embedder reaches Chroma wrapped in the adapter."""
    calls = _install_chroma(monkeypatch)

    ChromaBackend(embedding_function=_local_embedder)

    injected = calls.last_client.create_kwargs["embedding_function"]
    assert isinstance(injected, _DirectorChromaEmbeddingAdapter)
    assert injected(["ab"]) == [[2.0, 0.0]]
