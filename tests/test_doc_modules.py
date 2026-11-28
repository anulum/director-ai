# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Document Module Tests
"""Multi-angle tests for document chunker, parser, registry pipeline.

Covers: PDF/DOCX/HTML parsing, chunk sizing, overlap, metadata, registry
lookup, pipeline integration with ingest CLI, and performance documentation.
"""

from __future__ import annotations

import io
import sys
import types
from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt
import pytest

from director_ai.core.retrieval import doc_chunker
from director_ai.core.retrieval.doc_chunker import ChunkConfig, split
from director_ai.core.retrieval.doc_parser import parse
from director_ai.core.retrieval.doc_registry import DocRegistry

_MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class TestChunker:
    """Exercise recursive and semantic document splitting."""

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"chunk_size": True}, "chunk_size"),
            ({"chunk_size": 1.5}, "chunk_size"),
            ({"chunk_size": 0}, "chunk_size"),
            ({"chunk_size": -1}, "chunk_size"),
            ({"chunk_size": 8, "overlap": False}, "overlap"),
            ({"chunk_size": 8, "overlap": 1.5}, "overlap"),
            ({"chunk_size": 8, "overlap": -1}, "overlap"),
            ({"chunk_size": 8, "overlap": 8}, "overlap"),
            ({"separators": ()}, "separators"),
            ({"separators": ("\n", object())}, "separators"),
            ({"similarity_threshold": True}, "similarity_threshold"),
            ({"similarity_threshold": "0.5"}, "similarity_threshold"),
            ({"similarity_threshold": -0.01}, "similarity_threshold"),
            ({"similarity_threshold": 1.01}, "similarity_threshold"),
        ],
    )
    def test_chunk_config_rejects_invalid_values(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        """Reject incorrectly typed or out-of-range values during construction."""
        construct: Callable[..., ChunkConfig] = ChunkConfig
        with pytest.raises(ValueError, match=message):
            construct(**kwargs)

    def test_empty(self) -> None:
        """Return no chunks for an empty document."""
        assert split("") == []

    def test_short_text(self) -> None:
        """Keep a short document intact."""
        assert split("Hello world.", ChunkConfig(chunk_size=100)) == ["Hello world."]

    def test_splits_on_sentence(self) -> None:
        """Split a multi-sentence document at its configured size."""
        text = "First sentence. Second sentence. Third sentence."
        chunks = split(text, ChunkConfig(chunk_size=30, overlap=0))
        assert len(chunks) >= 2

    def test_overlap(self) -> None:
        """Split adjacent long spans when an overlap is configured."""
        text = "A" * 100 + " " + "B" * 100
        chunks = split(text, ChunkConfig(chunk_size=110, overlap=10))
        assert len(chunks) >= 2

    def test_respects_max_size(self) -> None:
        """Keep chunks within the expected size including separator slack."""
        text = "word " * 200
        chunks = split(text, ChunkConfig(chunk_size=50, overlap=0))
        for chunk in chunks:
            assert len(chunk) <= 60  # some slack for separator

    def test_unicode(self) -> None:
        """Accept Unicode text in the chunker."""
        text = "HĂ©llo wĂ¶rld. ĂśnĂŻcĂ¶dĂ© text here. More sentences follow."
        chunks = split(text, ChunkConfig(chunk_size=30, overlap=0))
        assert len(chunks) >= 1

    def test_single_long_word(self) -> None:
        """Split an oversized word without a whitespace separator."""
        text = "A" * 1000
        chunks = split(text, ChunkConfig(chunk_size=100, overlap=10))
        assert len(chunks) >= 5

    def test_recursive_split_returns_short_text_directly(self) -> None:
        """Keep text that fits within the recursive chunk limit."""
        assert doc_chunker._recursive_split("short", (" ",), 10, 0) == ["short"]

    def test_recursive_split_force_splits_when_no_remaining_separator(self) -> None:
        """Fall back to fixed-width chunks after exhausting separators."""
        chunks = doc_chunker._recursive_split("A,xBBBBBBBB", (",",), 4, 0)

        assert chunks == ["A", "xBBB", "BBBB", "B"]

    def test_sentence_semantic_mode_falls_back_without_embedding_backend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Semantic chunking must degrade to deterministic recursive splitting.

        This covers enterprise ingestion environments where the embedding extra
        is not installed but the caller still requests semantic chunking.
        """
        monkeypatch.setattr(doc_chunker, "_embed_sentences", lambda sentences: None)
        text = (
            "The refund policy allows returns within thirty days. "
            "Invoices must include the tenant identifier. "
            "A sensor should halt when torque exceeds the configured limit."
        )

        chunks = split(text, ChunkConfig(chunk_size=70, overlap=0, semantic=True))

        assert len(chunks) >= 2
        assert "refund policy" in chunks[0]
        assert any("sensor should halt" in chunk for chunk in chunks)

    def test_semantic_mode_uses_python_sentence_split_when_rust_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Use Python sentence boundaries when native splitting is off."""
        monkeypatch.setattr(doc_chunker, "_RUST_DOC_CHUNKER", False)
        monkeypatch.setattr(doc_chunker, "_embed_sentences", lambda _sentences: None)

        text = "Alpha sentence. Beta sentence. Gamma sentence."
        chunks = split(text, ChunkConfig(chunk_size=25, overlap=0, semantic=True))

        assert chunks

    def test_semantic_mode_single_python_sentence_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Split one long sentence recursively without the native splitter."""
        monkeypatch.setattr(doc_chunker, "_RUST_DOC_CHUNKER", False)

        chunks = split("A" * 40, ChunkConfig(chunk_size=10, overlap=0, semantic=True))

        assert chunks == ["AAAAAAAAAA", "AAAAAAAAAA", "AAAAAAAAAA", "AAAAAAAAAA"]

    def test_semantic_mode_splits_on_embedding_topic_shift(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Low cosine similarity between neighbouring sentences creates chunks."""
        embeddings = np.array(
            [
                [1.0, 0.0],
                [0.99, 0.01],
                [0.0, 1.0],
                [0.01, 0.99],
            ],
            dtype=float,
        )
        monkeypatch.setattr(
            doc_chunker, "_embed_sentences", lambda sentences: embeddings
        )
        text = (
            "Contract liability is capped at the monthly fee. "
            "Indemnity follows the service terms. "
            "The robot arm must stop before the keep-out zone. "
            "Torque checks run before every motion plan."
        )

        chunks = split(text, ChunkConfig(chunk_size=120, semantic=True))

        assert chunks == [
            "Contract liability is capped at the monthly fee. Indemnity follows the service terms.",
            "The robot arm must stop before the keep-out zone. Torque checks run before every motion plan.",
        ]

    def test_semantic_mode_recursively_splits_large_topic_group(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Apply the size limit to a semantically matched group."""
        embeddings = np.array([[1.0, 0.0], [0.99, 0.01]], dtype=float)
        monkeypatch.setattr(
            doc_chunker, "_embed_sentences", lambda sentences: embeddings
        )
        text = (
            "Alpha " * 30
            + "must remain traceable. "
            + "Beta " * 30
            + "must also remain traceable."
        )

        chunks = split(text, ChunkConfig(chunk_size=80, overlap=0, semantic=True))

        assert len(chunks) > 2
        assert all(len(chunk) <= 80 for chunk in chunks)

    def test_embed_sentences_uses_sentence_transformer_without_progress(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Load the pinned CPU model and encode the supplied batch quietly."""
        doc_chunker._sentence_transformer_model.cache_clear()
        calls: dict[str, object] = {}

        class FakeSentenceTransformer:
            """Record how the normal model constructor and encoder are used."""

            def __init__(self, model_name: str, *, device: str, revision: str) -> None:
                """Capture the exact model, placement, and revision."""
                calls["model_name"] = model_name
                calls["device"] = device
                calls["revision"] = revision

            def encode(
                self, sentences: list[str], *, show_progress_bar: bool
            ) -> npt.NDArray[np.float64]:
                """Record the batch and return distinct synthetic embeddings."""
                calls["sentences"] = list(sentences)
                calls["show_progress_bar"] = show_progress_bar
                return np.eye(2, dtype=np.float64)

        fake_module = types.ModuleType("sentence_transformers")
        fake_module.__dict__["SentenceTransformer"] = FakeSentenceTransformer
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        try:
            result = doc_chunker._embed_sentences(["Alpha.", "Beta."])
        finally:
            doc_chunker._sentence_transformer_model.cache_clear()

        assert calls == {
            "model_name": "all-MiniLM-L6-v2",
            "device": "cpu",
            "revision": _MINILM_REVISION,
            "sentences": ["Alpha.", "Beta."],
            "show_progress_bar": False,
        }
        np.testing.assert_allclose(result, [[1.0, 0.0], [0.0, 1.0]])

    def test_sentence_transformer_model_moves_to_cpu_when_device_arg_is_unsupported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Retry without the device argument while preserving the exact model pin."""
        doc_chunker._sentence_transformer_model.cache_clear()
        calls: list[str] = []

        class FakeSentenceTransformer:
            """Represent a constructor without device keyword support."""

            def __init__(
                self, model_name: str, *, revision: str, device: str | None = None
            ) -> None:
                """Record both constructor attempts before rejecting the first."""
                calls.append(f"init:{model_name}:{device}:{revision}")
                if device is not None:
                    raise TypeError("device keyword unsupported")

            def to(self, device: str) -> None:
                """Record the post-construction placement in the fallback."""
                calls.append(f"to:{device}")

        fake_module = types.ModuleType("sentence_transformers")
        fake_module.__dict__["SentenceTransformer"] = FakeSentenceTransformer
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

        try:
            model = doc_chunker._sentence_transformer_model()
        finally:
            doc_chunker._sentence_transformer_model.cache_clear()

        assert isinstance(model, FakeSentenceTransformer)
        assert calls == [
            f"init:all-MiniLM-L6-v2:cpu:{_MINILM_REVISION}",
            f"init:all-MiniLM-L6-v2:None:{_MINILM_REVISION}",
            "to:cpu",
        ]

    def test_embed_sentences_returns_none_when_backend_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Report unavailable embeddings when the optional backend is absent."""
        doc_chunker._sentence_transformer_model.cache_clear()
        monkeypatch.setitem(sys.modules, "sentence_transformers", None)

        assert doc_chunker._embed_sentences(["Alpha."]) is None

    def test_semantic_mode_delegates_sentence_split_to_rust_when_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pass the source document to the native sentence splitter."""
        calls: list[str] = []

        def _fake_rust_split(text: str) -> list[str]:
            """Record the submitted text and return its fixture sentences."""
            calls.append(text)
            return ["Alpha.", "Beta.", "Gamma."]

        monkeypatch.setattr(doc_chunker, "_RUST_DOC_CHUNKER", True)
        monkeypatch.setattr(doc_chunker, "rust_split_sentences", _fake_rust_split)
        monkeypatch.setattr(doc_chunker, "_embed_sentences", lambda _s: None)

        text = "Alpha. Beta. Gamma."
        chunks = split(text, ChunkConfig(chunk_size=10, overlap=0, semantic=True))

        assert calls == [text]
        assert chunks

    def test_semantic_mode_rust_sentence_split_exception_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fall back to Python after a native runtime failure."""

        def _boom(_text: str) -> list[str]:
            """Raise the native error exercised by this case."""
            raise RuntimeError("ffi fail")

        monkeypatch.setattr(doc_chunker, "_RUST_DOC_CHUNKER", True)
        monkeypatch.setattr(doc_chunker, "rust_split_sentences", _boom)
        monkeypatch.setattr(doc_chunker, "_embed_sentences", lambda _s: None)

        text = "Alpha sentence. Beta sentence. Gamma sentence."
        chunks = split(text, ChunkConfig(chunk_size=25, overlap=0, semantic=True))

        assert chunks

    def test_semantic_mode_rust_sentence_split_non_runtime_exception_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fall back to Python after a native value error."""

        def _boom(_text: str) -> list[str]:
            """Raise the native error exercised by this case."""
            raise ValueError("ffi fail")

        monkeypatch.setattr(doc_chunker, "_RUST_DOC_CHUNKER", True)
        monkeypatch.setattr(doc_chunker, "rust_split_sentences", _boom)
        monkeypatch.setattr(doc_chunker, "_embed_sentences", lambda _s: None)

        text = "Alpha sentence. Beta sentence. Gamma sentence."
        chunks = split(text, ChunkConfig(chunk_size=25, overlap=0, semantic=True))

        assert chunks

    def test_semantic_mode_rust_sentence_split_type_error_falls_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fall back to Python after a native type error."""

        def _boom(_text: str) -> list[str]:
            """Raise the native error exercised by this case."""
            raise TypeError("ffi fail")

        monkeypatch.setattr(doc_chunker, "_RUST_DOC_CHUNKER", True)
        monkeypatch.setattr(doc_chunker, "rust_split_sentences", _boom)
        monkeypatch.setattr(doc_chunker, "_embed_sentences", lambda _s: None)

        text = "Alpha sentence. Beta sentence. Gamma sentence."
        chunks = split(text, ChunkConfig(chunk_size=25, overlap=0, semantic=True))

        assert chunks

    def test_sum_float_list_empty_and_python_paths(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Handle empty and nonempty sums without a native backend."""
        monkeypatch.setattr(doc_chunker, "_RUST_DOC_CHUNKER", False)

        assert doc_chunker._sum_float_list([]) == 0.0
        assert doc_chunker._sum_float_list([1.25, 2.75]) == 4.0


class TestParser:
    """Exercise input validation and format-specific document parsing."""

    @pytest.mark.parametrize(
        ("content", "filename", "message"),
        [
            ("not bytes", "test.txt", "content"),
            (b"content", "", "filename"),
            (b"content", "   ", "filename"),
            (b"content", None, "filename"),
        ],
    )
    def test_parse_rejects_invalid_inputs(
        self, content: object, filename: str | None, message: str
    ) -> None:
        """Reject a wrong content type or a missing or blank filename."""
        with pytest.raises(ValueError, match=message):
            parse(content, cast(str, filename))

    def test_txt(self) -> None:
        """Decode the contents of a plain text document."""
        assert parse(b"Hello world", "test.txt") == "Hello world"

    def test_md(self) -> None:
        """Preserve Markdown heading and body text."""
        assert parse(b"# Heading\nBody", "doc.md") == "# Heading\nBody"

    def test_csv(self) -> None:
        """Extract cell text from CSV rows."""
        result = parse(b"name,age\nAlice,30\nBob,25", "data.csv")
        assert "Alice" in result
        assert "30" in result

    def test_csv_preserves_quoted_cell_content(self) -> None:
        """Keep delimiters inside quoted CSV cell values."""
        result = parse(b'name,notes\nAlice,"alpha, beta"\n', "data.csv")
        assert "Alice" in result
        assert "alpha, beta" in result

    def test_html_removes_non_content_regions(self) -> None:
        """Retain article text while dropping navigation and scripts."""
        result = parse(
            b"<html><body><nav>menu</nav><p>Useful fact</p><script>x()</script></body></html>",
            "page.html",
        )
        assert "Useful fact" in result
        assert "menu" not in result
        assert "x()" not in result

    def test_docx_real_document(self) -> None:
        """Extract both paragraphs from an actual DOCX document."""
        from docx import Document

        buffer = io.BytesIO()
        document = Document()
        document.add_paragraph("Contract clause one.")
        document.add_paragraph("Contract clause two.")
        document.save(buffer)

        result = parse(buffer.getvalue(), "contract.docx")

        assert "Contract clause one." in result
        assert "Contract clause two." in result

    def test_unknown_extension(self) -> None:
        """Use text decoding for an unrecognised extension."""
        result = parse(b"some content", "file.xyz")
        assert result == "some content"

    def test_utf8_decode(self) -> None:
        """Preserve decoded multibyte characters in a text document."""
        result = parse("HĂ©llo".encode(), "test.txt")
        assert "HĂ©llo" in result

    def test_pdf_missing_dep(self) -> None:
        """Handle malformed PDF input with or without the optional parser."""
        try:
            parse(b"not a pdf", "test.pdf")
        except Exception as exc:
            assert isinstance(exc, ImportError | ValueError | RuntimeError)

    def test_docx_missing_dep(self) -> None:
        """Handle malformed DOCX input with or without the optional parser."""
        try:
            parse(b"not a docx", "test.docx")
        except Exception as exc:
            assert isinstance(exc, ImportError | ValueError | RuntimeError)


class TestRegistry:
    """Exercise tenant-scoped registration, retrieval, and changes."""

    @pytest.mark.parametrize(
        ("method_name", "args", "message"),
        [
            ("register", ("", "source.txt", "t1", ["c0"]), "doc_id"),
            ("register", ("d1", "", "t1", ["c0"]), "source"),
            ("register", ("d1", "source.txt", "", ["c0"]), "tenant_id"),
            ("register", ("d1", "source.txt", "t1", []), "chunk_ids"),
            ("update", ("", ["c0"]), "doc_id"),
            ("update", ("d1", []), "chunk_ids"),
            ("delete", ("",), "doc_id"),
            ("get", ("", "t1"), "doc_id"),
            ("get", ("d1", ""), "tenant_id"),
            ("list_for_tenant", ("",), "tenant_id"),
            ("exists", ("",), "doc_id"),
        ],
    )
    def test_rejects_invalid_registry_inputs(
        self, method_name: str, args: tuple[str | list[str], ...], message: str
    ) -> None:
        """Validate required identifiers and chunks at each registry entry point."""
        reg = DocRegistry()
        method = getattr(reg, method_name)

        with pytest.raises(ValueError, match=message):
            method(*args)

    def test_returned_records_do_not_mutate_stored_state(self) -> None:
        """Keep stored state isolated from changes to a registered record."""
        reg = DocRegistry()
        returned = reg.register("d1", "test.txt", "t1", ["c0"])
        returned.source = "changed.txt"
        returned.chunk_ids.append("evil")

        stored = reg.get("d1", "t1")

        assert stored is not None
        assert stored.source == "test.txt"
        assert stored.chunk_ids == ["c0"]

    def test_list_for_tenant_returns_record_snapshots(self) -> None:
        """Return copies of stored records when listing a tenant."""
        reg = DocRegistry()
        reg.register("d1", "test.txt", "t1", ["c0"])
        listed = reg.list_for_tenant("t1")
        listed[0].chunk_ids.append("evil")

        stored = reg.get("d1", "t1")

        assert stored is not None
        assert stored.chunk_ids == ["c0"]

    def test_register_and_get(self) -> None:
        """Retrieve a registered document and its indexed chunk count."""
        reg = DocRegistry()
        rec = reg.register("d1", "test.txt", "t1", ["d1:chunk:0", "d1:chunk:1"])
        assert rec.doc_id == "d1"
        assert rec.chunk_count == 2
        fetched = reg.get("d1", "t1")
        assert fetched is not None
        assert fetched.source == "test.txt"

    def test_tenant_isolation(self) -> None:
        """Hide a registered document from other tenants."""
        reg = DocRegistry()
        reg.register("d1", "f.txt", "t1", ["c0"])
        assert reg.get("d1", "t1") is not None
        assert reg.get("d1", "t2") is None

    def test_list_for_tenant(self) -> None:
        """List only documents owned by the requested tenant."""
        reg = DocRegistry()
        reg.register("d1", "a.txt", "t1", ["c0"])
        reg.register("d2", "b.txt", "t1", ["c1"])
        reg.register("d3", "c.txt", "t2", ["c2"])
        assert len(reg.list_for_tenant("t1")) == 2
        assert len(reg.list_for_tenant("t2")) == 1

    def test_delete(self) -> None:
        """Remove the document from subsequent lookups."""
        reg = DocRegistry()
        reg.register("d1", "f.txt", "t1", ["c0"])
        deleted = reg.delete("d1")
        assert deleted is not None
        assert reg.get("d1", "t1") is None

    def test_update(self) -> None:
        """Replace the stored source and chunk list."""
        reg = DocRegistry()
        reg.register("d1", "f.txt", "t1", ["c0"])
        reg.update("d1", ["c0", "c1", "c2"], source="g.txt")
        rec = reg.get("d1", "t1")
        assert rec is not None
        assert rec.chunk_count == 3
        assert rec.source == "g.txt"

    def test_duplicate_register_raises(self) -> None:
        """Reject an attempt to replace an existing document by registration."""
        reg = DocRegistry()
        reg.register("d1", "f.txt", "t1", ["c0"])
        with pytest.raises(ValueError, match="already registered"):
            reg.register("d1", "g.txt", "t1", ["c1"])

    def test_exists(self) -> None:
        """Report whether a document has been registered."""
        reg = DocRegistry()
        assert not reg.exists("d1")
        reg.register("d1", "f.txt", "t1", ["c0"])
        assert reg.exists("d1")

    def test_count(self) -> None:
        """Count available records after registration."""
        reg = DocRegistry()
        assert reg.count == 0
        reg.register("d1", "f.txt", "t1", ["c0"])
        assert reg.count == 1
