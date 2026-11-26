# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Auto-KB ingestion plugin tests

"""Tests of the ingestion plugins and their shared ``ingest`` loop.

Covers the S3 paginator with its content-type and encoding filters, the Notion
block walker with rich-text extraction, and Google Drive with native-export
handling. Every test runs against an in-memory stub client: no network, no
cloud credentials, and no boto3, notion-client or googleapiclient imports.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import pytest

from director_ai.core.retrieval.ingestion import (
    GoogleDrivePlugin,
    IngestedDocument,
    IngestionPlugin,
    NotionPlugin,
    S3Plugin,
)
from director_ai.core.retrieval.ingestion.base import chunks
from director_ai.core.retrieval.ingestion.gdrive import _decode
from director_ai.core.retrieval.knowledge import GroundTruthStore

# --- Shared in-memory store ------------------------------------------


class _RecordingStore(GroundTruthStore):
    """A grounding store that records each ``add`` the plugins make."""

    def __init__(self) -> None:
        """Start an empty store with no records."""
        super().__init__()
        self.records: list[dict[str, Any]] = []

    def add(
        self,
        key: str,
        value: str,
        metadata: dict[str, object] | None = None,
        tenant_id: str = "",
    ) -> None:
        """Record the call instead of indexing it."""
        self.records.append(
            {"key": key, "value": value, "metadata": metadata, "tenant_id": tenant_id}
        )


# --- Base class + chunks ---------------------------------------------


class _FixedPlugin(IngestionPlugin):
    name = "fixed"

    def __init__(self, docs: list[IngestedDocument]) -> None:
        self._docs = docs

    def iter_documents(self) -> Iterator[IngestedDocument]:
        yield from self._docs


class TestBase:
    """The plugin base class, documents and chunking."""

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"key": "", "text": "hello", "source": "x", "source_id": "1"}, "key"),
            ({"key": "k", "text": None, "source": "x", "source_id": "1"}, "text"),
            ({"key": "k", "text": "hello", "source": "", "source_id": "1"}, "source"),
            (
                {"key": "k", "text": "hello", "source": "x", "source_id": ""},
                "source_id",
            ),
            (
                {
                    "key": "k",
                    "text": "hello",
                    "source": "x",
                    "source_id": "1",
                    "metadata": [],
                },
                "metadata",
            ),
        ],
    )
    def test_ingested_document_rejects_invalid_values(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        """A document with invalid fields is refused."""
        with pytest.raises(ValueError, match=message):
            build: Callable[..., object] = IngestedDocument
            build(**kwargs)

    def test_ingested_document_copies_metadata(self) -> None:
        """A document keeps its own copy of the metadata."""
        metadata = {"tenant": "t1"}

        doc = IngestedDocument(
            key="k", text="hello", source="x", source_id="1", metadata=metadata
        )
        metadata["tenant"] = "changed"

        assert doc.metadata == {"tenant": "t1"}

    def test_ingest_skips_empty_text(self) -> None:
        """Documents with empty text are not stored."""
        docs = [
            IngestedDocument(key="a", text="hello", source="x", source_id="1"),
            IngestedDocument(key="b", text="   ", source="x", source_id="2"),
            IngestedDocument(key="c", text="", source="x", source_id="3"),
        ]
        store = _RecordingStore()
        plugin = _FixedPlugin(docs)
        written = plugin.ingest(store, tenant_id="t1")
        assert written == 1
        assert store.records[0]["key"] == "a"
        assert store.records[0]["tenant_id"] == "t1"
        assert store.records[0]["metadata"]["source"] == "x"

    def test_ingest_honours_max_documents(self) -> None:
        """Ingest stops at ``max_documents``."""
        docs = [
            IngestedDocument(key=f"k{i}", text="t", source="x", source_id=str(i))
            for i in range(5)
        ]
        store = _RecordingStore()
        _FixedPlugin(docs).ingest(store, max_documents=2)
        assert len(store.records) == 2

    @pytest.mark.parametrize("max_documents", [0, -1])
    def test_ingest_rejects_non_positive_max_documents(
        self, max_documents: int
    ) -> None:
        """A non-positive ``max_documents`` is refused."""
        docs = [IngestedDocument(key="k", text="t", source="x", source_id="1")]

        with pytest.raises(ValueError, match="max_documents"):
            _FixedPlugin(docs).ingest(_RecordingStore(), max_documents=max_documents)

    def test_chunks_batches_correctly(self) -> None:
        """Chunks split a sequence into batches."""
        assert list(chunks(range(7), 3)) == [[0, 1, 2], [3, 4, 5], [6]]

    def test_chunks_rejects_non_positive_size(self) -> None:
        """A non-positive chunk size is refused."""
        with pytest.raises(ValueError):
            list(chunks([1, 2], 0))


# --- S3 ---------------------------------------------------------------


@dataclass
class _FakeBody:
    payload: bytes

    def read(self) -> bytes:
        return self.payload


class _FakeS3:
    def __init__(
        self, pages: list[dict[str, Any]], objects: dict[str, dict[str, Any]]
    ) -> None:
        self._pages = pages
        self._objects = objects
        self.list_calls: list[dict[str, Any]] = []
        self.get_calls: list[str] = []

    def list_objects_v2(self, **kwargs: Any) -> dict[str, Any]:
        self.list_calls.append(kwargs)
        token = kwargs.get("ContinuationToken")
        idx = 0
        if token is not None:
            idx = int(token)
        if idx >= len(self._pages):
            return {"Contents": [], "IsTruncated": False}
        return self._pages[idx]

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        self.get_calls.append(Key)
        meta = dict(self._objects[Key])
        meta["Body"] = _FakeBody(meta.pop("_body"))
        return meta


class TestS3:
    """The S3 plugin against a stub client."""

    def test_from_default_client_imports_boto3_client(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default client comes from boto3."""
        fake_client = _FakeS3([{"Contents": [], "IsTruncated": False}], {})
        fake_boto3 = types.ModuleType("boto3")
        fake_boto3.__dict__["client"] = lambda service: fake_client
        monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

        plugin = S3Plugin.from_default_client("kb", prefix="docs/")

        assert plugin._client is fake_client
        assert plugin._bucket == "kb"
        assert plugin._prefix == "docs/"

    def test_from_default_client_reports_missing_boto3(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without boto3 the error names the extra to install."""
        monkeypatch.delitem(sys.modules, "boto3", raising=False)

        class BlockBoto3:
            def find_spec(
                self, fullname: str, path: object = None, target: object = None
            ) -> None:
                if fullname == "boto3":
                    return None
                return None

        monkeypatch.setattr(sys, "meta_path", [BlockBoto3()])

        with pytest.raises(ImportError, match="requires boto3"):
            S3Plugin.from_default_client("kb")

    def test_single_page_ingestion(self) -> None:
        """A single listing page is ingested."""
        pages = [
            {
                "Contents": [
                    {"Key": "a.md"},
                    {"Key": "b.txt"},
                ],
                "IsTruncated": False,
            }
        ]
        objs: dict[str, dict[str, object]] = {
            "a.md": {
                "ContentType": "text/markdown",
                "ContentLength": 5,
                "_body": b"hello",
                "LastModified": "2026-04-17T00:00:00Z",
            },
            "b.txt": {
                "ContentType": "text/plain",
                "_body": b"world",
            },
        }
        plugin = S3Plugin(_FakeS3(pages, objs), bucket="kb")
        docs = list(plugin.iter_documents())
        assert {d.source_id for d in docs} == {"a.md", "b.txt"}
        assert docs[0].metadata["bucket"] == "kb"
        assert docs[0].metadata["content_type"] == "text/markdown"
        assert docs[0].metadata["size_bytes"] == 5

    def test_pagination(self) -> None:
        """Continuation tokens are followed."""
        pages = [
            {
                "Contents": [{"Key": "a"}],
                "IsTruncated": True,
                "NextContinuationToken": "1",
            },
            {
                "Contents": [{"Key": "b"}],
                "IsTruncated": True,
                "NextContinuationToken": "2",
            },
            {
                "Contents": [{"Key": "c"}],
                "IsTruncated": False,
            },
        ]
        objs = {k: {"ContentType": "text/plain", "_body": k.encode()} for k in "abc"}
        fake = _FakeS3(pages, objs)
        docs = list(S3Plugin(fake, bucket="k").iter_documents())
        assert [d.source_id for d in docs] == ["a", "b", "c"]
        assert len(fake.list_calls) == 3

    def test_content_type_filter(self) -> None:
        """Only the allowed content types are ingested."""
        pages = [{"Contents": [{"Key": "a.bin"}], "IsTruncated": False}]
        objs = {
            "a.bin": {
                "ContentType": "application/octet-stream",
                "_body": b"\x00\x01\x02",
            }
        }
        docs = list(S3Plugin(_FakeS3(pages, objs), bucket="k").iter_documents())
        assert docs == []

    def test_empty_key_summary_is_skipped_without_fetching(self) -> None:
        """An entry without a key is skipped and never fetched."""
        pages = [
            {
                "Contents": [{"Key": ""}, {"Size": 8}, {"Key": "valid.txt"}],
                "IsTruncated": False,
            }
        ]
        objs = {"valid.txt": {"ContentType": "text/plain", "_body": b"valid"}}
        fake = _FakeS3(pages, objs)

        docs = list(S3Plugin(fake, bucket="k").iter_documents())

        assert [doc.source_id for doc in docs] == ["valid.txt"]
        assert fake.get_calls == ["valid.txt"]

    def test_truncated_page_without_continuation_token_stops_safely(self) -> None:
        """A truncated page without a token stops the walk."""
        pages = [
            {
                "Contents": [{"Key": "a.txt"}],
                "IsTruncated": True,
            }
        ]
        objs = {"a.txt": {"ContentType": "text/plain", "_body": b"a"}}
        fake = _FakeS3(pages, objs)

        docs = list(S3Plugin(fake, bucket="k").iter_documents())

        assert [doc.source_id for doc in docs] == ["a.txt"]
        assert len(fake.list_calls) == 1

    def test_non_utf8_skipped(self) -> None:
        """A body that is not UTF-8 is skipped."""
        pages = [{"Contents": [{"Key": "a.txt"}], "IsTruncated": False}]
        objs = {"a.txt": {"ContentType": "text/plain", "_body": b"\xff\xfe\xfd"}}
        docs = list(S3Plugin(_FakeS3(pages, objs), bucket="k").iter_documents())
        assert docs == []

    def test_rejects_empty_bucket(self) -> None:
        """An empty bucket name is refused."""
        with pytest.raises(ValueError, match="bucket is required"):
            S3Plugin(_FakeS3([], {}), bucket="")

    def test_rejects_whitespace_bucket(self) -> None:
        """A blank bucket name is refused."""
        with pytest.raises(ValueError, match="bucket is required"):
            S3Plugin(_FakeS3([], {}), bucket="   ")

    def test_rejects_none_client(self) -> None:
        """A missing client is refused."""
        with pytest.raises(ValueError, match="client is required"):
            S3Plugin(None, bucket="k")

    def test_rejects_non_positive_page_size(self) -> None:
        """A non-positive page size is refused."""
        with pytest.raises(ValueError, match="page_size"):
            S3Plugin(_FakeS3([], {}), bucket="k", page_size=0)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"prefix": object()}, "prefix"),
            ({"text_encoding": ""}, "text_encoding"),
            ({"allowed_content_types": []}, "allowed_content_types"),
            ({"allowed_content_types": ["text/plain", ""]}, "allowed_content_types"),
        ],
    )
    def test_rejects_invalid_optional_configuration(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        """Invalid optional settings are refused by name."""
        with pytest.raises(ValueError, match=message):
            build: Callable[..., object] = S3Plugin
            build(_FakeS3([], {}), bucket="k", **kwargs)

    def test_prefix_forwarded(self) -> None:
        """The prefix reaches the listing call."""
        pages = [{"Contents": [], "IsTruncated": False}]
        fake = _FakeS3(pages, {})
        list(S3Plugin(fake, bucket="k", prefix="docs/").iter_documents())
        assert fake.list_calls[0]["Prefix"] == "docs/"

    def test_bucket_and_prefix_are_normalized(self) -> None:
        """The bucket and prefix are trimmed."""
        pages = [{"Contents": [], "IsTruncated": False}]
        fake = _FakeS3(pages, {})

        list(S3Plugin(fake, bucket=" kb ", prefix=" docs/ ").iter_documents())

        assert fake.list_calls[0]["Bucket"] == "kb"
        assert fake.list_calls[0]["Prefix"] == "docs/"

    def test_end_to_end_ingest(self) -> None:
        """Documents flow from the client into the store."""
        pages = [{"Contents": [{"Key": "x"}], "IsTruncated": False}]
        objs = {"x": {"ContentType": "text/plain", "_body": b"hello"}}
        store = _RecordingStore()
        written = S3Plugin(_FakeS3(pages, objs), bucket="kb").ingest(
            store, tenant_id="tenant-a"
        )
        assert written == 1
        assert store.records[0]["metadata"]["bucket"] == "kb"
        assert store.records[0]["tenant_id"] == "tenant-a"


# --- Notion -----------------------------------------------------------


class _FakeNotionDatabases:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self._pages = pages

    def query(
        self, *, database_id: str, start_cursor: str | None = None
    ) -> dict[str, Any]:
        return {"results": self._pages, "has_more": False, "next_cursor": None}


class _FakeNotionSearch:
    def __init__(self, pages: list[dict[str, Any]]) -> None:
        self._pages = pages
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self, *, filter: dict[str, str], start_cursor: str | None = None
    ) -> dict[str, Any]:
        self.calls.append({"filter": filter, "start_cursor": start_cursor})
        return {"results": self._pages, "has_more": False, "next_cursor": None}


class _FakeNotionBlocksChildren:
    def __init__(self, blocks_by_page: dict[str, list[dict[str, Any]]]) -> None:
        self._blocks = blocks_by_page

    def list(self, *, block_id: str, start_cursor: str | None = None) -> dict[str, Any]:
        return {
            "results": list(self._blocks.get(block_id, [])),
            "has_more": False,
            "next_cursor": None,
        }


@dataclass
class _FakeNotionBlocks:
    children: _FakeNotionBlocksChildren


@dataclass
class _FakeNotion:
    databases: _FakeNotionDatabases = field(
        default_factory=lambda: _FakeNotionDatabases([])
    )
    blocks: _FakeNotionBlocks = field(
        default_factory=lambda: _FakeNotionBlocks(_FakeNotionBlocksChildren({}))
    )
    search: _FakeNotionSearch = field(default_factory=lambda: _FakeNotionSearch([]))


def _text_block(
    block_id: str, block_type: str, text: str, children: bool = False
) -> dict[str, Any]:
    return {
        "id": block_id,
        "type": block_type,
        "has_children": children,
        block_type: {"rich_text": [{"plain_text": text}]},
    }


class TestNotion:
    """The Notion plugin against a stub client."""

    def test_from_token_requires_optional_client_package(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without notion-client the error names the extra to install."""
        monkeypatch.setitem(sys.modules, "notion_client", None)

        with pytest.raises(ImportError, match="ingestion-notion"):
            NotionPlugin.from_token("secret")

    def test_from_token_constructs_stock_client_with_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The token builds a stock client with the given options."""
        captured = {}

        class Client:
            def __init__(self, *, auth: str) -> None:
                captured["auth"] = auth

        module = types.ModuleType("notion_client")
        module.__dict__["Client"] = Client
        monkeypatch.setitem(sys.modules, "notion_client", module)

        plugin = NotionPlugin.from_token(
            "secret",
            database_ids=["db-1"],
            include_block_types=["paragraph"],
            max_pages=1,
        )

        assert captured["auth"] == "secret"
        assert plugin._database_ids == ["db-1"]
        assert plugin._block_types == frozenset({"paragraph"})
        assert plugin._max_pages == 1

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"database_ids": ["db-1", ""]}, "database_ids"),
            ({"include_block_types": []}, "include_block_types"),
            ({"include_block_types": ["paragraph", " "]}, "include_block_types"),
            ({"max_pages": 0}, "max_pages"),
            ({"max_pages": -1}, "max_pages"),
        ],
    )
    def test_rejects_invalid_optional_configuration(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        """Invalid optional settings are refused by name."""
        with pytest.raises(ValueError, match=message):
            build: Callable[..., object] = NotionPlugin
            build(_FakeNotion(), **kwargs)

    def test_normalizes_database_ids_and_block_types(self) -> None:
        """Database ids and block types are normalised."""
        plugin = NotionPlugin(
            _FakeNotion(),
            database_ids=[" db-1 "],
            include_block_types=[" paragraph "],
        )

        assert plugin._database_ids == ["db-1"]
        assert plugin._block_types == frozenset({"paragraph"})

    def test_database_query_walks_pages_and_blocks(self) -> None:
        """A database query walks its pages and their blocks."""
        page_id = "page-1"
        pages = [
            {
                "id": page_id,
                "properties": {
                    "Name": {"type": "title", "title": [{"plain_text": "Hello"}]}
                },
                "last_edited_time": "2026-04-01T00:00:00Z",
            }
        ]
        blocks = {
            page_id: [
                _text_block("b1", "paragraph", "Paragraph one"),
                _text_block("b2", "heading_1", "Header two"),
                {"id": "b3", "type": "divider", "has_children": False, "divider": {}},
            ]
        }
        client = _FakeNotion(
            databases=_FakeNotionDatabases(pages),
            blocks=_FakeNotionBlocks(_FakeNotionBlocksChildren(blocks)),
        )
        plugin = NotionPlugin(client, database_ids=["db-1"])
        docs = list(plugin.iter_documents())
        assert len(docs) == 1
        assert "Paragraph one" in docs[0].text
        assert "Header two" in docs[0].text
        assert docs[0].metadata["title"] == "Hello"

    def test_iter_documents_skips_missing_ids_and_empty_pages_and_records_created(
        self,
    ) -> None:
        """Pages without ids or text are skipped, and creation times recorded."""
        pages: list[dict[str, object]] = [
            {"properties": {}},
            {"id": "empty", "properties": {}},
            {
                "id": "full",
                "properties": {
                    "Legacy": "not-a-property-object",
                    "Status": {"type": "select", "select": {"name": "Ready"}},
                    "Name": {"type": "title", "title": [{"plain_text": "Created"}]},
                },
                "created_time": "2026-04-02T00:00:00Z",
            },
        ]
        blocks = {"full": [_text_block("b", "paragraph", "body")]}
        client = _FakeNotion(
            databases=_FakeNotionDatabases(pages),
            blocks=_FakeNotionBlocks(_FakeNotionBlocksChildren(blocks)),
        )

        docs = list(NotionPlugin(client, database_ids=["db"]).iter_documents())

        assert [doc.source_id for doc in docs] == ["full"]
        assert docs[0].metadata["created_time"] == "2026-04-02T00:00:00Z"
        assert docs[0].metadata["title"] == "Created"

    def test_nested_blocks_are_followed(self) -> None:
        """Nested blocks are followed."""
        page_id = "page-1"
        pages = [{"id": page_id, "properties": {}, "last_edited_time": ""}]
        blocks = {
            page_id: [
                _text_block("parent", "toggle", "parent text", children=True),
            ],
            "parent": [
                _text_block("child", "paragraph", "child text"),
            ],
        }
        client = _FakeNotion(
            databases=_FakeNotionDatabases(pages),
            blocks=_FakeNotionBlocks(_FakeNotionBlocksChildren(blocks)),
        )
        plugin = NotionPlugin(client, database_ids=["db-1"])
        docs = list(plugin.iter_documents())
        assert "parent text" in docs[0].text
        assert "child text" in docs[0].text

    def test_child_marker_without_id_is_not_recursed(self) -> None:
        """A child marker without an id is not followed."""
        page_id = "page-1"
        pages = [{"id": page_id, "properties": {}}]
        blocks = {
            page_id: [
                {
                    "type": "toggle",
                    "has_children": True,
                    "toggle": {"rich_text": [{"plain_text": "parent"}]},
                }
            ],
        }
        client = _FakeNotion(
            databases=_FakeNotionDatabases(pages),
            blocks=_FakeNotionBlocks(_FakeNotionBlocksChildren(blocks)),
        )

        docs = list(NotionPlugin(client, database_ids=["db"]).iter_documents())

        assert docs[0].text == "parent"

    def test_search_used_when_no_database_ids(self) -> None:
        """Without database ids the search endpoint is used."""
        pages = [{"id": "p", "properties": {}, "last_edited_time": ""}]
        client = _FakeNotion(
            search=_FakeNotionSearch(pages),
            blocks=_FakeNotionBlocks(
                _FakeNotionBlocksChildren(
                    {"p": [_text_block("b", "paragraph", "content")]}
                )
            ),
        )
        plugin = NotionPlugin(client)
        docs = list(plugin.iter_documents())
        assert len(docs) == 1
        assert client.search.calls, "search should be invoked"

    def test_max_pages_cap(self) -> None:
        """The walk stops at ``max_pages``."""
        pages = [
            {"id": f"p{i}", "properties": {}, "last_edited_time": ""} for i in range(5)
        ]
        blocks = {
            f"p{i}": [_text_block(f"b{i}", "paragraph", f"body {i}")] for i in range(5)
        }
        client = _FakeNotion(
            databases=_FakeNotionDatabases(pages),
            blocks=_FakeNotionBlocks(_FakeNotionBlocksChildren(blocks)),
        )
        plugin = NotionPlugin(client, database_ids=["db"], max_pages=2)
        docs = list(plugin.iter_documents())
        assert len(docs) == 2

    def test_database_and_block_pagination_uses_next_cursor(self) -> None:
        """Database and block pagination follow the next cursor."""

        class PaginatedDatabases(_FakeNotionDatabases):
            def __init__(self) -> None:
                self.cursors: list[str | None] = []

            def query(
                self, *, database_id: str, start_cursor: str | None = None
            ) -> dict[str, object]:
                self.cursors.append(start_cursor)
                if start_cursor is None:
                    return {
                        "results": [{"id": "page-1", "properties": {}}],
                        "has_more": True,
                        "next_cursor": "page-2",
                    }
                return {
                    "results": [{"id": "page-2", "properties": {}}],
                    "has_more": False,
                    "next_cursor": None,
                }

        class PaginatedChildren(_FakeNotionBlocksChildren):
            def __init__(self) -> None:
                self.cursors: list[tuple[str, str | None]] = []

            def list(
                self, *, block_id: str, start_cursor: str | None = None
            ) -> dict[str, object]:
                self.cursors.append((block_id, start_cursor))
                if start_cursor is None:
                    return {
                        "results": [_text_block(f"{block_id}-a", "paragraph", "a")],
                        "has_more": True,
                        "next_cursor": "next-block",
                    }
                return {
                    "results": [_text_block(f"{block_id}-b", "paragraph", "b")],
                    "has_more": False,
                    "next_cursor": None,
                }

        databases = PaginatedDatabases()
        children = PaginatedChildren()
        client = _FakeNotion(
            databases=databases,
            blocks=_FakeNotionBlocks(children),
        )

        docs = list(NotionPlugin(client, database_ids=["db"]).iter_documents())

        assert [doc.source_id for doc in docs] == ["page-1", "page-2"]
        assert all(doc.text == "a\nb" for doc in docs)
        assert databases.cursors == [None, "page-2"]
        assert children.cursors == [
            ("page-1", None),
            ("page-1", "next-block"),
            ("page-2", None),
            ("page-2", "next-block"),
        ]

    def test_pagination_stops_when_has_more_without_cursor(self) -> None:
        """Pagination stops when more is promised without a cursor."""

        class NoCursorSearch(_FakeNotionSearch):
            def __init__(self) -> None:
                super().__init__([])

            def __call__(
                self, *, filter: dict[str, str], start_cursor: str | None = None
            ) -> dict[str, object]:
                return {
                    "results": [{"id": "p", "properties": {}}],
                    "has_more": True,
                    "next_cursor": None,
                }

        client = _FakeNotion(
            search=NoCursorSearch(),
            blocks=_FakeNotionBlocks(
                _FakeNotionBlocksChildren(
                    {"p": [_text_block("b", "paragraph", "body")]}
                )
            ),
        )

        docs = list(NotionPlugin(client).iter_documents())

        assert [doc.source_id for doc in docs] == ["p"]

    def test_block_text_uses_allowlist_and_handles_missing_payloads(self) -> None:
        """Block text uses the allowlist and tolerates missing payloads."""
        plugin = NotionPlugin(_FakeNotion(), include_block_types=["paragraph", "code"])

        assert plugin._block_text({"type": "divider", "divider": {}}) == []
        assert plugin._block_text({"type": "paragraph", "paragraph": {}}) == []
        assert plugin._block_text({"type": "code", "code": None}) == []
        assert plugin._block_text(
            {
                "type": "paragraph",
                "paragraph": {
                    "rich_text": [
                        {"plain_text": "a"},
                        {},
                        {"plain_text": "b"},
                    ]
                },
            }
        ) == ["a", "", "b"]

    def test_rejects_none_client(self) -> None:
        """A missing client is refused."""
        with pytest.raises(ValueError, match="client is required"):
            NotionPlugin(None)


# --- Google Drive -----------------------------------------------------


class _FakeDriveRequest:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def execute(self) -> Any:
        return self._payload


class _FakeFilesEndpoint:
    def __init__(
        self,
        pages: list[dict[str, Any]],
        texts: dict[str, Any],
        native_exports: dict[str, Any] | None = None,
    ) -> None:
        self._pages = pages
        self._texts = texts
        self._exports = native_exports or {}
        self.list_calls: list[dict[str, Any]] = []
        self.get_media_calls: list[str] = []
        self.export_calls: list[tuple[str, str]] = []

    def list(self, **kwargs: Any) -> _FakeDriveRequest:
        self.list_calls.append(kwargs)
        token = kwargs.get("pageToken")
        idx = int(token) if token else 0
        if idx >= len(self._pages):
            return _FakeDriveRequest({"files": [], "nextPageToken": None})
        return _FakeDriveRequest(self._pages[idx])

    def get_media(self, *, fileId: str) -> _FakeDriveRequest:
        self.get_media_calls.append(fileId)
        return _FakeDriveRequest(self._texts.get(fileId, b""))

    def export_media(self, *, fileId: str, mimeType: str) -> _FakeDriveRequest:
        self.export_calls.append((fileId, mimeType))
        return _FakeDriveRequest(self._exports.get(fileId, ""))


class _FakeDriveService:
    def __init__(self, endpoint: _FakeFilesEndpoint) -> None:
        self._endpoint = endpoint

    def files(self) -> _FakeFilesEndpoint:
        return self._endpoint


class TestGoogleDrive:
    """The Google Drive plugin against a stub service."""

    def test_from_service_account_builds_drive_v3_service(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A service account builds a Drive v3 service."""
        built: dict[str, Any] = {}
        endpoint = _FakeFilesEndpoint([{"files": [], "nextPageToken": None}], {})
        service = _FakeDriveService(endpoint)

        def fake_build(api: str, version: str, **kwargs: Any) -> _FakeDriveService:
            built["api"] = api
            built["version"] = version
            built.update(kwargs)
            return service

        fake_discovery = types.ModuleType("googleapiclient.discovery")
        fake_discovery.__dict__["build"] = fake_build
        fake_package = types.ModuleType("googleapiclient")
        fake_package.__dict__["discovery"] = fake_discovery
        monkeypatch.setitem(sys.modules, "googleapiclient", fake_package)
        monkeypatch.setitem(sys.modules, "googleapiclient.discovery", fake_discovery)

        plugin = GoogleDrivePlugin.from_service_account(
            credentials="creds",
            page_size=2000,
        )

        list(plugin.iter_documents())

        assert built == {
            "api": "drive",
            "version": "v3",
            "credentials": "creds",
            "cache_discovery": False,
        }
        assert endpoint.list_calls[0]["pageSize"] == 1000

    def test_ingests_text_files(self) -> None:
        """Text files are ingested."""
        pages = [
            {
                "files": [
                    {
                        "id": "f1",
                        "name": "notes.md",
                        "mimeType": "text/markdown",
                        "modifiedTime": "2026-04-17T00:00:00Z",
                        "size": "42",
                    },
                    {
                        "id": "f2",
                        "name": "binary.png",
                        "mimeType": "image/png",
                    },
                ],
                "nextPageToken": None,
            }
        ]
        texts = {"f1": b"markdown body"}
        endpoint = _FakeFilesEndpoint(pages, texts)
        plugin = GoogleDrivePlugin(_FakeDriveService(endpoint))
        docs = list(plugin.iter_documents())
        assert len(docs) == 1
        assert docs[0].source_id == "f1"
        assert docs[0].metadata["size_bytes"] == 42
        assert endpoint.get_media_calls == ["f1"]

    def test_ingests_paginated_files_and_skips_entries_without_ids(self) -> None:
        """Pages are followed and entries without ids skipped."""
        pages: list[dict[str, object]] = [
            {
                "files": [
                    {
                        "name": "missing-id.txt",
                        "mimeType": "text/plain",
                    },
                    {
                        "id": "f1",
                        "name": "first.txt",
                        "mimeType": "text/plain",
                    },
                ],
                "nextPageToken": "1",
            },
            {
                "files": [
                    {
                        "id": "f2",
                        "name": "second.json",
                        "mimeType": "application/json",
                    }
                ],
                "nextPageToken": None,
            },
        ]
        endpoint = _FakeFilesEndpoint(pages, {"f1": "first", "f2": {"second": True}})

        docs = list(GoogleDrivePlugin(_FakeDriveService(endpoint)).iter_documents())

        assert [doc.source_id for doc in docs] == ["f1", "f2"]
        assert docs[1].text == "{'second': True}"
        assert [call["pageToken"] for call in endpoint.list_calls] == [None, "1"]
        assert endpoint.get_media_calls == ["f1", "f2"]

    def test_google_docs_are_exported(self) -> None:
        """Google Docs are exported as plain text."""
        pages = [
            {
                "files": [
                    {
                        "id": "doc",
                        "name": "Doc",
                        "mimeType": "application/vnd.google-apps.document",
                    }
                ],
                "nextPageToken": None,
            }
        ]
        endpoint = _FakeFilesEndpoint(pages, {}, native_exports={"doc": "doc text"})
        docs = list(GoogleDrivePlugin(_FakeDriveService(endpoint)).iter_documents())
        assert docs[0].text == "doc text"
        assert endpoint.export_calls == [("doc", "text/plain")]

    def test_folder_and_query_clauses(self) -> None:
        """The folder and query clauses reach the listing call."""
        pages: list[dict[str, object]] = [{"files": [], "nextPageToken": None}]
        endpoint = _FakeFilesEndpoint(pages, {})
        plugin = GoogleDrivePlugin(
            _FakeDriveService(endpoint),
            folder_id="folder-1",
            query="modifiedTime > '2026-01-01'",
        )
        list(plugin.iter_documents())
        q = endpoint.list_calls[0]["q"]
        assert "'folder-1' in parents" in q
        assert "modifiedTime > '2026-01-01'" in q
        assert "trashed = false" in q

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"folder_id": ""}, "folder_id"),
            ({"folder_id": object()}, "folder_id"),
            ({"query": ""}, "query"),
            ({"query": object()}, "query"),
            ({"direct_mime_types": []}, "direct_mime_types"),
            ({"direct_mime_types": ["text/plain", ""]}, "direct_mime_types"),
        ],
    )
    def test_rejects_invalid_optional_configuration(
        self, kwargs: dict[str, object], message: str
    ) -> None:
        """Invalid optional settings are refused by name."""
        with pytest.raises(ValueError, match=message):
            build: Callable[..., object] = GoogleDrivePlugin
            build(_FakeDriveService(_FakeFilesEndpoint([], {})), **kwargs)

    def test_folder_query_and_mime_types_are_normalized(self) -> None:
        """The folder, query and MIME types are normalised."""
        pages: list[dict[str, object]] = [{"files": [], "nextPageToken": None}]
        endpoint = _FakeFilesEndpoint(pages, {})
        plugin = GoogleDrivePlugin(
            _FakeDriveService(endpoint),
            folder_id=" folder-1 ",
            query=" name contains 'report' ",
            direct_mime_types=[" text/plain "],
        )

        list(plugin.iter_documents())

        q = endpoint.list_calls[0]["q"]
        assert "'folder-1' in parents" in q
        assert "(name contains 'report')" in q
        assert plugin._direct == frozenset({"text/plain"})

    def test_rejects_none_service(self) -> None:
        """A missing service is refused."""
        with pytest.raises(ValueError, match="service is required"):
            GoogleDrivePlugin(None)

    def test_rejects_non_positive_page_size(self) -> None:
        """A non-positive page size is refused."""
        with pytest.raises(ValueError, match="page_size"):
            GoogleDrivePlugin(
                _FakeDriveService(_FakeFilesEndpoint([], {})), page_size=0
            )

    def test_end_to_end_ingest(self) -> None:
        """Documents flow from the client into the store."""
        pages = [
            {
                "files": [
                    {
                        "id": "f1",
                        "name": "doc.txt",
                        "mimeType": "text/plain",
                    }
                ],
                "nextPageToken": None,
            }
        ]
        endpoint = _FakeFilesEndpoint(pages, {"f1": b"body"})
        store = _RecordingStore()
        written = GoogleDrivePlugin(_FakeDriveService(endpoint)).ingest(
            store, tenant_id="tenant-b"
        )
        assert written == 1
        assert store.records[0]["metadata"]["mime_type"] == "text/plain"

    def test_decode_replaces_invalid_utf8_bytes(self) -> None:
        """Invalid UTF-8 bytes are replaced when decoding."""
        assert _decode(b"valid-\xff-text") == "valid-\ufffd-text"


def test_store_add_falls_back_when_metadata_kwarg_unsupported() -> None:
    """A store without a metadata keyword gets the legacy call."""
    from director_ai.core.retrieval.ingestion.base import _store_add

    calls: list[str] = []

    class _RichStore:
        def add(self, **kw: object) -> None:  # accepts metadata
            calls.append("rich")

    class _LegacyStore:
        def add(self, *a: object, **kw: object) -> None:
            if "metadata" in kw:
                raise TypeError("legacy store has no metadata kwarg")
            calls.append("legacy")

    _store_add(_RichStore(), "k", "v", {"m": 1}, "t")
    _store_add(_LegacyStore(), "k", "v", {"m": 1}, "t")
    assert calls == ["rich", "legacy"]
