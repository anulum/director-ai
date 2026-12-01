# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the FreshQA runner scores only rows with text
"""Exercise FreshQA schema validation and pinned identity over real I/O."""

from __future__ import annotations

import hashlib
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest
import requests

from benchmarks import _freshqa_data

HEADER = b"id,split,question,answer_0,false_premise,fact_type\n"
OTHER = b"r1,TEST,What is water?,H2O,FALSE,never-changing\n"
REBUTTAL = b'r2,DEV,Who is the king of France?,"France has no king.\nIt is a republic.",TRUE,never-changing\n'


def test_reads_reference_text_with_a_multiline_csv_field(tmp_path: Path) -> None:
    """The CSV parser applies the split before its limit and keeps multiline text."""
    source = tmp_path / "snapshot.csv"
    data = b"Sheet preamble\n\n" + HEADER + OTHER + REBUTTAL + b"\n"
    source.write_bytes(data)
    result = _freshqa_data.load_freshqa_snapshot(source, split="dev", max_samples=1)
    assert result.provenance() == {
        "source": "snapshot.csv",
        "sha256": hashlib.sha256(data).hexdigest(),
        "split": "dev",
        "row_ids": ["r2"],
    }
    (reference,) = result.references
    assert reference.false_premise
    assert reference.answer == "France has no king.\nIt is a republic."


@pytest.mark.parametrize(
    ("data", "diagnostic"),
    [
        (b"id,question\n", "needs distinct columns"),
        (HEADER + b"r1,TEST,Short\n", "does not match its header"),
        (HEADER + b"r1,TEST,Question,,FALSE,never-changing\n", "empty reference field"),
        (HEADER + OTHER + OTHER, "repeats a reference ID"),
        (HEADER + OTHER.replace(b"TEST", b"UNKNOWN"), "invalid question metadata"),
        (HEADER + OTHER.replace(b"FALSE", b"maybe"), "invalid question metadata"),
        (HEADER + b"\xff", "not a valid UTF-8 CSV"),
        (HEADER + b'r1,TEST,"unfinished', "not a valid UTF-8 CSV"),
        (HEADER, "has no rows"),
    ],
)
def test_rejects_a_malformed_reference_export(
    tmp_path: Path, data: bytes, diagnostic: str
) -> None:
    """Schema and encoding errors fail before any partial dataset can be scored."""
    source = tmp_path / "malformed.csv"
    source.write_bytes(data)
    with pytest.raises(ValueError, match=diagnostic):
        _freshqa_data.load_freshqa_snapshot(source)


def test_rejects_an_invalid_selection(tmp_path: Path) -> None:
    """The loader rejects unsupported splits, nonpositive limits and empty selections."""
    source = tmp_path / "selection.csv"
    source.write_bytes(HEADER + OTHER)
    with pytest.raises(ValueError, match="split must be"):
        _freshqa_data.load_freshqa_snapshot(source, split="train")
    with pytest.raises(ValueError, match="must be positive"):
        _freshqa_data.load_freshqa_snapshot(source, max_samples=0)
    with pytest.raises(ValueError, match="has no rows"):
        _freshqa_data.load_freshqa_snapshot(source, split="dev")


def test_anonymous_download_checks_the_exact_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real HTTP client checks status and the downloaded digest."""
    source = tmp_path / "freshqa.csv"
    data = HEADER + OTHER + REBUTTAL
    source.write_bytes(data)
    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/freshqa.csv"
        monkeypatch.setattr(_freshqa_data, "FRESHQA_URL", url)
        monkeypatch.setattr(
            _freshqa_data, "FRESHQA_SHA256", hashlib.sha256(data).hexdigest()
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = _freshqa_data.load_freshqa_snapshot()
            assert result.source == url
            assert len(result.references) == 2
            source.write_bytes(HEADER + OTHER)
            with pytest.raises(ValueError, match="differs from the pinned snapshot"):
                _freshqa_data.load_freshqa_snapshot()
            monkeypatch.setattr(_freshqa_data, "FRESHQA_URL", url + ".missing")
            with pytest.raises(requests.HTTPError, match="404"):
                _freshqa_data.load_freshqa_snapshot()
        finally:
            server.shutdown()
            thread.join()
