# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — benchmark results can be kept out of the source tree
"""``DIRECTOR_BENCHMARK_RESULTS_DIR`` redirects where benchmark results are saved.

The benchmarks save their results in ``benchmarks/results``. A test that runs a
benchmark command line for real wrote its file into the repository on every
run, so the saver now honours an environment variable naming another
directory. Unset or empty, the repository directory is used as before.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks import _common


def test_the_repository_directory_is_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the variable, or with it empty, results go to ``benchmarks/results``."""
    monkeypatch.delenv(_common.RESULTS_ENV, raising=False)
    assert _common.results_dir() == _common.RESULTS_DIR
    monkeypatch.setenv(_common.RESULTS_ENV, "")
    assert _common.results_dir() == _common.RESULTS_DIR


def test_the_variable_redirects_the_saved_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the variable set, the file is created there, directories included."""
    target = tmp_path / "nested" / "results"
    monkeypatch.setenv(_common.RESULTS_ENV, str(target))

    path = _common.save_results({"benchmark": "demo", "value": 1}, "demo.json")

    assert path == target / "demo.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "benchmark": "demo",
        "value": 1,
    }
