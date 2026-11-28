# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Executable public cookbook examples

"""Run the examples published in the cookbook against the real public APIs."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import pytest

_COOKBOOK = Path(__file__).resolve().parents[1] / "docs-site" / "cookbook"
_PAGES = tuple(sorted(_COOKBOOK.glob("*.md")))
if not _PAGES:
    raise FileNotFoundError(f"No cookbook pages found under {_COOKBOOK}")
_PYTHON = re.compile(r"^```python\n(.*?)^```$", re.DOTALL | re.MULTILINE)


@pytest.mark.parametrize("page", _PAGES, ids=lambda page: page.stem)
def test_cookbook_examples_run_as_published(
    page: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run the current Markdown's Python blocks in their documented order."""
    blocks = _PYTHON.findall(page.read_text(encoding="utf-8"))
    assert blocks, f"{page.name} has no runnable Python example"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    scripts = blocks if page.stem == "case-studies" else ["\n\n".join(blocks)]
    for index, source in enumerate(scripts, 1):
        script = tmp_path / f"{page.stem}-{index}.py"
        script.write_text(source, encoding="utf-8")
        runpy.run_path(str(script), run_name="__main__")
