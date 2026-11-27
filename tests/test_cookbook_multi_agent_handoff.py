# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the multi-agent handoff cookbook runs as written
"""The multi-agent handoff cookbook's code runs, and does what the page says.

The page used to document an API that does not exist (``guardian.register``,
``HandoffScorer(scorer=...)``, ``verdict.halted``, ``SwarmMetrics.record``).
Every Python block is now run here, in page order, as one script, and the
outcomes the page states are checked against the script's results.
"""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import pytest

PAGE = (
    Path(__file__).resolve().parents[1]
    / "docs-site"
    / "cookbook"
    / "multi-agent-handoff-failures.md"
)
_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.DOTALL | re.MULTILINE)


def _blocks() -> list[str]:
    """Return the page's Python blocks, in order."""
    return _BLOCK.findall(PAGE.read_text(encoding="utf-8"))


def _stated_outputs() -> list[str]:
    """Return the outputs the page states for its prints, in order.

    A print, indented or not, states its output in a trailing comment on its
    line, or in a comment on the line after it. A print that states nothing
    is not counted.
    """
    stated: list[str] = []
    for block in _blocks():
        lines = block.splitlines()
        for index, line in enumerate(lines):
            if not line.lstrip().startswith("print("):
                continue
            following = lines[index + 1].lstrip() if index + 1 < len(lines) else ""
            if "  # " in line:
                stated.append(line.split("  # ", 1)[1])
            elif following.startswith("# "):
                stated.append(following[2:])
    return stated


def test_the_page_has_its_four_blocks() -> None:
    """The reproduction, the quarantined sender, the metrics and LangGraph."""
    assert len(_blocks()) == 4


def test_every_block_runs_and_prints_what_the_page_states(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Run all blocks as one script; every print matches the output the page states."""
    script = tmp_path / "cookbook.py"
    script.write_text("\n\n".join(_blocks()), encoding="utf-8")

    namespace = runpy.run_path(str(script))
    printed = capsys.readouterr().out.splitlines()

    assert namespace["result"].should_halt is True
    assert namespace["result"].score == pytest.approx(0.7)
    assert namespace["result"].safety_event.hook_id == "swarm.guardian.handoff"
    assert namespace["quarantined"] == ["researcher", "writer"]
    assert namespace["again"].reasons == [
        "source agent quarantined: ungrounded revenue figure"
    ]
    assert namespace["report"]["agents"]["researcher"]["hallucination_rate"] == 0.5
    assert namespace["report"]["swarm"]["cascade_events"] == 1
    assert printed[0] == (
        "BLOCKED at handoff: ['handoff score 0.700 exceeds threshold 0.400']"
    )
    assert printed[1:] == _stated_outputs()


def test_the_page_names_none_of_the_old_api() -> None:
    """The calls that never existed are gone from the page."""
    text = PAGE.read_text(encoding="utf-8")
    for absent in (
        "guardian.register(",
        "HandoffScorer(scorer=",
        "verdict.halted",
        "report_halt",
        "metrics.record(",
        "DirectorLangGraphGuard",
        "on_halt",
    ):
        assert absent not in text, absent
