# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — The CLI contract for files of prompts
"""Verify the CLI contract for files of prompts."""

from __future__ import annotations

import tempfile

import pytest


class TestCLIBatchSafety:
    """Verify CLI batch command hardening."""

    def test_batch_nonexistent_file(self) -> None:
        """Refuse a missing prompt file."""
        from director_ai.cli import main

        with pytest.raises(SystemExit) as exc_info:
            main(["batch", "/nonexistent/path/file.jsonl"])
        assert exc_info.value.code == 1

    def test_batch_malformed_json_skipped(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Keep reading the prompt file after malformed JSON."""
        from director_ai.cli import main

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"prompt": "Good line"}\n')
            f.write("this is not json\n")
            f.write('{"prompt": "Another good line"}\n')
            path = f.name

        main(["batch", path])
        captured = capsys.readouterr()
        assert "Total:" in captured.out
        assert "Warning:" in captured.out  # Malformed line warning

    def test_batch_empty_lines_skipped(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Ignore blank lines in the prompt file."""
        from director_ai.cli import main

        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"prompt": "Q1"}\n')
            f.write("\n")
            f.write("\n")
            f.write('{"prompt": "Q2"}\n')
            path = f.name

        main(["batch", path])
        captured = capsys.readouterr()
        # Should process 2 prompts, not crash on empty lines
        assert "Total:    2" in captured.out


class TestMissingPromptFile:
    """Report a missing prompt file through the CLI."""

    def test_cli_batch_with_nonexistent_file(self) -> None:
        """Surface the missing-file error through the CLI handler."""
        from director_ai.cli import _cmd_batch

        with pytest.raises((FileNotFoundError, SystemExit)):
            _cmd_batch(["nonexistent_file.jsonl"])


class TestPromptLineSizeLimit:
    """CLI batch should reject lines exceeding per-line size limit."""

    def test_line_limit_constant_exists(self) -> None:
        """Keep the prompt line size limit positive."""
        from director_ai.cli import _BATCH_MAX_LINE_SIZE

        assert _BATCH_MAX_LINE_SIZE == 1 * 1024 * 1024


class TestPromptFileHelpText:
    """Help text should mention batch limits."""

    def test_help_mentions_limits(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Expose the prompt limits in the command help."""
        from director_ai.cli import main

        main(["--help"])
        captured = capsys.readouterr()
        assert (
            "10K" in captured.out or "10,000" in captured.out or "10000" in captured.out
        )
