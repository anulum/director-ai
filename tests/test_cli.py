# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — CLI Tests
"""Multi-angle tests for director-ai CLI entry point pipeline.

Covers: subcommands, arg parsing, profile loading, serve/review/process,
error handling, pipeline integration, and performance documentation.
"""

import json
import os
import subprocess
import sys
import tempfile
import types
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

import pytest

import director_ai.cli as cli_module
import director_ai.cli_quickstart as cli_quickstart
from director_ai.cli import main


class TestCLIHelp:
    """Tests for CLI help output."""

    def test_help_flag(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``--help`` prints the usage and the commands."""
        main(["--help"])
        captured = capsys.readouterr()
        assert "Director-AI CLI" in captured.out
        assert "Commands:" in captured.out

    def test_no_args_shows_help(self, capsys: pytest.CaptureFixture[str]) -> None:
        """No arguments print the usage."""
        main([])
        captured = capsys.readouterr()
        assert "Director-AI CLI" in captured.out

    def test_unknown_command(self, capsys: pytest.CaptureFixture[str]) -> None:
        """An unknown command exits with an error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["foobar"])
        assert exc_info.value.code == 1

    def test_invalid_command_token_is_rejected(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A malformed command token is refused."""
        with pytest.raises(SystemExit) as exc_info:
            main(["../review"])
        captured = capsys.readouterr()
        assert exc_info.value.code == 1
        assert "Invalid command name" in captured.out


class TestVersionCommand:
    """Tests for 'director-ai version'."""

    def test_version(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``version`` prints the package version."""
        main(["version"])
        captured = capsys.readouterr()
        assert "director-ai" in captured.out
        first_line = captured.out.strip().splitlines()[0]
        parts = first_line.split()[-1].split(".")
        assert len(parts) == 3


class TestReviewCommand:
    """Tests for 'director-ai review'."""

    def test_review_success(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``review`` prints a verdict for a prompt and a response."""
        main(["review", "What is 2+2?", "4"])
        captured = capsys.readouterr()
        assert "Approved:" in captured.out
        assert "Coherence:" in captured.out

    def test_review_missing_args(self) -> None:
        """``review`` without its arguments exits with an error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["review", "only-prompt"])
        assert exc_info.value.code == 1


class TestProcessCommand:
    """Tests for 'director-ai process'."""

    def test_process_success(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``process`` prints the agent's output."""
        main(["process", "What color is the sky?"])
        captured = capsys.readouterr()
        assert "Output:" in captured.out
        assert "Halted:" in captured.out

    def test_process_missing_prompt(self) -> None:
        """``process`` without a prompt exits with an error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["process"])
        assert exc_info.value.code == 1


class TestBatchCommand:
    """Tests for 'director-ai batch'."""

    def _patch_batch_runtime(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> dict[str, tuple[str, ...]]:
        """Replace the batch runtime with fakes; return what they saw."""
        seen: dict[str, tuple[str, ...]] = {}

        class FakeConfig:
            max_candidates = 3

            def build_store(self) -> object:
                return object()

            def build_scorer(self, **_kwargs: object) -> object:
                return object()

        class FakeAgent:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                pass

        class FakeBatchProcessor:
            def __init__(self, *_args: object, **_kwargs: object) -> None:
                pass

            def process_batch(self, prompts: Sequence[str]) -> types.SimpleNamespace:
                seen["prompts"] = tuple(prompts)
                return types.SimpleNamespace(
                    total=len(prompts),
                    succeeded=len(prompts),
                    failed=0,
                    duration_seconds=0.01,
                    results=[(True, object()) for _prompt in prompts],
                )

        monkeypatch.setattr(
            "director_ai.core.config.DirectorConfig.from_env",
            lambda: FakeConfig(),
        )
        monkeypatch.setattr("director_ai.core.agent.CoherenceAgent", FakeAgent)
        monkeypatch.setattr(
            "director_ai.core.runtime.batch.BatchProcessor",
            FakeBatchProcessor,
        )
        return seen

    def test_batch_success(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``batch`` processes every prompt in the file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps({"prompt": "Q1"}) + "\n")
            f.write(json.dumps({"prompt": "Q2"}) + "\n")
            path = f.name

        main(["batch", path])
        captured = capsys.readouterr()
        assert "Total:" in captured.out
        assert "Success:" in captured.out

    def test_batch_with_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``batch --output`` writes the results file."""
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".jsonl",
            delete=False,
        ) as inp:
            inp.write(json.dumps({"prompt": "Q1"}) + "\n")
            input_path = inp.name

        with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as out:
            output_path = out.name

        main(["batch", input_path, "--output", output_path])
        captured = capsys.readouterr()
        assert "Results written to" in captured.out

        with open(output_path) as f:
            lines = [line.strip() for line in f if line.strip()]
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert "output" in data
        assert "halted" in data

    def test_batch_missing_file(self) -> None:
        """``batch`` without a file exits with an error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["batch"])
        assert exc_info.value.code == 1

    def test_batch_rejects_nonexistent_input_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A missing input file is refused."""
        missing_path = tmp_path / "missing.jsonl"

        with pytest.raises(SystemExit) as exc_info:
            main(["batch", str(missing_path)])

        captured = capsys.readouterr()
        assert exc_info.value.code == 1
        assert "file not found" in captured.out

    def test_batch_ignores_blank_lines(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Blank lines are not prompts."""
        input_path = tmp_path / "prompts.jsonl"
        input_path.write_text("\n" + json.dumps({"prompt": "usable"}) + "\n")
        seen = self._patch_batch_runtime(monkeypatch)

        main(["batch", str(input_path)])

        captured = capsys.readouterr()
        assert "Total:" in captured.out
        assert seen["prompts"] == ("usable",)

    def test_batch_skips_malformed_json_and_keeps_valid_prompt(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A malformed JSON line is skipped and the valid ones run."""
        input_path = tmp_path / "prompts.jsonl"
        input_path.write_text(
            "{not valid json}\n" + json.dumps({"prompt": "Q1"}) + "\n"
        )
        seen = self._patch_batch_runtime(monkeypatch)

        main(["batch", str(input_path)])

        captured = capsys.readouterr()
        assert "skipping malformed JSON" in captured.out
        assert seen["prompts"] == ("Q1",)

    def test_batch_rejects_oversized_input_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """An input file over the size cap is refused."""
        input_path = tmp_path / "prompts.jsonl"
        input_path.write_text(json.dumps({"prompt": "Q1"}) + "\n")
        monkeypatch.setattr(
            "os.path.getsize",
            lambda _path: cli_module._BATCH_MAX_FILE_SIZE + 1,
        )

        with pytest.raises(SystemExit) as exc_info:
            main(["batch", str(input_path)])

        captured = capsys.readouterr()
        assert exc_info.value.code == 1
        assert "file too large" in captured.out

    def test_batch_skips_oversized_line_and_processes_remaining_prompt(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """An oversized line is skipped and the rest run."""
        input_path = tmp_path / "prompts.jsonl"
        input_path.write_text(
            json.dumps({"prompt": "x" * 40})
            + "\n"
            + json.dumps({"prompt": "short"})
            + "\n",
        )
        monkeypatch.setattr(cli_module, "_BATCH_MAX_LINE_SIZE", 30)
        seen = self._patch_batch_runtime(monkeypatch)

        main(["batch", str(input_path)])

        captured = capsys.readouterr()
        assert "skipping line 1" in captured.out
        assert "Total:" in captured.out
        assert "Success:" in captured.out
        assert seen["prompts"] == ("short",)

    def test_batch_enforces_prompt_cap(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """More prompts than the cap are refused."""
        input_path = tmp_path / "prompts.jsonl"
        input_path.write_text(
            json.dumps({"prompt": "Q1"}) + "\n" + json.dumps({"prompt": "Q2"}) + "\n",
        )
        monkeypatch.setattr(cli_module, "_BATCH_MAX_PROMPTS", 1)
        seen = self._patch_batch_runtime(monkeypatch)

        main(["batch", str(input_path)])

        captured = capsys.readouterr()
        assert "truncated at 1 prompts" in captured.out
        assert "Total:" in captured.out
        assert "Success:" in captured.out
        assert seen["prompts"] == ("Q1",)

    def test_batch_skips_invalid_prompt_and_keeps_valid_prompt(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """An invalid prompt is skipped and the valid ones run."""
        input_path = tmp_path / "prompts.jsonl"
        input_path.write_text(
            json.dumps({"prompt": ""}) + "\n" + json.dumps({"prompt": "usable"}) + "\n",
        )
        seen = self._patch_batch_runtime(monkeypatch)

        main(["batch", str(input_path)])

        captured = capsys.readouterr()
        assert "skipping invalid prompt" in captured.out
        assert "Total:" in captured.out
        assert "Success:" in captured.out
        assert seen["prompts"] == ("usable",)

    def test_batch_output_skips_non_review_results(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Results that are not reviews stay out of the output file."""
        input_path = tmp_path / "prompts.jsonl"
        output_path = tmp_path / "results.jsonl"
        input_path.write_text(json.dumps({"prompt": "Q1"}) + "\n")
        seen = self._patch_batch_runtime(monkeypatch)

        main(["batch", str(input_path), "--output", str(output_path)])

        captured = capsys.readouterr()
        assert "Results written to" in captured.out
        assert seen["prompts"] == ("Q1",)
        assert output_path.read_text() == ""


class TestQuickstartCommand:
    """Tests for 'director-ai quickstart'."""

    def test_quickstart_creates_files(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``quickstart`` writes its scaffold files."""
        monkeypatch.chdir(tmp_path)
        main(["quickstart"])
        d = tmp_path / "director_guard"
        assert d.is_dir()
        assert (d / "config.yaml").is_file()
        assert (d / "facts.txt").is_file()
        assert (d / "guard.py").is_file()
        assert (d / "README.md").is_file()
        assert (d / ".env").is_file()
        assert (d / "docker-compose.yml").is_file()
        assert (d / "chroma").is_dir()
        assert (d / "models" / "factcg-onnx" / "README.md").is_file()
        onnx_readme = (d / "models" / "factcg-onnx" / "README.md").read_text()
        assert "director-ai export --format onnx" in onnx_readme
        assert "model.onnx" in onnx_readme

    def test_quickstart_compose_has_default_and_onnx_paths(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The compose file offers the default and the ONNX services."""
        monkeypatch.chdir(tmp_path)
        main(["quickstart", "--profile", "lite"])
        d = tmp_path / "director_guard"
        compose_text = (d / "docker-compose.yml").read_text()
        env_text = (d / ".env").read_text()
        assert "director-proxy:" in compose_text
        assert "director-api:" in compose_text
        assert "director-proxy-onnx:" in compose_text
        assert "director-ai[server,vector]" in compose_text
        assert "director-ai[server,vector,nli,onnx]" in compose_text
        assert (
            "director-ai ingest /app/facts.txt --persist /data/chroma" in compose_text
        )
        assert "--config-env" in compose_text
        assert "DIRECTOR_VECTOR_BACKEND=chroma" in env_text
        assert "DIRECTOR_CHROMA_PERSIST_DIR=/data/chroma" in env_text
        assert "DIRECTOR_ONNX_PATH" not in env_text

    def test_quickstart_production_scaffold_requires_secrets_and_monitoring(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The production scaffold asks for secrets and monitoring."""
        monkeypatch.chdir(tmp_path)
        main(["quickstart", "--profile", "production"])

        d = tmp_path / "director_guard"
        compose_text = (d / "docker-compose.yml").read_text()
        env_text = (d / ".env").read_text()
        config_text = (d / "config.yaml").read_text()
        readme_text = (d / "README.md").read_text()
        prometheus_text = (d / "monitoring" / "prometheus.yml").read_text()

        assert "DIRECTOR_PRODUCTION_MODE" in compose_text
        assert "DIRECTOR_API_KEY_TENANT_MAP: ${DIRECTOR_API_KEY_TENANT_MAP:?" in (
            compose_text
        )
        assert "--api-keys ${DIRECTOR_PROXY_API_KEYS:?" in compose_text
        assert "DIRECTOR_KNOWLEDGE_WRITE_REQUIRE_SIGNATURE" in compose_text
        assert "DIRECTOR_METRICS_REQUIRE_AUTH" in compose_text
        assert "director-ai[server,vector,nli,otel,presidio]" in compose_text
        assert "prometheus:" in compose_text
        assert 'profiles: ["monitoring"]' in compose_text
        assert "credentials_file: /etc/prometheus/director-api-key" in prometheus_text
        assert "DIRECTOR_API_KEY_TENANT_MAP=" in env_text
        assert "DIRECTOR_PROXY_API_KEYS=" in env_text
        assert "DIRECTOR_LLM_API_URL=" in env_text
        assert "production_mode: true" in config_text
        assert "tenant_routing: true" in config_text
        assert "coherence_require_model_backed_nli: true" in config_text
        assert "knowledge_write_require_signature: true" in config_text
        assert "Authorization: Bearer <api-key>" in readme_text

    def test_quickstart_production_scaffold_restores_existing_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The production scaffold restores the caller's environment."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("DIRECTOR_API_KEYS", "operator-key")
        monkeypatch.setenv(
            "DIRECTOR_API_KEY_TENANT_MAP",
            '{"operator-key":"operator-tenant"}',
        )
        monkeypatch.setenv(
            "DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS",
            '{"operator":"operator-signing-secret-32x"}',
        )

        main(["quickstart", "--profile", "production", "--no-compose"])

        assert os.environ["DIRECTOR_API_KEYS"] == "operator-key"
        assert (
            os.environ["DIRECTOR_API_KEY_TENANT_MAP"]
            == '{"operator-key":"operator-tenant"}'
        )
        assert (
            os.environ["DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS"]
            == '{"operator":"operator-signing-secret-32x"}'
        )

    def test_profile_scaffold_fallback_restores_existing_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The profile fallback restores the caller's environment."""
        from director_ai.core.config import DirectorConfig

        calls: list[tuple[str, str | None]] = []
        monkeypatch.setenv("DIRECTOR_API_KEYS", "operator-key")
        monkeypatch.setenv(
            "DIRECTOR_API_KEY_TENANT_MAP",
            '{"operator-key":"operator-tenant"}',
        )
        monkeypatch.setenv(
            "DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS",
            '{"operator":"operator-signing-secret-32x"}',
        )

        def fake_from_profile(profile: str) -> str:
            calls.append((profile, os.environ.get("DIRECTOR_API_KEYS")))
            if len(calls) == 1:
                raise ValueError("missing production secrets")
            return "loaded-config"

        monkeypatch.setattr(
            DirectorConfig,
            "from_profile",
            staticmethod(fake_from_profile),
        )

        cfg = cli_quickstart._load_profile_for_scaffold("production")

        loaded: object = cfg
        assert loaded == "loaded-config"
        assert calls == [
            ("production", "operator-key"),
            ("production", "scaffold-placeholder-key"),
        ]
        assert os.environ["DIRECTOR_API_KEYS"] == "operator-key"
        assert (
            os.environ["DIRECTOR_API_KEY_TENANT_MAP"]
            == '{"operator-key":"operator-tenant"}'
        )
        assert (
            os.environ["DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS"]
            == '{"operator":"operator-signing-secret-32x"}'
        )

    def test_quickstart_with_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``--profile`` selects the scaffold's profile."""
        monkeypatch.chdir(tmp_path)
        main(["quickstart", "--profile", "medical"])
        cfg_text = (tmp_path / "director_guard" / "config.yaml").read_text()
        assert "threshold: 0.3" in cfg_text
        assert "profile: medical" in cfg_text

    def test_quickstart_existing_dir_skips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An existing directory is left alone."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "director_guard").mkdir()
        with pytest.raises(SystemExit) as exc_info:
            main(["quickstart"])
        assert exc_info.value.code == 1

    def test_quickstart_invalid_profile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unknown profile exits with an error."""
        monkeypatch.chdir(tmp_path)
        with pytest.raises(SystemExit) as exc_info:
            main(["quickstart", "--profile", "nonexistent"])
        assert exc_info.value.code == 1

    def test_quickstart_no_compose(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``--no-compose`` writes no compose file."""
        monkeypatch.chdir(tmp_path)
        main(["quickstart", "--no-compose"])
        d = tmp_path / "director_guard"
        assert not (d / "docker-compose.yml").exists()
        assert not (d / ".env").exists()
        assert "Docker Compose" not in (d / "README.md").read_text()

    def test_quickstart_run_invokes_docker_compose(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``--run`` starts docker compose in the scaffold directory."""
        calls: list[tuple[list[str], object, bool]] = []

        def fake_run(
            command: list[str], cwd: Path | None = None, check: bool = False
        ) -> subprocess.CompletedProcess[str]:
            calls.append((command, cwd, check))
            return subprocess.CompletedProcess(command, 0)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "director_ai.cli_quickstart.shutil.which", lambda name: name
        )
        monkeypatch.setattr("director_ai.cli_quickstart.subprocess.run", fake_run)
        main(["quickstart", "--run"])
        assert calls == [(["docker", "compose", "up"], Path("director_guard"), True)]

    def test_quickstart_run_requires_docker_compose(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``--run`` without docker exits with an error."""

        def fake_run(
            command: list[str], cwd: Path | None = None, check: bool = False
        ) -> NoReturn:
            raise FileNotFoundError

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "director_ai.cli_quickstart.shutil.which", lambda _name: None
        )
        monkeypatch.setattr("director_ai.cli_quickstart.subprocess.run", fake_run)
        with pytest.raises(SystemExit) as exc_info:
            main(["quickstart", "--run"])
        assert exc_info.value.code == 1

    def test_quickstart_run_reports_missing_compose_binary(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A missing compose binary is reported."""

        def fake_run(
            command: list[str], cwd: Path | None = None, check: bool = False
        ) -> NoReturn:
            raise FileNotFoundError

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "director_ai.cli_quickstart.shutil.which", lambda _name: "docker"
        )
        monkeypatch.setattr("director_ai.cli_quickstart.subprocess.run", fake_run)

        with pytest.raises(SystemExit) as exc_info:
            main(["quickstart", "--run"])

        captured = capsys.readouterr()
        assert exc_info.value.code == 1
        assert "docker compose is required" in captured.out

    def test_quickstart_run_reports_compose_process_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A failing compose run is reported with its code."""

        def fake_run(
            command: list[str], cwd: Path | None = None, check: bool = False
        ) -> NoReturn:
            raise subprocess.CalledProcessError(17, command)

        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            "director_ai.cli_quickstart.shutil.which", lambda _name: "docker"
        )
        monkeypatch.setattr("director_ai.cli_quickstart.subprocess.run", fake_run)

        with pytest.raises(SystemExit) as exc_info:
            main(["quickstart", "--run"])

        captured = capsys.readouterr()
        assert exc_info.value.code == 17
        assert "docker compose failed with exit code 17" in captured.out

    def test_quickstart_ignores_unknown_options(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unknown quickstart options are ignored."""
        monkeypatch.chdir(tmp_path)

        main(["quickstart", "--unknown-option", "--no-compose"])

        d = tmp_path / "director_guard"
        assert d.is_dir()
        assert not (d / "docker-compose.yml").exists()


class TestEvidenceCommands:
    """Tests for evidence packet CLI commands."""

    @staticmethod
    def _failing_packet() -> dict[str, object]:
        """Return an evidence packet whose hallucination check failed."""
        return {
            "content": {
                "checks": {
                    "grounded_approved": True,
                    "hallucinated_blocked": False,
                },
            },
            "integrity": {"digest": "a" * 64},
        }

    def test_evidence_failed_demo_exits_after_writing_packet(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A failed demo still writes its packet, then exits non-zero."""
        import director_ai.core.evidence_packet as evidence_module
        from director_ai.guard import ProductionGuard

        seen: dict[str, object] = {}

        def fake_from_profile(profile: str) -> object:
            seen["profile"] = profile
            return object()

        monkeypatch.setattr(
            ProductionGuard,
            "from_profile",
            staticmethod(fake_from_profile),
        )
        monkeypatch.setattr(
            evidence_module,
            "build_evidence_packet",
            lambda guard: self._failing_packet(),
        )

        with pytest.raises(SystemExit) as exc_info:
            main(
                [
                    "evidence",
                    "--profile",
                    "medical",
                    "--ignored",
                    "--emit",
                    str(tmp_path),
                ],
            )

        packet_path = tmp_path / "evidence_packet.json"
        assert exc_info.value.code == 1
        assert seen["profile"] == "medical"
        assert packet_path.is_file()
        assert "Demo expectations not met" in capsys.readouterr().out

    def test_verify_evidence_requires_argument(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``verify-evidence`` without a path exits with an error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["verify-evidence"])

        assert exc_info.value.code == 1
        assert "verify-evidence <packet.json|dir>" in capsys.readouterr().out

    def test_verify_audit_requires_argument(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """``verify-audit`` without a path exits with an error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["verify-audit"])

        assert exc_info.value.code == 1
        assert "verify-audit <audit.jsonl>" in capsys.readouterr().out


class TestConfigCommand:
    """Tests for 'director-ai config'."""

    def test_config_default(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``config`` prints the default configuration."""
        main(["config"])
        captured = capsys.readouterr()
        assert "coherence_threshold" in captured.out

    def test_config_profile(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``config --profile`` prints that profile."""
        main(["config", "--profile", "fast"])
        captured = capsys.readouterr()
        assert "coherence_threshold" in captured.out

    def test_config_profile_requires_value(self) -> None:
        """``--profile`` without a value exits with an error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["config", "--profile"])
        assert exc_info.value.code == 1


class TestServeWorkers:
    """Tests for --workers flag on serve command."""

    def _mock_uvicorn(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> list[tuple[tuple[object, ...], dict[str, object]]]:
        """Install a fake uvicorn that records each ``run`` call."""
        calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
        mock_uv = types.ModuleType("uvicorn")
        mock_uv.__dict__["run"] = lambda *a, **kw: calls.append((a, kw))
        monkeypatch.setitem(sys.modules, "uvicorn", mock_uv)
        return calls

    def test_multi_worker_uses_factory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Several workers start uvicorn through the app factory."""
        calls = self._mock_uvicorn(monkeypatch)
        main(["serve", "--workers", "4", "--port", "9877"])
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert args[0] == "director_ai.server:create_app"
        assert kwargs["factory"] is True
        assert kwargs["workers"] == 4
        assert kwargs["port"] == 9877

    def test_single_worker_no_factory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """One worker starts uvicorn with a built app."""
        calls = self._mock_uvicorn(monkeypatch)
        mock_app = object()
        mock_server = types.ModuleType("director_ai.server")
        mock_server.__dict__["create_app"] = lambda config: mock_app
        monkeypatch.setitem(sys.modules, "director_ai.server", mock_server)
        main(["serve", "--port", "9876"])
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert args[0] is mock_app
        assert "factory" not in kwargs
        assert "workers" not in kwargs

    def test_workers_invalid_value(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A non-numeric worker count exits with an error."""
        self._mock_uvicorn(monkeypatch)
        with pytest.raises(SystemExit) as exc_info:
            main(["serve", "--workers", "abc"])
        assert exc_info.value.code == 1

    def test_workers_zero_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Zero workers exit with an error."""
        self._mock_uvicorn(monkeypatch)
        with pytest.raises(SystemExit) as exc_info:
            main(["serve", "--workers", "0"])
        assert exc_info.value.code == 1

    def test_help_shows_stress_test(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The usage lists the stress test."""
        main(["--help"])
        captured = capsys.readouterr()
        assert "stress-test" in captured.out


class TestCLIConfigFromEnv:
    """Tests that CLI commands respect env var overrides."""

    def test_review_uses_env_threshold(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``review`` reads its threshold from the environment."""
        monkeypatch.setenv("DIRECTOR_COHERENCE_THRESHOLD", "0.99")
        monkeypatch.setenv("DIRECTOR_SOFT_LIMIT", "0.99")
        main(["review", "What is 2+2?", "4"])
        captured = capsys.readouterr()
        assert "Approved:" in captured.out

    def test_process_uses_env_config(
        self, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``process`` reads its configuration from the environment."""
        monkeypatch.setenv("DIRECTOR_COHERENCE_THRESHOLD", "0.01")
        main(["process", "What color is the sky?"])
        captured = capsys.readouterr()
        assert "Output:" in captured.out


class TestBenchCommand:
    """Tests for 'director-ai bench'."""

    def test_bench_subcommand_runs(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``bench`` runs a dataset."""
        pytest.importorskip("benchmarks", reason="benchmarks not on sys.path in CI")
        main(["bench", "--dataset", "regression"])
        captured = capsys.readouterr()
        assert "passed" in captured.out

    def test_bench_help_shown(self, capsys: pytest.CaptureFixture[str]) -> None:
        """``bench --help`` prints its usage."""
        main(["--help"])
        captured = capsys.readouterr()
        assert "bench" in captured.out

    def test_bench_invalid_dataset(self, capsys: pytest.CaptureFixture[str]) -> None:
        """An unknown dataset exits with an error."""
        with pytest.raises(SystemExit) as exc_info:
            main(["bench", "--dataset", "nonexistent"])
        assert exc_info.value.code == 1
