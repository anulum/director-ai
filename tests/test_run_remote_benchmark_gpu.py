# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — GPU benchmark launcher contract tests
"""Safety and rendering tests for the generic JarvisLabs benchmark runner.

The runner's one cost-critical job is that a finished or failed run never leaves
a paid GPU running. These tests exercise ``destroy_instance``'s retry +
verify-at-source contract with plain protocol-preserving fakes (no mocks), so
the exact leak that once happened — ``destroy()`` raising a transient network
error while the instance kept running — is provably caught.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

import tools.run_kimi_redteam_gpu as legacy_runner
import tools.run_remote_benchmark_gpu as runner


class _Listed:
    """Minimal stand-in for a JarvisLabs instance in a ``get_instances`` list."""

    def __init__(self, machine_id: str) -> None:
        self.machine_id = machine_id


def _lister(live: set[str]) -> Callable[[], list[_Listed]]:
    """Return a ``list_instances`` callable reporting whatever is in *live*."""

    def _list() -> list[_Listed]:
        return [_Listed(mid) for mid in sorted(live)]

    return _list


class _FakeInstance:
    """A JarvisLabs instance whose ``destroy()`` behaviour is scriptable.

    *live* is the shared at-source registry the lister reads. ``destroy()``
    removes ``machine_id`` from it once ``destroy_calls`` reaches *removes_after*
    (modelling the server-side teardown) and raises *raise_times* times first
    (modelling a transient client-side network error). The removal happens even
    when the call raises, reproducing the real leak shape: the API tore the GPU
    down but the client saw only ``RemoteDisconnected``.
    """

    def __init__(
        self,
        machine_id: str,
        *,
        live: set[str],
        raise_times: int = 0,
        removes_after: int = 1,
    ) -> None:
        self.machine_id = machine_id
        self._live = live
        self._live.add(machine_id)
        self._raise_times = raise_times
        self._removes_after = removes_after
        self.destroy_calls = 0

    def destroy(self) -> str:
        self.destroy_calls += 1
        if self.destroy_calls >= self._removes_after:
            self._live.discard(self.machine_id)
        if self.destroy_calls <= self._raise_times:
            raise ConnectionError("RemoteDisconnected: Remote end closed connection")
        return "destroyed"


def _no_sleep(_seconds: float) -> None:
    """Backoff stub so the retry loop never actually waits."""


def test_benchmark_uses_the_legacy_sdk_import_boundary(tmp_path: Path) -> None:
    """Provision and verify teardown through an actual optional package import."""
    package = tmp_path / "jlclient"
    package.mkdir()
    (package / "__init__.py").write_text(
        '"""Optional provider fixture."""', encoding="utf-8"
    )
    provider = package / "jarvisclient.py"
    provider.write_text(
        """token = None
created = []
live = []

class Instance:
    machine_id = "708"
    status = "Starting"
    ssh_str = ""

    @classmethod
    def create(cls, instance_type, **options):
        created.append((instance_type, options))
        instance = cls()
        live.append(instance)
        return instance

    def _refresh(self):
        self.status = "Running"
        self.ssh_str = "ssh -p 2222 root@benchmark.invalid"

    def destroy(self):
        live.remove(self)

class User:
    @staticmethod
    def get_instances():
        return list(live)
""",
        encoding="utf-8",
    )
    script = """from pathlib import Path
import sys

from tools import run_remote_benchmark_gpu as runner
from jlclient import jarvisclient as provider

assert Path(provider.__file__).resolve() == Path(sys.argv[1]).resolve()
instance = runner.provision("A30", 20, "local-token")
assert provider.created == [
    (
        "GPU",
        {
            "gpu_type": "A30",
            "template": "pytorch",
            "num_gpus": 1,
            "storage": 20,
            "name": "director-ai-remote-benchmark",
            "is_reserved": True,
            "duration": "hour",
            "region": runner.NOIDA_REGION,
        },
    )
]
assert provider.token == "local-token"
assert instance.ssh_str == "ssh -p 2222 root@benchmark.invalid"
assert runner.destroy_instance(instance)
assert provider.User.get_instances() == []
"""
    project = Path(__file__).resolve().parents[1]
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(tmp_path), str(project))),
    }
    subprocess.run(
        [sys.executable, "-P", "-c", script, str(provider)],
        cwd=project,
        env=environment,
        capture_output=True,
        check=True,
        timeout=20,
    )


def test_live_machine_ids_reads_ids_at_source() -> None:
    """Read both machine identifiers from the legacy account listing."""
    live = {"111", "222"}
    assert runner._live_machine_ids(_lister(live)) == {"111", "222"}


def test_destroy_confirmed_on_first_attempt() -> None:
    """Confirm teardown as soon as the machine disappears from the listing."""
    live: set[str] = set()
    inst = _FakeInstance("777", live=live)

    ok = runner.destroy_instance(inst, list_instances=_lister(live), sleep=_no_sleep)

    assert ok is True
    assert inst.destroy_calls == 1
    assert "777" not in live


def test_transient_error_but_instance_actually_gone_is_success() -> None:
    """The exact leak scenario: destroy() raises yet the GPU really tore down."""
    live: set[str] = set()
    inst = _FakeInstance("449486", live=live, raise_times=1, removes_after=1)

    ok = runner.destroy_instance(inst, list_instances=_lister(live), sleep=_no_sleep)

    # destroy() raised, but the at-source re-check proves it is gone -> success.
    assert ok is True
    assert inst.destroy_calls == 1
    assert "449486" not in live


def test_silent_success_that_did_not_tear_down_is_retried() -> None:
    """destroy() returns normally but the GPU is still live -> retry until gone."""
    live: set[str] = set()
    inst = _FakeInstance("333", live=live, raise_times=0, removes_after=2)

    ok = runner.destroy_instance(inst, list_instances=_lister(live), sleep=_no_sleep)

    assert ok is True
    assert inst.destroy_calls == 2
    assert "333" not in live


def test_persistent_leak_returns_false_and_logs_critical(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Report a machine that remains live after every teardown attempt."""
    live: set[str] = set()
    inst = _FakeInstance("leaky", live=live, removes_after=99)

    with caplog.at_level("CRITICAL"):
        ok = runner.destroy_instance(
            inst, list_instances=_lister(live), retries=3, sleep=_no_sleep
        )

    assert ok is False
    assert inst.destroy_calls == 3
    assert "leaky" in live
    assert any("LEAKED GPU" in rec.message for rec in caplog.records)


def test_unverifiable_liveness_check_fails_closed() -> None:
    """If the at-source check itself errors, assume leaked (never false-clear)."""
    live: set[str] = set()
    inst = _FakeInstance("904", live=live, removes_after=1)

    def _broken_lister() -> list[_Listed]:
        raise ConnectionError("cannot reach JarvisLabs to verify")

    ok = runner.destroy_instance(
        inst, list_instances=_broken_lister, retries=2, sleep=_no_sleep
    )

    assert ok is False
    assert inst.destroy_calls == 2


def _wire_main(monkeypatch: pytest.MonkeyPatch, *, teardown_ok: bool) -> None:
    """Stub provision/run/download/destroy so main() runs without a real GPU."""

    class _Inst:
        ssh_str = "ssh -p 22 root@host"
        machine_id = "m1"

    monkeypatch.setenv("JARVISLABS_TOKEN", "x" * 43)
    monkeypatch.setattr(runner, "provision", lambda *a, **k: _Inst())
    monkeypatch.setattr(runner, "run_benchmark", lambda *a, **k: None)
    monkeypatch.setattr(runner, "download_artefact", lambda *a, **k: None)
    monkeypatch.setattr(runner, "destroy_instance", lambda inst: teardown_ok)


def test_main_returns_zero_on_confirmed_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Return success after the benchmark and confirmed teardown."""
    _wire_main(monkeypatch, teardown_ok=True)
    assert runner.main(["--script", "benchmarks/example.py"]) == 0


def test_main_returns_three_when_teardown_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report an unconfirmed teardown through the command exit code."""
    _wire_main(monkeypatch, teardown_ok=False)
    assert runner.main(["--script", "benchmarks/example.py"]) == 3


def test_main_returns_two_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse provisioning when no account token is configured."""
    monkeypatch.delenv("JARVISLABS_TOKEN", raising=False)
    assert runner.main(["--script", "benchmarks/example.py"]) == 2


def test_neutral_runner_requires_explicit_benchmark_script() -> None:
    """Require the neutral launcher to name its benchmark script."""
    with pytest.raises(SystemExit) as excinfo:
        runner.main([])

    assert excinfo.value.code == 2


def test_legacy_command_shim_supplies_only_missing_audit_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Supply legacy defaults only when the caller omits them."""
    calls: list[list[str]] = []

    def capture(argv: list[str]) -> int:
        """Record how the old command delegates to the neutral launcher."""
        calls.append(argv)
        return 0

    monkeypatch.setattr(legacy_runner, "_main", capture)

    assert legacy_runner.main(["--tag", "v3.18.1"]) == 0
    assert calls == [
        [
            "--tag",
            "v3.18.1",
            "--script",
            "benchmarks/kimi_redteam_reproduction.py",
            "--out",
            "kimi_redteam_reproduction.json",
        ]
    ]

    explicit = ["--script", "benchmarks/other.py", "--out", "other.json"]
    assert legacy_runner._legacy_argv(explicit) == explicit


def test_main_passes_validated_remote_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass validated requirements to the benchmark launcher."""

    class _Inst:
        ssh_str = "ssh -p 22 root@host"
        machine_id = "m1"

    calls: list[tuple[str, ...]] = []
    monkeypatch.setenv("JARVISLABS_TOKEN", "x" * 43)
    monkeypatch.setattr(runner, "provision", lambda *a, **k: _Inst())
    monkeypatch.setattr(
        runner,
        "run_benchmark",
        lambda _ssh, _tag, _script, deps: calls.append(deps),
    )
    monkeypatch.setattr(runner, "download_artefact", lambda *a, **k: None)
    monkeypatch.setattr(runner, "destroy_instance", lambda inst: True)

    result = runner.main(
        [
            "--script",
            "benchmarks/example.py",
            "--remote-deps",
            "datasets",
            "pandas>=2,<3",
            "httpx[http2]>=0.27",
        ]
    )

    assert result == 0
    assert calls == [("datasets", "pandas<3,>=2", "httpx[http2]>=0.27")]


@pytest.mark.parametrize(
    "requirement",
    ["--index-url=https://attacker.invalid", "datasets; touch /tmp/pwn", ""],
)
def test_remote_dependency_rejects_non_requirement_input(requirement: str) -> None:
    """Reject inputs outside the declared package requirement format."""
    with pytest.raises(argparse.ArgumentTypeError):
        runner._remote_dependency(requirement)


def test_ssh_parts_extracts_port_and_host() -> None:
    """Read the destination and respect an explicit SSH port."""
    assert runner._ssh_parts("ssh -p 2222 root@1.2.3.4") == ("2222", "root@1.2.3.4")
    assert runner._ssh_parts("ssh root@1.2.3.4") == ("22", "root@1.2.3.4")


def test_rendered_remote_script_records_provenance() -> None:
    """Use the resolved checkout revision in the benchmark artifact."""
    script = runner._render_remote_script("v3.18.1", "benchmarks/foo.py")

    # exact cloned commit is resolved and passed through for artefact provenance
    assert "git rev-parse HEAD" in script
    assert '--git-sha "$GIT_SHA"' in script
    # tag + script placeholders are fully substituted, none left dangling
    assert "--branch v3.18.1 " in script
    assert "benchmarks/foo.py --out" in script
    assert "/home/director-ai/benchmark_result.json" in script
    assert "KIMI" not in script
    assert "__TAG__" not in script
    assert "__SCRIPT__" not in script
    assert "__REMOTE_DEPS__" not in script


def test_rendered_remote_script_shell_quotes_extra_dependencies() -> None:
    """Keep paths and requirement markers intact in the rendered command."""
    deps = (
        runner._remote_dependency("datasets"),
        runner._remote_dependency('importlib-metadata; python_version < "3.12"'),
    )

    script = runner._render_remote_script(
        "release candidate",
        "benchmarks/red team.py",
        deps,
    )

    assert "--branch 'release candidate' " in script
    assert "python 'benchmarks/red team.py' --out" in script
    assert "requests datasets 'importlib-metadata; python_version < \"3.12\"'" in script
