# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Fine-tuning storage isolation

"""Exercise fine-tuning storage paths through the application factory."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from director_ai.core.config import DirectorConfig


def _build_app(models_dir: str = "") -> None:
    """Mount the actual fine-tuning router without starting a worker."""
    from director_ai.server import create_app

    app = create_app(DirectorConfig(use_nli=False, finetune_models_dir=models_dir))
    assert app.state.router_mounts["finetune"] == "mounted"


def _assert_model_store(directory: Path) -> None:
    """Check that the real router created its persistent and upload stores."""
    assert (directory / "finetune_jobs.sqlite3").is_file()
    assert (directory / "_uploads").is_dir()


@pytest.fixture(scope="module")
def checkout_default_store(_isolated_finetune_models: Path) -> Path:
    """Mount a shared test app from the checkout before function fixtures run."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(Path(__file__).resolve().parents[1])
        _build_app()
    return _isolated_finetune_models


def test_implicit_model_store_is_isolated_in_checkout(
    checkout_default_store: Path,
) -> None:
    """Module-scoped server setup writes to its pytest-managed directory."""
    _assert_model_store(checkout_default_store)


def test_explicit_model_store_keeps_configured_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicitly configured location takes precedence under the harness."""
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    models = tmp_path / "configured"
    _build_app(str(models))
    _assert_model_store(models)


def test_implicit_model_store_uses_disposable_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A test in a disposable working directory exercises the native default."""
    monkeypatch.chdir(tmp_path)
    _build_app()
    _assert_model_store(tmp_path / "director-models")


def test_nested_basetemp_preserves_the_native_default(tmp_path: Path) -> None:
    """A checkout-local pytest temp root still supports the CWD default."""
    checkout = tmp_path / "checkout"
    tests = checkout / "tests"
    tests.mkdir(parents=True)
    config = checkout / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")

    source_test = Path(__file__).resolve()
    shutil.copyfile(source_test.with_name("conftest.py"), tests / "conftest.py")
    nested_test = tests / source_test.name
    shutil.copyfile(source_test, nested_test)
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("PYTEST_", "COVERAGE_"))
    }
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    env["PYTHONPATH"] = str(source_test.parents[1] / "src")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(config),
            "--basetemp",
            str(checkout / "pytest-tmp"),
            "-q",
            str(nested_test)
            + "::test_implicit_model_store_uses_disposable_working_directory",
        ],
        cwd=checkout,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert not (checkout / "director-models").exists()
