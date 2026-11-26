# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — source-bound native strict Python typing snapshots
"""Capture native MyPy errors from all maintained Python and stub files."""

from __future__ import annotations

import configparser
import hashlib
import io
import json
import math
import os
import re
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

from tools import quality_ratchet_python_engine, quality_ratchet_typing_protocol
from tools.ci_workflow_inventory import object_mapping
from tools.quality_ratchet_contracts import (
    SCHEMA,
    Finding,
    Snapshot,
    parse_snapshot,
    snapshot_payload,
)
from tools.quality_ratchet_inventory import (
    GENERATED_PYTHON,
    PYTHON_ROOTS,
    hash_sources,
    python_sources,
    source_path,
)
from tools.quality_ratchet_python_engine import (
    PROBE_CODE,
    PYTHON_ARTEFACTS,
    probed_engine,
    running_engine,
)
from tools.quality_ratchet_typing_protocol import (
    parse_typing_environment,
    parse_typing_result,
)

TYPING_CONFIGURATIONS = (
    "pyproject.toml",
    "requirements/ci-dev.txt",
    "requirements/ci-types.txt",
)
PYTHON_TYPING_CONFIGURATIONS = (
    *TYPING_CONFIGURATIONS,
    "requirements/quality-protobuf.txt",
)
GENERATED_MODULES = frozenset(
    {
        "director_ai.director_pb2",
        "director_ai.director_pb2_grpc",
        "director_ai.proto.director.v1.director_pb2",
        "director_ai.proto.director.v1.director_pb2_grpc",
    }
)
TYPING_FLAGS = (
    "--strict",
    "--python-version=3.11",
    "--no-incremental",
    "--output=json",
    "--no-error-summary",
    "--no-color-output",
)
MYPY_COMMAND = ("-I", "-B", "-m", "mypy")
ENVIRONMENT_CODE = """
import importlib.metadata as metadata
import json
import os
import sys
from pathlib import Path

from mypy.pyinfo import getsearchdirs

repository = Path.cwd().resolve()
roots = (
    ("repository", repository),
    ("environment", Path(sys.prefix).resolve()),
    ("base", Path(sys.base_prefix).resolve()),
)

def portable_path(value):
    path = Path(value).resolve()
    for scope, root in roots:
        if path.is_relative_to(root):
            return [scope, path.relative_to(root).as_posix()]
    return ["absolute", str(path)]

mypy_roots = [path for path in os.environ.get("MYPYPATH", "").split(os.pathsep) if path]
interpreter_paths, site_paths = getsearchdirs()
print(json.dumps({
    "python": list(sys.version_info[:3]),
    "isolated": bool(
        sys.flags.isolated
        and sys.flags.ignore_environment
        and sys.flags.no_user_site
        and sys.flags.safe_path
    ),
    "search_path": [
        portable_path(path)
        for path in [str(repository), *mypy_roots, *interpreter_paths, *site_paths]
    ],
    "packages": sorted({
        (package.metadata["Name"], package.version)
        for package in metadata.distributions()
    }),
}))
"""
STRICT_OPTIONS = {
    "warn_unused_configs": True,
    "disallow_any_generics": True,
    "disallow_subclassing_any": True,
    "disallow_untyped_calls": True,
    "disallow_untyped_defs": True,
    "disallow_incomplete_defs": True,
    "check_untyped_defs": True,
    "disallow_untyped_decorators": True,
    "warn_redundant_casts": True,
    "warn_unused_ignores": True,
    "warn_return_any": True,
    "implicit_reexport": False,
    "strict_equality": True,
    "strict_bytes": True,
    "extra_checks": True,
}


def _option(value: object) -> str:
    """Encode an original native configuration value without implicit coercions."""
    if type(value) is bool:
        return "true" if value else "false"
    if isinstance(value, str) and not any(c in value for c in "\r\n\x00"):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return ",".join(_option(item) for item in value)
    raise ValueError("Unsupported original MyPy configuration value")


def _configuration(root: Path) -> str:
    """Retain original settings while removing maintained-module error masking."""
    original = tomllib.loads(source_path(root, "pyproject.toml").read_text())
    settings = object_mapping(object_mapping(original.get("tool")).get("mypy"))
    overrides = settings.pop("overrides", [])
    if settings.get("strict") is not True:
        raise ValueError("Original MyPy configuration does not require strict typing")
    settings["ignore_missing_imports"] = False
    settings["ignore_errors"] = False
    settings["follow_imports"] = "normal"
    settings["disable_error_code"] = []
    settings.update(STRICT_OPTIONS)
    config = configparser.ConfigParser(interpolation=None)
    config["mypy"] = {name: _option(value) for name, value in settings.items()}
    if not isinstance(overrides, list):
        raise ValueError("Invalid original MyPy override list")
    for raw in overrides:
        item = object_mapping(raw)
        modules = item.pop("module", None)
        names = [modules] if isinstance(modules, str) else modules
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or not name for name in names)
        ):
            raise ValueError("Invalid original MyPy module identity")
        module_names = [_option(name) for name in names]
        if any(
            re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.*]*|\*", name) is None
            for name in module_names
        ):
            raise ValueError("Invalid original MyPy module pattern")
        generated = set(module_names).issubset(GENERATED_MODULES)
        if not generated:
            item["ignore_errors"] = False
            item["disable_error_code"] = []
            for name, value in STRICT_OPTIONS.items():
                if name in item:
                    item[name] = value
            if "strict" in item:
                item["strict"] = True
        if item.get("follow_imports") in ("skip", "silent"):
            item["follow_imports"] = "normal"
        section = "mypy-" + ",".join(module_names)
        if section in config:
            raise ValueError("Repeated original MyPy override identity")
        config[section] = {name: _option(value) for name, value in item.items()}
    output = io.StringIO()
    config.write(output)
    return output.getvalue()


def _compiler_environment(root: Path) -> dict[str, str]:
    """Build the native typing environment with repository-owned import roots.

    Parameters
    ----------
    root : Path
        Selected repository whose imports the native compiler must inspect.

    Returns
    -------
    dict of str and str
        Process environment with explicit MyPy roots and no ambient PYTHONPATH.
    """
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    environment["MYPYPATH"] = os.pathsep.join(
        str(root / directory) for directory in ("src", "packages")
    )
    return environment


def _run(
    argv: list[str], root: Path, deadline: float, environment: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run a native process within the remaining whole-analysis deadline."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ValueError("Native typing analysis exhausted its whole deadline")
    return subprocess.run(
        argv,
        cwd=root,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
        timeout=remaining,
    )


def _environment(
    root: Path, python: str, deadline: float, environment: dict[str, str]
) -> object:
    """Capture actual compiler and interpreter identity within the whole deadline."""
    version = _run([python, *MYPY_COMMAND, "--version"], root, deadline, environment)
    installed = _run(
        [python, "-I", "-B", "-c", ENVIRONMENT_CODE], root, deadline, environment
    )
    return parse_typing_environment(version, installed)


def _engine(
    root: Path, python: str, deadline: float, environment: dict[str, str]
) -> tuple[str, str]:
    """Check both interpreters of the profile against the verified build.

    The running interpreter and the one that runs MyPy are checked against the
    same platform's :data:`PYTHON_ARTEFACTS` entry, as the notebook profile
    checks them, so on one host they pass only as the same verified build.
    """
    platform, binary = running_engine()
    probed_engine(
        _run([python, "-I", "-B", "-c", PROBE_CODE], root, deadline, environment)
    )
    return platform, binary


def _engine_files() -> tuple[Path, ...]:
    """Return the modules whose bytes define this profile's analysis."""
    return tuple(
        Path(path)
        for path in (
            __file__,
            quality_ratchet_python_engine.__file__,
            quality_ratchet_typing_protocol.__file__,
        )
    )


def _file_digest(path: Path) -> str:
    """Return the SHA-256 of one engine module's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyse_python_typing(
    root: Path, python: str, *, timeout: float
) -> tuple[Snapshot, str, str]:
    """Analyse every maintained Python/stub file using the actual strict compiler.

    Parameters
    ----------
    root : Path
        Actual selected Git source repository, including pending source additions.
    python : str
        Interpreter with the pinned MyPy and actual declared typing environment.
    timeout : float
        Positive finite deadline for the entire native analysis, in seconds.

    Returns
    -------
    tuple[Snapshot, str, str]
        Original error identities bound to complete Python/stub source bytes,
        the engine's platform and its verified interpreter binary digest.
        Notebook typing needs its separate native profile; this profile does not
        claim to type-check notebook JSON or the whole repository.

    Raises
    ------
    ValueError, OSError, subprocess.SubprocessError
        If an interpreter differs from its verified artefact, or native process,
        configuration, syntax, source, engine or environment is unqualified,
        incomplete or changed during analysis.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Native quality deadline must be positive and finite")
    deadline = time.monotonic() + timeout
    root = root.resolve(strict=True)
    inventory = python_sources(root)
    paths = tuple(path for path in inventory if Path(path).suffix != ".ipynb")
    if not paths:
        raise ValueError("Native typing source inventory is empty")
    sources = hash_sources(root, paths)
    hashes = hash_sources(root, PYTHON_TYPING_CONFIGURATIONS)
    configuration = _configuration(root)
    environment = _compiler_environment(root)
    platform, binary = _engine(root, python, deadline, environment)
    installed = _environment(root, python, deadline, environment)
    engine_files = _engine_files()
    engine = tuple(_file_digest(path) for path in engine_files)
    identity = hashlib.sha256(
        json.dumps(
            {
                "profile": "python-types",
                "snapshot_schema": SCHEMA,
                "flags": TYPING_FLAGS,
                "configuration": configuration,
                "configuration_hashes": hashes,
                "import_roots": ["src", "packages"],
                "compiler_command": MYPY_COMMAND,
                "environment": installed,
                "source_roots": PYTHON_ROOTS,
                "generated_paths": GENERATED_PYTHON,
                "generated_modules": sorted(GENERATED_MODULES),
                "engine": engine,
                "artefacts": {"engine": PYTHON_ARTEFACTS},
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    main = tuple(path for path in paths if Path(path).name != "setup.py")
    setups = tuple((path,) for path in paths if Path(path).name == "setup.py")
    cohorts = ((main,) if main else ()) + setups
    findings: set[Finding] = set()
    advisories: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="quality-types-") as directory:
        temporary = Path(directory)
        config = temporary / "mypy.ini"
        config.write_text(configuration)
        for cohort in cohorts:
            result = _run(
                [
                    python,
                    *MYPY_COMMAND,
                    *TYPING_FLAGS,
                    "--config-file",
                    str(config),
                    "--cache-dir",
                    str(temporary / "cache"),
                    "--",
                    *cohort,
                ],
                root,
                deadline,
                environment,
            )
            original, information = parse_typing_result(
                result, root, sources, identity, config, configuration
            )
            findings.update(original)
            advisories.update(information)
    if (
        python_sources(root) != inventory
        or hash_sources(root, paths) != sources
        or hash_sources(root, PYTHON_TYPING_CONFIGURATIONS) != hashes
        or _environment(root, python, deadline, environment) != installed
        or tuple(_file_digest(path) for path in engine_files) != engine
        or _engine(root, python, deadline, environment) != (platform, binary)
    ):
        raise ValueError(
            "Typing source, configuration, engine or environment changed during analysis"
        )
    snapshot = parse_snapshot(
        snapshot_payload(
            Snapshot(
                "python-types",
                identity,
                sources,
                tuple(findings),
                True,
                tuple(sorted(advisories)),
            )
        )
    )
    return snapshot, platform, binary


def capture_python_typing(
    root: Path, python: str, *, timeout: float = 120.0
) -> Snapshot:
    """Analyse every maintained Python/stub file using the actual strict compiler.

    Parameters
    ----------
    root : Path
        Actual selected Git source repository, including pending source additions.
    python : str
        Interpreter with the pinned MyPy and actual declared typing environment.
    timeout : float
        Positive finite deadline for the entire native analysis, in seconds.

    Returns
    -------
    Snapshot
        Original error identities bound to complete Python/stub source bytes.

    Raises
    ------
    ValueError, OSError, subprocess.SubprocessError
        As :func:`analyse_python_typing` raises them.
    """
    return analyse_python_typing(root, python, timeout=timeout)[0]
