# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# © Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - model package campaign runner

"""Run every managed per-model benchmark package stage sequentially."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks._common import RESULTS_ENV
from benchmarks._ragtruth_freshqa_artifacts import (
    RAGTRUTH_FRESHQA_FILES,
    RAGTRUTH_GROUNDED_RESULTS_FILE,
    validate_ragtruth_freshqa_outputs,
)
from benchmarks.model_benchmark_packages import (
    ModelBenchmarkPackage,
    ModelEvidenceItem,
    load_package_manifest,
)
from director_ai.core.scoring._nli_provisioning import _resolve_model_source


@dataclass(frozen=True)
class CampaignRunItem:
    """One concrete model/stage execution in the Vertex campaign."""

    model_alias: str
    runtime_model: str
    scorer_template: str
    stage_id: str
    evidence_id: str
    command: tuple[str, ...]
    output_dir: Path


@dataclass(frozen=True)
class StageResult:
    """Execution and upload outcome for one model/stage item."""

    model_alias: str
    stage_id: str
    evidence_id: str
    returncode: int
    elapsed_seconds: float
    output_dir: str
    uploaded_files: tuple[str, ...]
    error: str = ""


def build_run_items(
    *,
    output_root: Path,
    model_aliases: set[str] | None = None,
    stage_ids: set[str] | None = None,
) -> tuple[CampaignRunItem, ...]:
    """Expand the package manifest into isolated Vertex run items."""
    manifest = load_package_manifest()
    items: list[CampaignRunItem] = []
    for package in manifest.packages:
        if model_aliases is not None and package.model_alias not in model_aliases:
            continue
        for evidence in package.evidence:
            if not evidence.vertex_allowed:
                continue
            if stage_ids is not None and evidence.stage_id not in stage_ids:
                continue
            items.append(_build_run_item(package, evidence, output_root=output_root))
    return tuple(items)


def _build_run_item(
    package: ModelBenchmarkPackage,
    evidence: ModelEvidenceItem,
    *,
    output_root: Path,
) -> CampaignRunItem:
    """Bind a registry entry to its command and stage output location."""
    output_dir = output_root / package.model_alias / evidence.stage_id
    result_path = output_dir / _result_filename(evidence.stage_id)
    model_var = "${DIRECTOR_RESOLVED_NLI_MODEL}"
    commands: dict[str, tuple[str, ...]] = {
        "aggrefact_anchor_vertex": (
            sys.executable,
            "-m",
            "benchmarks.aggrefact_eval",
            "--model",
            model_var,
            "--scorer-template",
            package.template,
            "--threshold",
            "0.46",
            "--save-scores",
            str(result_path),
        ),
        "ragtruth_vertex": (
            sys.executable,
            "benchmarks/run_ragtruth_freshqa.py",
        ),
        "halueval_vertex": (
            sys.executable,
            "-m",
            "benchmarks.e2e_eval",
            "--nli",
            "--nli-model",
            model_var,
            "--max-samples",
            "100",
            "--threshold",
            "0.35",
            "--soft-limit",
            "0.45",
            "--output-json",
            str(result_path),
        ),
        "financebench_vertex": (
            sys.executable,
            "-m",
            "benchmarks.finance_eval",
            "--dataset",
            "financebench",
            "--nli",
            "--model",
            model_var,
        ),
        "legal_contractnli_vertex": (
            sys.executable,
            "-m",
            "benchmarks.legal_eval",
            "--dataset",
            "all",
            "--nli",
            "--model",
            model_var,
        ),
        "medical_mednli_pubmedqa_vertex": (
            sys.executable,
            "-m",
            "benchmarks.medical_eval",
            "--dataset",
            "all",
            "--nli",
            "--model",
            model_var,
        ),
        "patronus_halubench_wire": (
            sys.executable,
            "-m",
            "benchmarks.patronus_halubench_eval",
            "--model",
            model_var,
            "--output-json",
            str(result_path),
        ),
    }
    return CampaignRunItem(
        model_alias=package.model_alias,
        runtime_model=package.runtime_model,
        scorer_template=package.template,
        stage_id=evidence.stage_id,
        evidence_id=evidence.evidence_id,
        command=commands[evidence.stage_id],
        output_dir=output_dir,
    )


def _result_filename(stage_id: str) -> str:
    """Return the primary report name used by the given stage."""
    return {
        "aggrefact_anchor_vertex": "aggrefact_scores.json",
        "ragtruth_vertex": RAGTRUTH_GROUNDED_RESULTS_FILE,
        "halueval_vertex": "e2e_guardrail.json",
        "financebench_vertex": "finance_eval.json",
        "legal_contractnli_vertex": "legal_eval.json",
        "medical_mednli_pubmedqa_vertex": "medical_eval.json",
        "patronus_halubench_wire": "patronus_halubench_eval.json",
    }[stage_id]


def run_campaign(
    *,
    output_root: Path,
    bucket_uri: str,
    prefix: str,
    min_free_gb: float,
    model_aliases: set[str] | None = None,
    stage_ids: set[str] | None = None,
    upload: bool = True,
) -> tuple[StageResult, ...]:
    """Run every selected model package stage and optionally upload outputs."""
    output_root.mkdir(parents=True, exist_ok=True)
    _require_free_disk(output_root, min_free_gb)
    if upload and (not _is_supported_upload_uri(bucket_uri) or not prefix.strip()):
        raise ValueError(
            "upload requires a gs://, file://, or local destination URI "
            "and non-empty prefix"
        )
    items = build_run_items(
        output_root=output_root,
        model_aliases=model_aliases,
        stage_ids=stage_ids,
    )
    results: list[StageResult] = []
    for item in items:
        results.append(
            _run_and_upload_stage(item, output_root, bucket_uri, prefix, upload=upload)
        )
        _require_free_disk(output_root, min_free_gb)
    summary_path = output_root / "campaign_summary.json"
    summary_path.write_text(
        json.dumps([asdict(result) for result in results], indent=2),
        encoding="utf-8",
    )
    if upload:
        _upload_tree(bucket_uri=bucket_uri, prefix=prefix, root=summary_path)
    return tuple(results)


def _run_and_upload_stage(
    item: CampaignRunItem,
    output_root: Path,
    bucket_uri: str,
    prefix: str,
    *,
    upload: bool,
) -> StageResult:
    """Keep each combined benchmark attempt separate from previous results."""
    combined = item.stage_id == "ragtruth_vertex"
    workspace = (
        TemporaryDirectory(prefix=".ragtruth-", dir=output_root)
        if combined
        else nullcontext(item.output_dir)
    )
    with workspace as directory:
        current = Path(directory)
        result = _run_one(replace(item, output_dir=current), output_root=output_root)
        upload_source = current
        if combined:
            metadata = current / "stage_metadata.json"
            artifacts = () if result.returncode else RAGTRUTH_FRESHQA_FILES
            item.output_dir.mkdir(parents=True, exist_ok=True)
            for filename in (*artifacts, metadata.name):
                shutil.copy2(current / filename, item.output_dir / filename)
            if result.returncode:
                upload_source = metadata
        uploaded = (
            _upload_tree(
                bucket_uri=bucket_uri,
                prefix=f"{prefix}/{item.model_alias}/{item.stage_id}",
                root=upload_source,
            )
            if upload
            else ()
        )
    return replace(result, output_dir=str(item.output_dir), uploaded_files=uploaded)


def _run_one(item: CampaignRunItem, *, output_root: Path) -> StageResult:
    """Execute a single subprocess and record its validation outcome."""
    item.output_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["DIRECTOR_SCORER_MODEL"] = item.model_alias
    env["DIRECTOR_NLI_MODEL"] = item.runtime_model
    env["DIRECTOR_SCORER_TEMPLATE"] = item.scorer_template
    env["DIRECTOR_RESOLVED_NLI_MODEL"] = _resolve_model_source(item.runtime_model)
    if item.stage_id == "ragtruth_vertex":
        env[RESULTS_ENV] = str(item.output_dir.resolve())
    env.setdefault("HF_HOME", "/workspace/cache/huggingface")
    env.setdefault("HF_DATASETS_CACHE", "/workspace/cache/hf-datasets")
    env.setdefault("TRANSFORMERS_CACHE", "/workspace/cache/transformers")
    command = tuple(
        env["DIRECTOR_RESOLVED_NLI_MODEL"]
        if part == "${DIRECTOR_RESOLVED_NLI_MODEL}"
        else part
        for part in item.command
    )
    start = time.perf_counter()
    completed = subprocess.run(
        command,
        cwd=Path.cwd(),
        env=env,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - start
    if item.stage_id != "ragtruth_vertex":
        _move_stage_outputs(item.stage_id, item.output_dir)
    validation_error = _validate_stage_output(item)
    returncode = completed.returncode if completed.returncode != 0 else 0
    error = "" if completed.returncode == 0 else f"returncode={completed.returncode}"
    if completed.returncode == 0 and validation_error:
        returncode = 1
        error = validation_error
    metadata = {
        "model_alias": item.model_alias,
        "runtime_model": item.runtime_model,
        "scorer_template": item.scorer_template,
        "resolved_model": env["DIRECTOR_RESOLVED_NLI_MODEL"],
        "stage_id": item.stage_id,
        "evidence_id": item.evidence_id,
        "command": list(command),
        "returncode": returncode,
        "elapsed_seconds": elapsed,
        "disk_free_gb": _free_gb(output_root),
        "validation_error": validation_error,
    }
    if item.stage_id == "ragtruth_vertex" and returncode == 0:
        metadata["artifact_sha256"] = {
            name: hashlib.sha256((item.output_dir / name).read_bytes()).hexdigest()
            for name in RAGTRUTH_FRESHQA_FILES
        }
    (item.output_dir / "stage_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return StageResult(
        model_alias=item.model_alias,
        stage_id=item.stage_id,
        evidence_id=item.evidence_id,
        returncode=returncode,
        elapsed_seconds=elapsed,
        output_dir=str(item.output_dir),
        uploaded_files=(),
        error=error,
    )


def _validate_stage_output(item: CampaignRunItem) -> str:
    """Return a diagnostic for missing or unusable benchmark evidence."""
    if item.stage_id == "ragtruth_vertex":
        return validate_ragtruth_freshqa_outputs(item.output_dir)
    if item.stage_id != "aggrefact_anchor_vertex":
        return ""
    result_path = item.output_dir / _result_filename(item.stage_id)
    if not result_path.exists():
        return f"{item.stage_id}: missing result file {result_path}"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    score = float(result.get("global_balanced_accuracy", 0.0))
    if item.model_alias == "balanced-default" and score < 0.70:
        return (
            "balanced-default AggreFact evidence below quality gate: "
            f"{score:.3f} < 0.700"
        )
    predictions = result.get("predictions", [])
    if predictions:
        majority = max(predictions.count(0), predictions.count(1)) / len(predictions)
        if majority > 0.95:
            return (
                f"{item.stage_id}: collapsed predictions; majority share "
                f"{majority:.3f} > 0.950"
            )
    return ""


def _move_stage_outputs(stage_id: str, output_dir: Path) -> None:
    """Collect the named result for stages with a legacy output location."""
    candidate = Path("benchmarks/results") / _result_filename(stage_id)
    target = output_dir / candidate.name
    if candidate.is_file() and candidate.resolve() != target.resolve():
        shutil.move(str(candidate), target)


def _artifact_paths(root: Path) -> Iterator[tuple[Path, Path]]:
    """Yield an individual artifact or all artifacts under a run directory."""
    if root.is_file():
        yield root, Path(root.name)
    else:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                yield path, path.relative_to(root)


def _upload_tree(*, bucket_uri: str, prefix: str, root: Path) -> tuple[str, ...]:
    """Upload the selected stage artifacts or one result to the destination."""
    if bucket_uri.startswith("file://") or "://" not in bucket_uri:
        return _copy_tree_to_local_destination(
            destination_uri=bucket_uri,
            prefix=prefix,
            root=root,
        )
    if not bucket_uri.startswith("gs://"):
        raise ValueError(f"unsupported upload destination URI: {bucket_uri!r}")
    from google.cloud import storage

    bucket_name = bucket_uri.removeprefix("gs://").strip("/")
    clean_prefix = prefix.strip("/")
    bucket = storage.Client().bucket(bucket_name)
    uploaded: list[str] = []
    for path, rel in _artifact_paths(root):
        blob_name = f"{clean_prefix}/{rel.as_posix()}"
        bucket.blob(blob_name).upload_from_filename(str(path))
        uploaded.append(f"gs://{bucket_name}/{blob_name}")
    return tuple(uploaded)


def _copy_tree_to_local_destination(
    *,
    destination_uri: str,
    prefix: str,
    root: Path,
) -> tuple[str, ...]:
    """Copy the selected artifacts into the local upload destination."""
    destination_root = _local_destination_path(destination_uri)
    clean_prefix = prefix.strip("/")
    uploaded: list[str] = []
    for path, rel in _artifact_paths(root):
        target = destination_root / clean_prefix / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        uploaded.append(target.resolve().as_uri())
    return tuple(uploaded)


def _local_destination_path(destination_uri: str) -> Path:
    """Resolve the location of a local upload destination."""
    if destination_uri.startswith("file://"):
        return Path(destination_uri.removeprefix("file://")).expanduser()
    return Path(destination_uri).expanduser()


def _is_supported_upload_uri(destination_uri: str) -> bool:
    """Accept the object store and local destinations implemented by the runner."""
    return (
        destination_uri.startswith("gs://")
        or destination_uri.startswith("file://")
        or "://" not in destination_uri
    )


def _free_gb(path: Path) -> float:
    """Return the filesystem's free capacity in GiB."""
    usage = shutil.disk_usage(path)
    return usage.free / 1024**3


def _require_free_disk(path: Path, min_free_gb: float) -> None:
    """Refuse an execution when free space falls below its floor."""
    free = _free_gb(path)
    if free < min_free_gb:
        raise RuntimeError(
            f"free disk below threshold: {free:.1f} GiB < {min_free_gb:.1f} GiB",
        )


def _parse_csv(raw: str) -> set[str] | None:
    """Parse an optional command-line selection set."""
    values = {part.strip() for part in raw.split(",") if part.strip()}
    return values or None


def _summarise(results: Iterable[StageResult]) -> int:
    """Print stage outcomes and flag any failed execution."""
    failures = [result for result in results if result.returncode != 0]
    print(json.dumps([asdict(result) for result in results], indent=2))
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    """Run the requested campaign and return its process status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("/workspace/output"))
    parser.add_argument(
        "--upload-uri",
        default=os.environ.get("DIRECTOR_BENCH_UPLOAD_URI", ""),
        help=(
            "Artefact destination root. Supports gs://, file://, or a local "
            "path. Overrides --bucket when provided."
        ),
    )
    parser.add_argument("--bucket", default=os.environ.get("DIRECTOR_BENCH_BUCKET", ""))
    parser.add_argument("--prefix", default=os.environ.get("DIRECTOR_BENCH_PREFIX", ""))
    parser.add_argument("--model-aliases", default="")
    parser.add_argument("--stage-ids", default="")
    parser.add_argument("--min-free-gb", type=float, default=25.0)
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help="Run locally and keep outputs on disk without uploading artefacts.",
    )
    args = parser.parse_args(argv)

    upload_uri = args.upload_uri or args.bucket
    if not args.no_upload and not _is_supported_upload_uri(upload_uri):
        raise SystemExit(
            "--upload-uri, --bucket, or DIRECTOR_BENCH_UPLOAD_URI must be "
            "a gs://, file://, or local destination"
        )
    if not args.no_upload and not args.prefix.strip():
        raise SystemExit("--prefix or DIRECTOR_BENCH_PREFIX is required")
    results = run_campaign(
        output_root=args.output_root,
        bucket_uri=upload_uri,
        prefix=args.prefix,
        min_free_gb=args.min_free_gb,
        model_aliases=_parse_csv(args.model_aliases),
        stage_ids=_parse_csv(args.stage_ids),
        upload=not args.no_upload,
    )
    return _summarise(results)


if __name__ == "__main__":
    raise SystemExit(main())
