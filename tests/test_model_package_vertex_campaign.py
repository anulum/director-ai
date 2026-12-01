# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# © Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI - model package campaign tests
"""Exercise model package execution, evidence validation, and local uploads."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from benchmarks import model_package_vertex_campaign as campaign
from benchmarks._ragtruth_freshqa_artifacts import (
    RAGTRUTH_FRESHQA_FILES,
    validate_ragtruth_freshqa_outputs,
)
from benchmarks.credibility_campaign import CAMPAIGN_PATH, load_campaign
from benchmarks.model_package_vertex_campaign import (
    _result_filename,
    _upload_tree,
    _validate_stage_output,
    build_run_items,
)


def test_campaign_expands_all_public_vertex_package_stages(tmp_path: Path) -> None:
    """Expand all allowed benchmark stages for all three model aliases."""
    items = build_run_items(output_root=tmp_path)

    assert len(items) == 21
    assert {item.model_alias for item in items} == {
        "balanced-default",
        "deberta-small",
        "deberta-large-nli",
    }
    assert {item.stage_id for item in items} == {
        "aggrefact_anchor_vertex",
        "ragtruth_vertex",
        "halueval_vertex",
        "financebench_vertex",
        "legal_contractnli_vertex",
        "medical_mednli_pubmedqa_vertex",
        "patronus_halubench_wire",
    }


def test_campaign_commands_pass_resolved_model_to_model_sensitive_runners(
    tmp_path: Path,
) -> None:
    """Bind model-sensitive command arguments before launching a stage."""
    items = build_run_items(output_root=tmp_path)
    commands = {
        item.stage_id: item.command
        for item in items
        if item.model_alias == "balanced-default"
    }

    assert "--model" in commands["aggrefact_anchor_vertex"]
    assert "--scorer-template" in commands["aggrefact_anchor_vertex"]
    template_index = commands["aggrefact_anchor_vertex"].index("--scorer-template")
    assert commands["aggrefact_anchor_vertex"][template_index + 1] == "factcg"
    assert "--nli-model" in commands["halueval_vertex"]
    assert "--model" in commands["financebench_vertex"]
    assert "--model" in commands["legal_contractnli_vertex"]
    assert "--model" in commands["medical_mednli_pubmedqa_vertex"]
    assert "--model" in commands["patronus_halubench_wire"]
    assert commands["ragtruth_vertex"] == (
        "/usr/bin/python3",
        "benchmarks/run_ragtruth_freshqa.py",
    ) or commands["ragtruth_vertex"][:2] == (
        commands["ragtruth_vertex"][0],
        "benchmarks/run_ragtruth_freshqa.py",
    )


def test_campaign_filters_are_applied(tmp_path: Path) -> None:
    """Select only requested model and stage combinations."""
    items = build_run_items(
        output_root=tmp_path,
        model_aliases={"deberta-small"},
        stage_ids={"financebench_vertex", "patronus_halubench_wire"},
    )

    assert [(item.model_alias, item.stage_id) for item in items] == [
        ("deberta-small", "financebench_vertex"),
        ("deberta-small", "patronus_halubench_wire"),
    ]


def test_campaign_item_carries_registry_scorer_template(tmp_path: Path) -> None:
    """Carry the scorer template registered for each selected model."""
    items = build_run_items(
        output_root=tmp_path,
        model_aliases={"balanced-default", "deberta-small"},
        stage_ids={"aggrefact_anchor_vertex"},
    )

    assert [(item.model_alias, item.scorer_template) for item in items] == [
        ("balanced-default", "factcg"),
        ("deberta-small", "sequence-pair"),
    ]


def test_aggrefact_quality_gate_rejects_collapsed_default_output(
    tmp_path: Path,
) -> None:
    """Reject the default model when its performance misses the quality gate."""
    item = build_run_items(
        output_root=tmp_path,
        model_aliases={"balanced-default"},
        stage_ids={"aggrefact_anchor_vertex"},
    )[0]
    item.output_dir.mkdir(parents=True)
    (item.output_dir / _result_filename(item.stage_id)).write_text(
        json.dumps(
            {
                "global_balanced_accuracy": 0.52,
                "predictions": [1] * 96 + [0] * 4,
            }
        ),
        encoding="utf-8",
    )

    assert "below quality gate" in _validate_stage_output(item)


def test_run_one_exports_scorer_template_to_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass the chosen scorer template through the subprocess environment."""
    item = build_run_items(
        output_root=tmp_path,
        model_aliases={"balanced-default"},
        stage_ids={"aggrefact_anchor_vertex"},
    )[0]
    recorded_commands: list[tuple[str, ...]] = []
    recorded_environments: list[dict[str, str]] = []

    def fake_run(
        command: tuple[str, ...],
        cwd: Path,
        env: dict[str, str],
        text: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        """Capture launch arguments and supply an AggreFact report."""
        recorded_commands.append(command)
        recorded_environments.append(env)
        item.output_dir.mkdir(parents=True, exist_ok=True)
        (item.output_dir / _result_filename(item.stage_id)).write_text(
            json.dumps(
                {
                    "global_balanced_accuracy": 0.76,
                    "predictions": [0, 1] * 10,
                }
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(campaign, "_resolve_model_source", lambda value: "/resolved")
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(
        campaign, "_move_stage_outputs", lambda stage_id, output_dir: None
    )

    result = campaign._run_one(item, output_root=tmp_path)

    assert result.returncode == 0
    assert recorded_environments[0]["DIRECTOR_SCORER_TEMPLATE"] == "factcg"
    command = recorded_commands[0]
    assert command[command.index("--scorer-template") + 1] == "factcg"


def test_campaign_can_run_local_output_only_without_cloud_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the campaign summary local when upload is disabled."""
    item = campaign.CampaignRunItem(
        model_alias="balanced-default",
        runtime_model="/models/factcg",
        scorer_template="factcg",
        stage_id="aggrefact_anchor_vertex",
        evidence_id="aggrefact_anchor",
        command=("python", "-m", "benchmarks.aggrefact_eval"),
        output_dir=tmp_path / "balanced-default" / "aggrefact_anchor_vertex",
    )

    monkeypatch.setattr(campaign, "build_run_items", lambda **kwargs: (item,))
    monkeypatch.setattr(campaign, "_require_free_disk", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        campaign,
        "_run_one",
        lambda item, output_root: campaign.StageResult(
            model_alias=item.model_alias,
            stage_id=item.stage_id,
            evidence_id=item.evidence_id,
            returncode=0,
            elapsed_seconds=1.0,
            output_dir=str(item.output_dir),
            uploaded_files=(),
        ),
    )
    monkeypatch.setattr(
        campaign,
        "_upload_tree",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("unexpected upload")),
    )

    results = campaign.run_campaign(
        output_root=tmp_path,
        bucket_uri="",
        prefix="",
        min_free_gb=0.0,
        upload=False,
    )

    assert len(results) == 1
    assert results[0].uploaded_files == ()
    assert (tmp_path / "campaign_summary.json").exists()


def test_upload_tree_supports_file_destination(tmp_path: Path) -> None:
    """Copy stage output to a provider-mounted file URI."""
    root = tmp_path / "root"
    destination = tmp_path / "provider-mounted-artifacts"
    (root / "nested").mkdir(parents=True)
    (root / "nested" / "result.json").write_text('{"ok": true}', encoding="utf-8")

    uploaded = _upload_tree(
        bucket_uri=f"file://{destination}",
        prefix="campaign/run",
        root=root,
    )

    copied = destination / "campaign" / "run" / "nested" / "result.json"
    assert copied.read_text(encoding="utf-8") == '{"ok": true}'
    assert uploaded == (copied.as_uri(),)


def test_provider_neutral_campaign_entrypoint_exposes_help() -> None:
    """Expose output and upload switches through the provider-neutral CLI."""
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        str(path)
        for path in (
            repo_root / "src",
            repo_root,
            env.get("PYTHONPATH", ""),
        )
        if str(path)
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.model_package_campaign",
            "--help",
        ],
        cwd=repo_root,
        env=env,
        text=True,
        check=False,
        capture_output=True,
    )

    assert completed.returncode == 0
    assert "--upload-uri" in completed.stdout
    assert "--no-upload" in completed.stdout


def test_ragtruth_attempt_uploads_only_current_validated_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use real subprocess and file upload boundaries to reject a stale attempt."""
    project = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    archive_dir = tmp_path / "benchmarks" / "results"
    archive_dir.mkdir(parents=True)
    archives = {}
    for name in ("ragtruth_nli_results.json", "freshqa_nli_results.json"):
        archived_bytes = (project / "benchmarks" / "results" / name).read_bytes()
        (archive_dir / name).write_bytes(archived_bytes)
        archives[name] = archived_bytes

    output_root = tmp_path / "output"
    item = build_run_items(
        output_root=output_root,
        model_aliases={"balanced-default"},
        stage_ids={"ragtruth_vertex"},
    )[0]
    model = tmp_path / "local-model"
    model.mkdir()
    ragtruth, freshqa = RAGTRUTH_FRESHQA_FILES
    payloads = {
        ragtruth: {"benchmark": "RAGTruth-Grounded-NLI", "total": 2},
        freshqa: {
            "evaluation_protocol": "freshqa-reference-approval",
            "backend": "nli",
            "total": 1,
        },
    }
    child = (
        "import json, os, pathlib, sys\n"
        "root = pathlib.Path(os.environ['DIRECTOR_BENCHMARK_RESULTS_DIR'])\n"
        "for name, value in json.loads(sys.argv[1]).items():\n"
        "    (root / name).write_text(json.dumps(value), encoding='utf-8')\n"
    )
    destination = tmp_path / "uploaded"
    for label, outputs in (
        ("passed", payloads),
        ("missing", {ragtruth: payloads[ragtruth]}),
    ):
        actual = replace(
            item,
            runtime_model=str(model),
            command=(sys.executable, "-c", child, json.dumps(outputs)),
        )
        monkeypatch.setattr(
            campaign, "build_run_items", lambda actual=actual, **kwargs: (actual,)
        )
        result = campaign.run_campaign(
            output_root=output_root,
            bucket_uri=destination.as_uri(),
            prefix=label,
            min_free_gb=0,
        )[0]
        uploaded_stage = destination / label / item.model_alias / item.stage_id
        metadata = json.loads(
            (uploaded_stage / "stage_metadata.json").read_text(encoding="utf-8")
        )
        assert (destination / label / "campaign_summary.json").is_file()
        if label == "passed":
            assert result.returncode == 0
            assert {path.name for path in uploaded_stage.iterdir()} == {
                *RAGTRUTH_FRESHQA_FILES,
                "stage_metadata.json",
            }
            assert metadata["artifact_sha256"] == {
                name: hashlib.sha256((uploaded_stage / name).read_bytes()).hexdigest()
                for name in RAGTRUTH_FRESHQA_FILES
            }
        else:
            assert result.returncode == 1
            assert freshqa in result.error
            assert {path.name for path in uploaded_stage.iterdir()} == {
                "stage_metadata.json"
            }
            assert "artifact_sha256" not in metadata
            assert (item.output_dir / freshqa).is_file()

        for name, archived_bytes in archives.items():
            assert (archive_dir / name).read_bytes() == archived_bytes


@pytest.mark.parametrize(
    ("text", "diagnostic"),
    [
        (None, "missing result"),
        ("{invalid json", "unreadable result"),
        ("[]", "invalid result protocol"),
        ('{"benchmark": "RAGTruth-NLI", "total": 2700}', "invalid result protocol"),
        (
            '{"benchmark": "RAGTruth-Grounded-NLI", "total": true}',
            "invalid sample count",
        ),
        ('{"benchmark": "RAGTruth-Grounded-NLI", "total": 0}', "invalid sample count"),
    ],
)
def test_ragtruth_attestation_rejects_invalid_output(
    tmp_path: Path, text: str | None, diagnostic: str
) -> None:
    """Refuse absent, malformed, historical and empty reports."""
    if text is not None:
        (tmp_path / RAGTRUTH_FRESHQA_FILES[0]).write_text(text, encoding="utf-8")
    assert diagnostic in validate_ragtruth_freshqa_outputs(tmp_path)


def test_credibility_ragtruth_stage_names_its_current_outputs() -> None:
    """Keep the credibility manifest aligned with the combined stage outputs."""
    stage = next(
        item
        for item in load_campaign(CAMPAIGN_PATH).stages
        if item.stage_id == "ragtruth_vertex"
    )
    assert tuple(Path(path).name for path in stage.expected_outputs) == (
        RAGTRUTH_FRESHQA_FILES
    )
