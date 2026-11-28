# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — immutable model revision policy tests

"""Exercise immutable revision resolution and public health reports without downloads."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_known_remote_model_resolves_pinned_revision() -> None:
    """Resolve the known DistilBERT model to its existing immutable registry pin."""
    from director_ai.core.model_revisions import resolve_model_revision

    assert (
        resolve_model_revision("distilbert-base-uncased")
        == "12040accade4e8a0f71eabdb258fecc2e7e948be"
    )


def test_training_baseline_resolves_pinned_revision() -> None:
    """Resolve the training baseline to the recorded DeBERTa revision."""
    from director_ai.core.model_revisions import resolve_model_revision

    assert (
        resolve_model_revision("microsoft/deberta-v3-base")
        == "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
    )


def test_prompt_guard_model_resolves_pinned_revision() -> None:
    """Bind the configured prompt-guard model to its existing immutable revision."""
    from director_ai.core.config import DirectorConfig
    from director_ai.core.model_revisions import resolve_model_revision

    # The default model-backed prompt guard must resolve to an immutable pin so a
    # moving upstream branch cannot silently swap the security classifier.
    assert (
        resolve_model_revision(DirectorConfig().prompt_guard_model_id)
        == "e6535ca4ce3ba852083e75ec585d7c8aeb4be4c5"
    )


def test_explicit_revision_overrides_registry_pin() -> None:
    """Preserve caller-supplied revisions ahead of registry defaults."""
    from director_ai.core.model_revisions import resolve_model_revision

    assert (
        resolve_model_revision(
            "distilbert-base-uncased",
            revision="verified-local-policy",
        )
        == "verified-local-policy"
    )


def test_local_existing_path_does_not_require_revision(tmp_path: Path) -> None:
    """Recognise an existing local model directory without a remote revision."""
    from director_ai.core.model_revisions import resolve_model_revision

    model_dir = tmp_path / "exported-model"
    model_dir.mkdir()

    assert resolve_model_revision(str(model_dir)) is None


def test_blank_model_name_is_not_a_remote_reference() -> None:
    """Leave a whitespace-only model identifier without a remote pin."""
    from director_ai.core.model_revisions import resolve_model_revision

    assert resolve_model_revision(" ") is None


def test_unpinned_remote_model_requires_explicit_revision() -> None:
    """Reject an unknown remote model when no immutable revision is supplied."""
    from director_ai.core.model_revisions import resolve_model_revision

    with pytest.raises(ValueError, match="requires an explicit immutable revision"):
        resolve_model_revision("unverified-org/unverified-model")


def test_model_revision_health_reports_unpinned_remote_failure() -> None:
    """Report an unpinned remote failure alongside an independently pinned model."""
    from director_ai.core.model_revisions import model_revision_health

    report = model_revision_health(
        {
            "nli": ("unverified-org/unverified-model", None),
            "embedding": ("BAAI/bge-large-en-v1.5", "d4aa6901"),
        }
    )

    assert report["ok"] is False
    assert report["checks"]["nli"]["status"] == "error"
    assert "immutable revision" in report["checks"]["nli"]["detail"]
    assert report["checks"]["embedding"]["status"] == "pinned"


def test_model_revision_health_preserves_local_model_paths(tmp_path: Path) -> None:
    """Classify an existing local model path in the public health report."""
    from director_ai.core.model_revisions import model_revision_health

    model_dir = tmp_path / "local-model"
    model_dir.mkdir()

    report = model_revision_health({"local_judge": (str(model_dir), None)})

    assert report["ok"] is True
    assert report["checks"]["local_judge"]["status"] == "local"


def test_config_health_reports_contradiction_model_when_enabled() -> None:
    """Report the contradiction model only when its configured guard is enabled."""
    from director_ai.core.config import DirectorConfig

    enabled = DirectorConfig(streaming_contradiction_halt=True)
    checks = enabled.model_revision_health()["checks"]
    assert isinstance(checks, dict)
    assert checks["contradiction"]["status"] == "pinned"
    assert checks["contradiction"]["revision"]

    disabled = DirectorConfig(streaming_contradiction_halt=False)
    off_checks = disabled.model_revision_health()["checks"]
    assert isinstance(off_checks, dict)
    assert off_checks["contradiction"]["status"] == "skipped"


@pytest.mark.parametrize("use_ann", [True, False])
@pytest.mark.parametrize("revision", [None, "main", "1234567"])
def test_grounded_store_refuses_a_mutable_embedding_reference(
    use_ann: bool, revision: str | None
) -> None:
    """Neither dense backend may start with a missing or mutable revision."""
    from director_ai.core.retrieval.vector_store import VectorGroundTruthStore

    with pytest.raises(ValueError, match="immutable revision"):
        VectorGroundTruthStore.grounded(
            embedding_model="fixture-org/unpinned-embedder",
            embedding_model_revision=revision,
            use_ann=use_ann,
            use_reranker=False,
        )


def test_config_does_not_reuse_the_default_revision_for_a_custom_model() -> None:
    """A custom embedding model must supply its own pin or use the registry."""
    from director_ai.core.config import DirectorConfig

    config = DirectorConfig(
        vector_backend="sentence-transformer",
        embedding_model="fixture-org/unpinned-embedder",
    )
    with pytest.raises(ValueError, match="immutable revision"):
        config.build_store()
    checks = config.model_revision_health()["checks"]
    assert isinstance(checks, dict)
    assert checks["embedding"]["status"] == "error"


@pytest.mark.parametrize(
    "model_name",
    ["BAAI/bge-large-en-v1.5", "fixture-org/bge-large-en-v1.5-mirror"],
)
def test_config_reports_the_pin_for_the_selected_model(model_name: str) -> None:
    """Report the registered default and preserve an explicit identical mirror pin."""
    from director_ai.core.config import DirectorConfig
    from director_ai.core.model_revisions import (
        DEFAULT_EMBEDDING_MODEL,
        DEFAULT_EMBEDDING_MODEL_REVISION,
    )

    config = DirectorConfig(
        vector_backend="sentence-transformer",
        embedding_model=model_name,
        embedding_model_revision=(
            ""
            if model_name == DEFAULT_EMBEDDING_MODEL
            else DEFAULT_EMBEDDING_MODEL_REVISION
        ),
    )
    checks = config.model_revision_health()["checks"]
    assert isinstance(checks, dict)
    assert checks["embedding"]["status"] == "pinned"
    assert checks["embedding"]["revision"] == DEFAULT_EMBEDDING_MODEL_REVISION
    assert (
        config.retrieval_recipe()["embedding_model_revision"]
        == DEFAULT_EMBEDDING_MODEL_REVISION
    )


def test_retrieval_models_distinguish_local_paths_from_commit_pins(
    tmp_path: Path,
) -> None:
    """Explicit local paths stay local and remote IDs require full commit SHAs."""
    from director_ai.core.model_revisions import resolve_retrieval_model

    assert resolve_retrieval_model(str(tmp_path), "main") == (str(tmp_path), None)
    with pytest.raises(ValueError, match="local retrieval model path"):
        resolve_retrieval_model(str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_retrieval_model("")
    with pytest.raises(ValueError, match="immutable revision"):
        resolve_retrieval_model("unregistered-model")
    assert resolve_retrieval_model("fixture-org/model", "A" * 40) == (
        "fixture-org/model",
        "a" * 40,
    )
