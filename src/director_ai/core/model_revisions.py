# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li

"""Immutable model revision policy for external model artefacts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_NLI_MODEL = "yaxili96/FactCG-DeBERTa-v3-Large"
DEFAULT_NLI_MODEL_REVISION = "0430e3509dbd28d2dff7a117c0eae25359ff3e80"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"
DEFAULT_EMBEDDING_MODEL_REVISION = "d4aa6901d3a41ba39fb536a557fa166f842b0e09"

MODEL_REVISION_REGISTRY: dict[str, str] = {
    DEFAULT_NLI_MODEL: DEFAULT_NLI_MODEL_REVISION,
    DEFAULT_EMBEDDING_MODEL: DEFAULT_EMBEDDING_MODEL_REVISION,
    "BAAI/bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "Snowflake/snowflake-arctic-embed-l": "d8fb21ca8d905d2832ee8b96c894d3298964346b",
    "colbert-ir/colbertv2.0": "c1e84128e85ef755c096a95bdb06b47793b13acf",
    "lytang/MiniCheck-DeBERTa-v3-Large": "2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb",
    "lytang/MiniCheck-Flan-T5-Large": "96eafd01cee2d16cf81aaa2fb226b14f422a37b3",
    "bespokelabs/Bespoke-MiniCheck-7B": "1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8",
    "distilbert-base-uncased": "12040accade4e8a0f71eabdb258fecc2e7e948be",
    "bert-base-uncased": "86b5e0934494bd15c9632b12f734a8a67f723594",
    "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli": (
        "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7"
    ),
    # Contradiction LoRA fine-tune: AUC 0.989 on its own held-out split but it
    # does not generalise to the streaming halt's short-fact premises (catches 0
    # of 3 contradiction passages there), so it is pinned/available but NOT the
    # default — the base MoritzLaurer model above remains the contradiction signal.
    "anulum/director-contradiction-deberta-v3-large": (
        "69105bd40b040fb89deacba6bb5235279475128d"
    ),
    # Token-level RAGTruth hallucinated-span detector (ModernBERT). Example-level
    # F1 0.763 / balanced accuracy 0.814 on the balanced test split.
    "anulum/director-ragtruth-token-modernbert": (
        "0d5bfc21044de07f764c99a9ca1094ccd516de93"
    ),
    # Multilingual NLI (~100 languages, MIT) for non-English grounding/injection
    # detection where the English-centric defaults and Stage-1 patterns do not
    # reach; Stage-1 regex cannot scale to every language, so semantic NLI is the
    # multilingual lever.
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7": (
        "b5113eb38ab63efdd7f280f8c144ea8b13f978ce"
    ),
    "roberta-large-mnli": "2a8f12d27941090092df78e4ba6f0928eb5eac98",
    "microsoft/deberta-v3-base": "8ccc9b6f36199bec6961081d44eb72fb3f7353f3",
    "microsoft/deberta-v3-small": "a36c739020e01763fe789b4b85e2df55d6180012",
    "distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b",
    # Optional output-side prompt-injection classifier (model-backed prompt
    # guard). Pinned so the security-critical guard cannot silently shift under a
    # moving upstream branch.
    "protectai/deberta-v3-base-prompt-injection-v2": (
        "e6535ca4ce3ba852083e75ec585d7c8aeb4be4c5"
    ),
}

_URI_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")
_HUB_COMMIT_RE = re.compile(r"[0-9a-fA-F]{40}")
_EXPLICIT_PATH_PREFIXES = ("/", "./", "../", "~")


def _is_explicit_local_reference(model_name: str) -> bool:
    value = model_name.strip()
    if not value:
        return False
    if value.startswith(_EXPLICIT_PATH_PREFIXES):
        return True
    return bool(_URI_SCHEME_RE.match(value))


def _requires_remote_revision(model_name: str) -> bool:
    value = model_name.strip()
    if _is_explicit_local_reference(value):
        return False
    return "/" in value or value in MODEL_REVISION_REGISTRY


def resolve_model_revision(model_name: str, revision: str | None = None) -> str | None:
    """Resolve the immutable revision for a model load.

    Existing local paths and explicit path-like references are not Hub artefacts
    and therefore return ``None``. Remote repository IDs must either be present
    in ``MODEL_REVISION_REGISTRY`` or supply an explicit immutable revision.
    """
    if revision is not None:
        return revision

    pinned = MODEL_REVISION_REGISTRY.get(model_name)
    if pinned is not None:
        return pinned

    if _requires_remote_revision(model_name):
        raise ValueError(
            f"remote model {model_name!r} requires an explicit immutable revision",
        )

    return None


def resolve_retrieval_model(
    model_name: str, revision: str | None = None
) -> tuple[str, str | None]:
    """Resolve a model to an existing local path or an immutable Hub reference.

    Parameters
    ----------
    model_name : str
        Local model path or Hugging Face repository identifier.
    revision : str or None
        An explicit full commit SHA, or None to use the registry.

    Returns
    -------
    tuple of str and str or None
        The resolved local path and None, or the Hub ID and its commit SHA.

    Raises
    ------
    ValueError
        If the name is empty, a local path is missing, or a Hub pin is missing
        or mutable.
    """
    if not model_name.strip():
        raise ValueError("retrieval model name must not be empty")
    path = Path(model_name).expanduser()
    if path.exists():
        return str(path.resolve()), None
    if _is_explicit_local_reference(model_name):
        raise ValueError(f"local retrieval model path does not exist: {model_name!r}")
    resolved = resolve_model_revision(model_name, revision)
    if resolved is None or not _HUB_COMMIT_RE.fullmatch(resolved):
        raise ValueError(
            f"remote model {model_name!r} requires an explicit immutable revision "
            "(a full commit SHA)"
        )
    return model_name, resolved.lower()


def _redact_local_detail(model_name: str) -> str:
    path = Path(model_name).expanduser()
    return f"local artefact path ({path.name or 'configured'})"


def _model_revision_check(
    label: str,
    model_name: str,
    revision: str | None,
) -> dict[str, Any]:
    model = model_name.strip()
    rev = revision.strip() if isinstance(revision, str) else revision
    if not model:
        return {
            "label": label,
            "model": "",
            "revision": "",
            "status": "skipped",
            "detail": "no model configured",
        }
    if _is_explicit_local_reference(model):
        return {
            "label": label,
            "model": _redact_local_detail(model),
            "revision": "",
            "status": "local",
            "detail": "explicit local model reference; registry pin not required",
        }
    try:
        resolved = resolve_model_revision(model, rev)
    except ValueError as exc:
        return {
            "label": label,
            "model": model,
            "revision": rev or "",
            "status": "error",
            "detail": str(exc),
        }
    return {
        "label": label,
        "model": model,
        "revision": resolved or "",
        "status": "pinned" if resolved else "unversioned-local",
        "detail": "immutable revision resolved"
        if resolved
        else "local/package model name; registry pin not required",
    }


def model_revision_health(
    references: Mapping[str, tuple[str, str | None]],
) -> dict[str, Any]:
    """Return non-network health for configured model revision pins.

    Remote repository IDs must resolve through the immutable registry or carry
    an explicit revision. Explicit local paths remain valid for air-gapped and
    operator-managed deployments.
    """
    checks = {
        label: _model_revision_check(label, model_name, revision)
        for label, (model_name, revision) in references.items()
    }
    return {
        "ok": all(check["status"] != "error" for check in checks.values()),
        "checks": checks,
    }
