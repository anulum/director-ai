# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Distilled lightweight NLI scorer
"""Distilled NLI scorer for locally validated student artefacts.

This is Tier 4 in the 5-tier scoring pyramid — between embedding
similarity and full NLI. Public accuracy and latency claims require a
held-out evaluation packet plus ONNX and quantized latency evidence for
the exact student artefact.

The model is loaded from HuggingFace Hub (``anulum/director-ai-nli-lite``)
or from a local path. ONNX Runtime is used for inference; PyTorch execution
remains available for environments that intentionally select it.

Install::

    pip install director-ai[nli-lite]

Usage::

    from director_ai.core.scoring.distilled_scorer import DistilledNLIBackend

    backend = DistilledNLIBackend()
    score = backend.score("Water boils at 100°C.", "Water boils at 500°C.")
    # score ≈ 0.2 (low — NLI detects factual contradiction)
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

from ..mandatory import mandatory_execution, require_rust_kernel

if TYPE_CHECKING:
    from ._nli_export import _ManifestBinding

logger = logging.getLogger("DirectorAI.DistilledNLI")

try:
    from backfire_kernel import rust_softmax, rust_sum_f64

    _RUST_DISTILLED = True
except ImportError:
    _RUST_DISTILLED = True

    def rust_sum_f64(_values: list[float]) -> float:
        """Raise to signal the mandatory Rust sum accelerator is missing."""
        require_rust_kernel("rust_sum_f64")

    def rust_softmax(_flat: list[float], _cols: int) -> list[float]:
        """Raise to signal the mandatory Rust softmax accelerator is missing."""
        require_rust_kernel("rust_softmax")


DEFAULT_DISTILLED_MODEL = "anulum/director-ai-nli-lite"
DEFAULT_DISTILLED_REVISION = "f88222676f64b698c1fcb394f4eeb8da40405027"
_DISTILLED_TOKENISER_MODEL_FILES = ("tokenizer.json", "vocab.txt", "spiece.model")
_DISTILLED_TOKENISER_SUPPORT_FILES = (
    "added_tokens.json",
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "merges.txt",
)


@dataclass(frozen=True, slots=True)
class DistilledOnnxArtifact:
    """Resolved local ONNX artefact accepted by the distilled scorer loader.

    Attributes
    ----------
    model_dir:
        Resolved directory containing the local artefact.
    model_file:
        Resolved ONNX model file selected for inference.
    tokeniser_files:
        Resolved tokenizer assets that remain inside ``model_dir``.
    """

    model_dir: Path
    model_file: Path
    tokeniser_files: tuple[Path, ...]


class OnnxArtifactEvidence(TypedDict):
    """Identity of a verified ONNX graph and its inference tokeniser.

    Attributes
    ----------
    model_file:
        Filename selected by the export manifest.
    sha256:
        Digest of the graph bytes.
    precision:
        Export precision, such as ``"int8"`` or ``"fp32"``.
    int8_reduce_range:
        INT8 range policy. Non-INT8 exports use ``None``.
    tokenizer_sha256:
        Digest of the tokeniser asset names and their content digests.
    """

    model_file: str
    sha256: str
    precision: str
    int8_reduce_range: bool | None
    tokenizer_sha256: str


def _require_onnx_binding(
    model_dir: Path,
    expected_model_file: Path,
    *,
    publication_directory: Path | None = None,
) -> _ManifestBinding:
    """Resolve a manifest that selects the expected graph."""
    from ._nli_export import _resolve_served_model

    _, selected, binding = _resolve_served_model(
        str(model_dir), publication_directory=publication_directory
    )
    if binding is None:
        raise PermissionError(
            f"ONNX evaluation requires an export manifest: {model_dir}"
        )
    if selected.resolve() != expected_model_file.resolve():
        raise PermissionError(
            f"ONNX manifest selected {selected}, expected {expected_model_file}"
        )
    return binding


def _onnx_artifact_evidence(
    binding: _ManifestBinding, tokeniser_assets: dict[str, bytes]
) -> OnnxArtifactEvidence:
    """Bind the manifest identity and the exact files available to the tokeniser."""
    digests = {
        name: hashlib.sha256(content).hexdigest()
        for name, content in tokeniser_assets.items()
    }
    encoded = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "model_file": binding.model_file.name,
        "sha256": binding.sha256,
        "precision": binding.precision,
        "int8_reduce_range": binding.int8_reduce_range,
        "tokenizer_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def inspect_bound_onnx_artifact(
    model_file: Path, *, publication_directory: Path | None = None
) -> OnnxArtifactEvidence:
    """Verify a local ONNX export and identify its inference tokeniser assets.

    Parameters
    ----------
    model_file:
        Expected graph in a directory with an ONNX export manifest.
    publication_directory:
        Final serving directory to check against the ONNX allowlist when
        verifying a staged bundle. The graph stays confined to its staging directory.

    Returns
    -------
    OnnxArtifactEvidence
        The verified graph identity and digest of the tokeniser assets on disk.

    Raises
    ------
    OSError
        If the artifact cannot be read or the binding cannot be verified.
    ValueError
        If the graph is empty or the tokeniser asset configuration is invalid.
    """
    from ._nli_export import _sha256_file

    binding = _require_onnx_binding(
        model_file.parent, model_file, publication_directory=publication_directory
    )
    if not model_file.stat().st_size:
        raise ValueError(f"ONNX model file is empty: {model_file}")
    if _sha256_file(binding.model_file) != binding.sha256:
        raise PermissionError(
            f"ONNX model digest does not match its manifest: {model_file}"
        )
    return _onnx_artifact_evidence(
        binding, _read_tokeniser_assets(model_file.parent.resolve())
    )


def _path_is_relative_to(path: Path, root: Path) -> bool:
    """Return whether ``path`` resolves under ``root``."""
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _local_model_path_exists(model_path: str) -> bool:
    """Return whether ``model_path`` points at an existing local path."""
    return Path(model_path).expanduser().exists()


def _resolve_tokeniser_file(candidate: Path, model_dir: Path) -> Path:
    """Require a regular tokeniser asset inside the local model directory."""
    resolved = candidate.resolve()
    if not _path_is_relative_to(resolved, model_dir):
        raise PermissionError(
            f"Distilled tokeniser file escapes model directory: {candidate}"
        )
    if not resolved.is_file():
        raise ValueError(f"Distilled tokeniser asset is not a file: {candidate}")
    return resolved


def _resolve_tokeniser_files(model_dir: Path) -> dict[str, Path]:
    """Resolve tokeniser assets by their loader names and reject symlink escapes."""
    tokeniser_model_files = [
        model_dir / filename
        for filename in _DISTILLED_TOKENISER_MODEL_FILES
        if (model_dir / filename).exists()
    ]
    if not tokeniser_model_files:
        raise FileNotFoundError(
            "Distilled local ONNX artefact requires tokenizer.json, "
            "vocab.txt, or spiece.model"
        )

    candidates = tokeniser_model_files + [
        model_dir / filename
        for filename in _DISTILLED_TOKENISER_SUPPORT_FILES
        if (model_dir / filename).exists()
    ]
    return {
        candidate.name: _resolve_tokeniser_file(candidate, model_dir)
        for candidate in candidates
    }


def _read_tokeniser_assets(model_dir: Path) -> dict[str, bytes]:
    """Read the fixed assets and any versioned files named by the captured settings."""
    assets = {
        name: path.read_bytes()
        for name, path in _resolve_tokeniser_files(model_dir).items()
    }
    config = json.loads(assets.get("tokenizer_config.json", b"{}"))
    if not isinstance(config, dict):
        raise ValueError("Distilled tokeniser configuration must be a JSON object")
    versioned_files = config.get("fast_tokenizer_files", [])
    if not isinstance(versioned_files, list):
        raise ValueError("Distilled fast_tokenizer_files must be a list")
    for name in versioned_files:
        if (
            not isinstance(name, str)
            or not name
            or Path(name).name != name
            or name == ".."
        ):
            raise ValueError(
                "Distilled fast_tokenizer_files must contain local filenames"
            )
        candidate = model_dir / name
        if (
            name not in assets
            and re.search(r"tokenizer\..*\.json", name)
            and candidate.exists()
        ):
            assets[name] = _resolve_tokeniser_file(candidate, model_dir).read_bytes()
    return assets


def validate_local_distilled_onnx_artifact(
    model_path: str | Path,
) -> DistilledOnnxArtifact:
    """Validate a local distilled ONNX artefact before runtime loading.

    The check runs before importing ONNX Runtime or Transformers so incomplete
    local artefacts fail closed without falling through to a hub download or a
    misleading PyTorch fallback.

    Parameters
    ----------
    model_path:
        Local directory that should contain a distilled ONNX model and tokenizer
        assets.

    Returns
    -------
    DistilledOnnxArtifact
        Resolved artefact paths safe for the runtime loader.

    Raises
    ------
    FileNotFoundError
        If the directory, ONNX model, or tokenizer assets are missing.
    PermissionError
        If the artefact or tokeniser files escape the configured local roots.
    """
    from director_ai.core.scoring._nli_export import _resolve_onnx_model_file

    model_dir, model_file = _resolve_onnx_model_file(str(model_path))
    resolved_model_dir = model_dir.resolve()
    resolved_model_file = model_file.resolve()
    if not resolved_model_file.is_file():
        raise FileNotFoundError(f"Distilled ONNX model file not found: {model_file}")

    return DistilledOnnxArtifact(
        model_dir=resolved_model_dir,
        model_file=resolved_model_file,
        tokeniser_files=tuple(_resolve_tokeniser_files(resolved_model_dir).values()),
    )


class DistilledNLIBackend:
    """Distilled NLI scorer for validated small-model artefacts.

    Loads a small NLI model distilled from a stronger NLI teacher.
    Supports ONNX Runtime and explicit PyTorch execution.

    Parameters
    ----------
    model_path : str
        HuggingFace model ID or local directory path.
    use_onnx : bool
        If True (default), use ONNX Runtime inference.
    device : str
        ``"cpu"`` or ``"cuda"``. ONNX auto-detects; PyTorch uses this.
    max_length : int
        Maximum token sequence length.
    expected_onnx_file : Path or None
        Require the local export manifest to select this model file. Load the
        verified bytes with ONNX Runtime and refuse backend fallback.
    """

    def __init__(
        self,
        model_path: str = DEFAULT_DISTILLED_MODEL,
        use_onnx: bool = True,
        device: str = "cpu",
        max_length: int = 256,
        *,
        expected_onnx_file: Path | None = None,
    ) -> None:
        if expected_onnx_file is not None and not use_onnx:
            raise ValueError("An expected ONNX file requires ONNX Runtime")
        self._model_path = model_path
        self._use_onnx = use_onnx
        self._device = device
        self._max_length = max_length
        self._expected_onnx_file = expected_onnx_file
        self._onnx_evidence: OnnxArtifactEvidence | None = None
        self._onnx_execution_provider: str | None = None
        self._tokeniser: Any | None = None
        self._session: Any | None = None  # ONNX session
        self._model: Any | None = None  # PyTorch model
        self._torch: Any | None = None
        self._ready = False

    def _ensure_loaded(self) -> None:
        """Lazy-load model on first use."""
        if self._ready:
            return

        # Try ONNX first
        if self._use_onnx:
            if self._expected_onnx_file is not None:
                self._load_onnx()
                self._ready = True
                return
            local_model_path_exists = _local_model_path_exists(self._model_path)
            try:
                self._load_onnx()
                self._ready = True
                return
            except PermissionError:
                raise
            except FileNotFoundError:
                if local_model_path_exists:
                    raise
                logger.warning("ONNX load failed, falling back to PyTorch")
            except (ImportError, OSError, RuntimeError) as exc:
                logger.warning("ONNX load failed, falling back to PyTorch: %s", exc)

        # PyTorch fallback
        self._load_pytorch()
        self._ready = True

    def _load_onnx(self) -> None:
        """Load ONNX Runtime session + tokeniser."""
        model_dir = Path(self._model_path)
        artifact: DistilledOnnxArtifact | None = None
        binding: _ManifestBinding | None = None
        tokeniser_assets: dict[str, bytes] = {}
        tokenizer_model_path = self._model_path
        if self._expected_onnx_file is not None:
            from ._nli_export import _verified_model_bytes

            binding = _require_onnx_binding(model_dir, self._expected_onnx_file)
            model_dir = model_dir.resolve()
            tokeniser_assets = _read_tokeniser_assets(model_dir)
            model_source: str | bytes = _verified_model_bytes(binding)
        elif model_dir.is_dir():
            artifact = validate_local_distilled_onnx_artifact(self._model_path)
            model_source = str(artifact.model_file)
            tokenizer_model_path = str(artifact.model_dir)
        else:
            # Try downloading from HF Hub
            from huggingface_hub import hf_hub_download

            model_source = hf_hub_download(
                self._model_path,
                "model.onnx",
                revision=DEFAULT_DISTILLED_REVISION,
            )

        import onnxruntime as ort
        from transformers import AutoTokenizer

        if binding is not None:
            with TemporaryDirectory(prefix="director-onnx-tokeniser-") as snapshot:
                for name, content in tokeniser_assets.items():
                    (Path(snapshot) / name).write_bytes(content)
                self._tokeniser = AutoTokenizer.from_pretrained(
                    snapshot,
                    local_files_only=True,
                )
        elif artifact is not None:
            self._tokeniser = AutoTokenizer.from_pretrained(
                tokenizer_model_path,
                revision=DEFAULT_DISTILLED_REVISION,
                local_files_only=True,
            )
        else:
            self._tokeniser = AutoTokenizer.from_pretrained(
                tokenizer_model_path,
                revision=DEFAULT_DISTILLED_REVISION,
            )
        self._session = ort.InferenceSession(
            model_source,
            providers=["CPUExecutionProvider"],
        )
        if binding is not None:
            (self._onnx_execution_provider,) = self._session.get_providers()
            self._onnx_evidence = _onnx_artifact_evidence(binding, tokeniser_assets)
        logger.info("Distilled NLI loaded (ONNX): %s", self._model_path)

    @property
    def onnx_evidence(self) -> OnnxArtifactEvidence | None:
        """Return the identity of the manifest-bound ONNX session, if loaded."""
        return self._onnx_evidence

    @property
    def onnx_execution_provider(self) -> str | None:
        """Return the sole provider identified by the manifest-bound session."""
        return self._onnx_execution_provider

    def _load_pytorch(self) -> None:
        """Load PyTorch model + tokeniser."""
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as exc:
            raise ImportError(
                "DistilledNLIBackend requires transformers + torch. "
                "Install with: pip install director-ai[nli-lite]"
            ) from exc

        self._tokeniser = AutoTokenizer.from_pretrained(
            self._model_path,
            revision=DEFAULT_DISTILLED_REVISION,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self._model_path,
            revision=DEFAULT_DISTILLED_REVISION,
        )
        if self._model is None:
            raise RuntimeError("Distilled NLI model did not load")
        self._model.to(self._device).eval()
        self._torch = torch
        logger.info("Distilled NLI loaded (PyTorch): %s", self._model_path)

    def _infer(self, premise: str, hypothesis: str) -> float:
        """Run inference, return P(entailment) in [0, 1]."""
        if self._tokeniser is None:
            raise RuntimeError("Distilled NLI tokeniser not loaded")
        inputs = self._tokeniser(
            premise,
            hypothesis,
            return_tensors="np" if self._session else "pt",
            truncation=True,
            max_length=self._max_length,
            padding=True,
        )

        if self._session is not None:
            # ONNX path
            ort_inputs = {
                k: v
                for k, v in inputs.items()
                if k in {inp.name for inp in self._session.get_inputs()}
            }
            logits = self._session.run(None, ort_inputs)[0]
            probs = _softmax(logits[0])
        else:
            if self._model is None or self._torch is None:
                raise RuntimeError("Distilled NLI PyTorch model not loaded")
            # PyTorch path
            with self._torch.no_grad():
                pt_inputs = {k: v.to(self._device) for k, v in inputs.items()}
                logits = self._model(**pt_inputs).logits
                probs = self._torch.softmax(logits, dim=-1)[0].cpu().numpy()

        # Convention: label 0 = entailment/supported, label 1 = contradiction
        # Return P(supported) as the score
        return float(probs[0]) if len(probs) >= 2 else float(probs[0])

    def score(self, premise: str, hypothesis: str) -> float:
        """Score groundedness. Returns [0, 1] where 1 = supported."""
        self._ensure_loaded()
        return self._infer(premise, hypothesis)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score multiple pairs."""
        self._ensure_loaded()
        return [self._infer(p, h) for p, h in pairs]


def _softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax."""
    if _RUST_DISTILLED:
        with mandatory_execution(__name__, component="mandatory accelerated path"):
            flat = [float(v) for v in np.asarray(logits, dtype=float).ravel()]
            probs = rust_softmax(flat, len(flat))
            probs_array: np.ndarray = np.asarray(probs, dtype=float)
            return probs_array
    e: np.ndarray = np.exp(logits - np.max(logits))
    denom = _sum_float_list(e.ravel().tolist())
    result: np.ndarray = e / denom
    return result


def _sum_float_list(values: list[float]) -> float:
    if _RUST_DISTILLED:
        with mandatory_execution(__name__, component="mandatory accelerated path"):
            return float(rust_sum_f64(values))
    return float(sum(values))
