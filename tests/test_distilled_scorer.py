# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
"""Tests for ``director_ai.core.scoring.distilled_scorer``.

Covers construction, lazy loading, ONNX/PyTorch inference paths,
softmax utility, batch scoring, and backend registry integration.
Uses mocks to avoid downloading real models.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pytest

import director_ai.core.scoring.distilled_scorer as distilled_mod
from director_ai.core.scoring.distilled_scorer import (
    DEFAULT_DISTILLED_MODEL,
    DistilledNLIBackend,
    _softmax,
)


def _dynamic_module(name: str) -> Any:
    """Return a mutable dynamic module for import-boundary fakes."""
    return types.ModuleType(name)


# ── _softmax utility ───────────────────────────────────────────────────


class TestSoftmax:
    """Check normalisation and the native softmax fallback contracts."""

    def test_uniform(self) -> None:
        """Assign equal probability to equal logits."""
        result = _softmax(np.array([0.0, 0.0]))
        np.testing.assert_allclose(result, [0.5, 0.5])

    def test_dominant(self) -> None:
        """Give a substantially larger logit almost all the probability."""
        result = _softmax(np.array([10.0, 0.0]))
        assert result[0] > 0.99
        assert result[1] < 0.01

    def test_sums_to_one(self) -> None:
        """Normalise a three-class score vector to unit mass."""
        result = _softmax(np.array([1.0, 2.0, 3.0]))
        assert abs(result.sum() - 1.0) < 1e-6

    def test_negative_logits(self) -> None:
        """Preserve the order of negative logits after normalisation."""
        result = _softmax(np.array([-10.0, -5.0]))
        assert result.sum() - 1.0 < 1e-6
        assert result[1] > result[0]

    def test_rust_softmax_delegation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Use the probabilities returned by the enabled native kernel."""
        monkeypatch.setattr(distilled_mod, "_RUST_DISTILLED", True)
        monkeypatch.setattr(
            distilled_mod,
            "rust_softmax",
            lambda flat, cols: [0.8, 0.2],
            raising=False,
        )
        result = _softmax(np.array([1.0, -1.0]))
        np.testing.assert_allclose(result, [0.8, 0.2])

    def test_rust_softmax_non_runtime_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Normalise in Python when the enabled native helper raises."""
        monkeypatch.setattr(distilled_mod, "_RUST_DISTILLED", True)
        monkeypatch.setattr(
            distilled_mod,
            "rust_softmax",
            lambda _flat, _cols: (_ for _ in ()).throw(ValueError("ffi unavailable")),
            raising=False,
        )
        result = _softmax(np.array([1.0, -1.0]))
        assert result[0] > result[1]
        assert abs(result.sum() - 1.0) < 1e-6

    def test_python_softmax_floor_when_rust_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Preserve class ordering and total mass on the Python path."""
        monkeypatch.setattr(distilled_mod, "_RUST_DISTILLED", False)

        result = _softmax(np.array([1.0, 2.0, 3.0]))

        assert result[2] > result[1] > result[0]
        assert result.sum() == pytest.approx(1.0)

    def test_python_sum_floor_when_rust_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Sum fractional values correctly without the native kernel."""
        monkeypatch.setattr(distilled_mod, "_RUST_DISTILLED", False)

        assert distilled_mod._sum_float_list([0.25, 0.5, 1.25]) == pytest.approx(2.0)

    def test_rust_sum_helper_delegates_when_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pass all original values to the enabled Rust summation."""
        monkeypatch.setattr(distilled_mod, "_RUST_DISTILLED", True)
        calls: dict[str, Any] = {}

        def rust_sum(values: list[float]) -> float:
            calls["values"] = values
            return 2.5

        monkeypatch.setattr(distilled_mod, "rust_sum_f64", rust_sum, raising=True)

        assert distilled_mod._sum_float_list([1.0, 1.5]) == pytest.approx(2.5)
        assert calls["values"] == [1.0, 1.5]


# ── Construction ────────────────────────────────────────────────────────


class TestConstruction:
    """Check configuration and lazy initialisation of distilled scoring."""

    def test_default_model(self) -> None:
        """Select the registered default distilled checkpoint."""
        b = DistilledNLIBackend()
        assert b._model_path == DEFAULT_DISTILLED_MODEL

    def test_custom_model(self) -> None:
        """Keep the model path supplied by the caller."""
        b = DistilledNLIBackend(model_path="/tmp/my-model")
        assert b._model_path == "/tmp/my-model"

    def test_lazy_no_load_at_init(self) -> None:
        """Defer session and model construction until the first score."""
        b = DistilledNLIBackend()
        assert not b._ready
        assert b._session is None
        assert b._model is None

    def test_use_onnx_default(self) -> None:
        """Select ONNX when the caller omits a runtime preference."""
        b = DistilledNLIBackend()
        assert b._use_onnx is True


# ── ONNX inference path (mocked) ───────────────────────────────────────


class TestOnnxPath:
    """Check ONNX scoring, local policy, hub pins and fallback behaviour."""

    def _mock_backend(self) -> DistilledNLIBackend:
        b = DistilledNLIBackend()
        # Mock ONNX session
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [
            MagicMock(name="input_ids"),
            MagicMock(name="attention_mask"),
        ]
        # Return logits [entailment=2.0, contradiction=-1.0] → P(ent)≈0.95
        mock_session.run.return_value = [np.array([[2.0, -1.0]])]
        b._session = mock_session

        # Mock tokeniser
        mock_tok = MagicMock()
        mock_tok.return_value = {
            "input_ids": np.array([[1, 2, 3]]),
            "attention_mask": np.array([[1, 1, 1]]),
        }
        b._tokeniser = mock_tok
        b._ready = True
        return b

    def test_score_returns_float(self) -> None:
        """Return a Python float from the ONNX score entry point."""
        b = self._mock_backend()
        s = b.score("premise", "hypothesis")
        assert isinstance(s, float)

    def test_score_high_entailment(self) -> None:
        """Map strongly positive entailment logits to a high score."""
        b = self._mock_backend()
        s = b.score("x", "y")
        assert s > 0.9  # logits [2, -1] → softmax ≈ [0.95, 0.05]

    def test_score_range(self) -> None:
        """Keep the returned ONNX probability in the unit interval."""
        b = self._mock_backend()
        s = b.score("a", "b")
        assert 0.0 <= s <= 1.0

    def test_batch(self) -> None:
        """Return one Python float for every submitted pair."""
        b = self._mock_backend()
        scores = b.score_batch([("a", "b"), ("c", "d")])
        assert len(scores) == 2
        assert all(isinstance(s, float) for s in scores)

    def test_empty_batch(self) -> None:
        """Return an empty list when there are no pairs to score."""
        b = self._mock_backend()
        assert b.score_batch([]) == []

    def test_ensure_loaded_uses_local_onnx_without_hub_download(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Load an explicitly permitted legacy bundle using local tokeniser files."""
        monkeypatch.setenv("DIRECTOR_ONNX_REQUIRE_MANIFEST", "0")
        calls: dict[str, Any] = {}
        model_dir = tmp_path / "nli-lite"
        model_dir.mkdir()
        (model_dir / "model.onnx").write_bytes(b"fake-onnx")
        (model_dir / "tokenizer.json").write_text('{"version": "1.0"}')

        class FakeSession:
            def __init__(self, path: str, *, providers: list[str]) -> None:
                calls["onnx_path"] = path
                calls["providers"] = providers

            def get_inputs(self) -> list[Any]:
                return []

            def run(
                self, outputs: object, inputs: dict[str, object]
            ) -> list[npt.NDArray[np.float64]]:
                return [np.array([[3.0, 0.0]], dtype=float)]

        class FakeTokenizer:
            @classmethod
            def from_pretrained(
                cls,
                model_path: str,
                *,
                revision: str,
                **kwargs: object,
            ) -> Callable[..., dict[str, object]]:
                calls["tokenizer_model_path"] = model_path
                calls["tokenizer_revision"] = revision
                calls["tokenizer_kwargs"] = kwargs
                return lambda premise, hypothesis, **kwargs: {}

        fake_ort = _dynamic_module("onnxruntime")
        fake_ort.InferenceSession = FakeSession
        fake_transformers = _dynamic_module("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

        backend = DistilledNLIBackend(model_path=str(model_dir))
        score = backend.score("The invoice is paid.", "The invoice is settled.")

        assert backend._ready is True
        assert backend._session is not None
        assert score > 0.95
        assert calls["onnx_path"] == str(model_dir / "model.onnx")
        assert calls["providers"] == ["CPUExecutionProvider"]
        assert calls["tokenizer_model_path"] == str(model_dir)
        assert calls["tokenizer_kwargs"] == {"local_files_only": True}

    def test_local_onnx_rejects_path_outside_allowed_root(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Reject an export outside the trusted root before opening a session."""
        calls: dict[str, Any] = {}
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "model.onnx").write_bytes(b"fake")

        class FakeSession:
            def __init__(self, path: str, *, providers: list[str]) -> None:
                calls["onnx_path"] = path
                calls["providers"] = providers

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, model_path: str, *, revision: str) -> MagicMock:
                calls["tokenizer_model_path"] = model_path
                return MagicMock()

        fake_ort = _dynamic_module("onnxruntime")
        fake_ort.InferenceSession = FakeSession
        fake_transformers = _dynamic_module("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setenv("DIRECTOR_ONNX_ALLOWED_DIRS", str(allowed))

        backend = DistilledNLIBackend(model_path=str(outside))
        with pytest.raises(PermissionError, match="DIRECTOR_ONNX_ALLOWED_DIRS"):
            backend._load_onnx()

        assert "onnx_path" not in calls

    def test_local_onnx_rejects_model_file_symlink_escape(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Keep the legacy model file inside its allowed export directory."""
        monkeypatch.setenv("DIRECTOR_ONNX_REQUIRE_MANIFEST", "0")
        calls: dict[str, Any] = {}
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        external = tmp_path / "external"
        external.mkdir()
        (external / "model.onnx").write_bytes(b"fake")
        model_dir = allowed / "bundle"
        model_dir.mkdir()
        (model_dir / "model.onnx").symlink_to(external / "model.onnx")

        class FakeSession:
            def __init__(self, path: str, *, providers: list[str]) -> None:
                calls["onnx_path"] = path
                calls["providers"] = providers

        class FakeTokenizer:
            @classmethod
            def from_pretrained(cls, model_path: str, *, revision: str) -> MagicMock:
                calls["tokenizer_model_path"] = model_path
                return MagicMock()

        fake_ort = _dynamic_module("onnxruntime")
        fake_ort.InferenceSession = FakeSession
        fake_transformers = _dynamic_module("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setenv("DIRECTOR_ONNX_ALLOWED_DIRS", str(allowed))

        backend = DistilledNLIBackend(model_path=str(model_dir))
        with pytest.raises(PermissionError, match="escapes model directory"):
            backend._load_onnx()

        assert "onnx_path" not in calls

    def test_ensure_loaded_downloads_remote_onnx_with_pinned_revision(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Use one pinned revision for remote model and tokeniser files."""
        calls: dict[str, Any] = {}
        downloaded = tmp_path / "downloaded-model.onnx"
        downloaded.write_bytes(b"fake-onnx")

        class FakeSession:
            def __init__(self, path: str, *, providers: list[str]) -> None:
                calls["onnx_path"] = path
                calls["providers"] = providers

            def get_inputs(self) -> list[Any]:
                return []

            def run(
                self, outputs: object, inputs: dict[str, object]
            ) -> list[npt.NDArray[np.float64]]:
                return [np.array([[0.0, 3.0]], dtype=float)]

        class FakeTokenizer:
            @classmethod
            def from_pretrained(
                cls, model_path: str, *, revision: str
            ) -> Callable[..., dict[str, object]]:
                calls["tokenizer_model_path"] = model_path
                calls["tokenizer_revision"] = revision
                return lambda premise, hypothesis, **kwargs: {}

        def hf_hub_download(repo_id: str, filename: str, *, revision: str) -> str:
            calls["repo_id"] = repo_id
            calls["filename"] = filename
            calls["download_revision"] = revision
            return str(downloaded)

        fake_ort = _dynamic_module("onnxruntime")
        fake_ort.InferenceSession = FakeSession
        fake_transformers = _dynamic_module("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        fake_hub = _dynamic_module("huggingface_hub")
        fake_hub.hf_hub_download = hf_hub_download
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

        backend = DistilledNLIBackend(model_path="tenant/nli-lite")
        score = backend.score("Sensor torque is safe.", "Torque is unsafe.")

        assert score < 0.1
        assert calls["repo_id"] == "tenant/nli-lite"
        assert calls["filename"] == "model.onnx"
        assert calls["onnx_path"] == str(downloaded)
        assert calls["download_revision"] == calls["tokenizer_revision"]

    def test_onnx_load_failure_falls_back_to_pytorch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Fall back to PyTorch when a permitted legacy runtime fails to load."""
        monkeypatch.setenv("DIRECTOR_ONNX_REQUIRE_MANIFEST", "0")
        calls: dict[str, Any] = {}
        model_dir = tmp_path / "broken-onnx"
        model_dir.mkdir()
        (model_dir / "model.onnx").write_bytes(b"broken")
        (model_dir / "tokenizer.json").write_text('{"version": "1.0"}')

        class FakeTensor:
            def __init__(self, value: npt.NDArray[Any]) -> None:
                self.value = value

            def to(self, device: str) -> FakeTensor:
                calls.setdefault("input_devices", []).append(device)
                return self

            def cpu(self) -> FakeTensor:
                return self

            def numpy(self) -> npt.NDArray[Any]:
                return self.value

            def __getitem__(self, index: int) -> FakeTensor:
                assert index == 0
                return FakeTensor(self.value[index])

        class _NoGrad:
            def __enter__(self) -> None:
                calls["no_grad_entered"] = True

            def __exit__(
                self,
                exc_type: type[BaseException] | None,
                exc: BaseException | None,
                tb: TracebackType | None,
            ) -> None:
                calls["no_grad_exited"] = True

        class FakeTokenizer:
            @classmethod
            def from_pretrained(
                cls,
                model_path: str,
                *,
                revision: str,
                **kwargs: object,
            ) -> FakeTokenizer:
                calls["tokenizer_model_path"] = model_path
                calls["tokenizer_kwargs"] = kwargs
                return cls()

            def __call__(
                self, premise: str, hypothesis: str, **kwargs: object
            ) -> dict[str, FakeTensor]:
                calls["tokenizer_kwargs"] = kwargs
                return {"input_ids": FakeTensor(np.array([[1, 2, 3]]))}

        class FakeModel:
            @classmethod
            def from_pretrained(cls, model_path: str, *, revision: str) -> FakeModel:
                calls["model_path"] = model_path
                return cls()

            def to(self, device: str) -> FakeModel:
                calls["model_device"] = device
                return self

            def eval(self) -> FakeModel:
                calls["model_eval"] = True
                return self

            def __call__(self, **inputs: FakeTensor) -> types.SimpleNamespace:
                calls["model_inputs"] = inputs
                return types.SimpleNamespace(logits=FakeTensor(np.array([[1.0, 0.0]])))

        fake_ort = _dynamic_module("onnxruntime")
        fake_ort.InferenceSession = lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("corrupt onnx")
        )
        fake_transformers = _dynamic_module("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        fake_transformers.AutoModelForSequenceClassification = FakeModel
        fake_torch = _dynamic_module("torch")
        fake_torch.no_grad = lambda: _NoGrad()

        def softmax(logits: FakeTensor, dim: int) -> FakeTensor:
            calls["softmax_dim"] = dim
            return FakeTensor(np.array([[0.8, 0.2]], dtype=float))

        fake_torch.softmax = softmax
        monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        backend = DistilledNLIBackend(model_path=str(model_dir), device="cpu")
        with caplog.at_level("WARNING", logger="DirectorAI.DistilledNLI"):
            score = backend.score("Fact.", "Claim.")

        assert score == pytest.approx(0.8)
        assert backend._ready is True
        assert calls["model_path"] == str(model_dir)
        assert calls["model_device"] == "cpu"
        assert calls["model_eval"] is True
        assert calls["softmax_dim"] == -1
        assert "ONNX load failed" in caplog.text

    def test_remote_onnx_file_not_found_falls_back_to_pytorch(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Fall back to PyTorch when the remote graph is unavailable."""
        backend = DistilledNLIBackend(model_path="tenant/nli-lite")
        monkeypatch.setattr(
            backend,
            "_load_onnx",
            lambda: (_ for _ in ()).throw(FileNotFoundError("hub model missing")),
        )
        pytorch = MagicMock()
        monkeypatch.setattr(backend, "_load_pytorch", pytorch)

        with caplog.at_level("WARNING", logger="DirectorAI.DistilledNLI"):
            backend._ensure_loaded()

        pytorch.assert_called_once_with()
        assert backend._ready is True
        assert "ONNX load failed, falling back to PyTorch" in caplog.text

    def test_onnx_permission_error_does_not_fall_back_to_pytorch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Propagate a policy refusal before attempting the PyTorch fallback."""
        backend = DistilledNLIBackend(model_path="tenant/nli-lite")
        monkeypatch.setattr(
            backend,
            "_load_onnx",
            lambda: (_ for _ in ()).throw(PermissionError("path escape")),
        )
        pytorch = MagicMock()
        monkeypatch.setattr(backend, "_load_pytorch", pytorch)

        with pytest.raises(PermissionError, match="path escape"):
            backend.score("Fact.", "Claim.")

        pytorch.assert_not_called()

    def test_ensure_loaded_can_start_directly_with_pytorch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Open only the requested PyTorch backend on first use."""
        backend = DistilledNLIBackend(use_onnx=False)
        onnx = MagicMock()
        pytorch = MagicMock()
        monkeypatch.setattr(backend, "_load_onnx", onnx)
        monkeypatch.setattr(backend, "_load_pytorch", pytorch)

        backend._ensure_loaded()

        onnx.assert_not_called()
        pytorch.assert_called_once_with()
        assert backend._ready is True

    def test_load_pytorch_rejects_missing_model_object(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reject an empty model response after resolving the pinned checkpoint."""
        calls: dict[str, Any] = {}

        class FakeTokenizer:
            @classmethod
            def from_pretrained(
                cls, model_path: str, *, revision: str
            ) -> FakeTokenizer:
                calls["tokenizer_model_path"] = model_path
                calls["tokenizer_revision"] = revision
                return cls()

        class FakeModelFactory:
            @classmethod
            def from_pretrained(cls, model_path: str, *, revision: str) -> None:
                calls["model_path"] = model_path
                calls["model_revision"] = revision
                return None

        fake_transformers = _dynamic_module("transformers")
        fake_transformers.AutoTokenizer = FakeTokenizer
        fake_transformers.AutoModelForSequenceClassification = FakeModelFactory
        fake_torch = _dynamic_module("torch")
        monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        backend = DistilledNLIBackend(use_onnx=False)

        with pytest.raises(RuntimeError, match="did not load"):
            backend._load_pytorch()

        assert calls["tokenizer_model_path"] == DEFAULT_DISTILLED_MODEL
        assert calls["model_path"] == DEFAULT_DISTILLED_MODEL

    def test_infer_requires_loaded_tokeniser_and_model(self) -> None:
        """Report each missing inference dependency before scoring."""
        backend = DistilledNLIBackend()

        with pytest.raises(RuntimeError, match="tokeniser not loaded"):
            backend._infer("premise", "hypothesis")

        backend._tokeniser = lambda *_args, **_kwargs: {}
        with pytest.raises(RuntimeError, match="PyTorch model not loaded"):
            backend._infer("premise", "hypothesis")


# ── PyTorch fallback path (mocked) ─────────────────────────────────────


@__import__("pytest").mark.skipif(
    not __import__("importlib").util.find_spec("torch"),
    reason="torch not installed",
)
class TestPyTorchPath:
    """Check the Python float and entailment score from PyTorch."""

    def _mock_backend(self) -> DistilledNLIBackend:
        import torch

        b = DistilledNLIBackend(use_onnx=False)
        mock_model = MagicMock()
        mock_model.return_value = MagicMock(logits=torch.tensor([[2.0, -1.0]]))
        b._model = mock_model
        b._torch = torch

        mock_tok = MagicMock()
        mock_tok.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }
        b._tokeniser = mock_tok
        b._ready = True
        b._device = "cpu"
        return b

    def test_score_pytorch(self) -> None:
        """Convert strongly entailing PyTorch logits to a high Python float."""
        b = self._mock_backend()
        s = b.score("premise", "hypothesis")
        assert isinstance(s, float)
        assert s > 0.9


# ── Backend registry ───────────────────────────────────────────────────


class TestRegistry:
    """Check discovery of the distilled backend by its public name."""

    def test_nli_lite_registered(self) -> None:
        """Expose the nli-lite backend through registry enumeration."""
        from director_ai.core.scoring.backends import list_backends

        assert "nli-lite" in list_backends()
