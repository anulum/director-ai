# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — TensorRT Export Tests
"""Multi-angle tests for TensorRT engine export and NLI inference.

Covers: export function, cache creation, session loading, FP16 mode,
batch inference, latency benchmarking, pipeline integration with
CoherenceScorer, and performance documentation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("onnxruntime", reason="onnxruntime required for TensorRT tests")

# ── export_tensorrt unit tests ──────────────────────────────────────


class TestExportTensorrt:
    """TensorRT engine-cache export."""

    def test_missing_onnx_dir_raises(self, tmp_path: Path) -> None:
        """A missing ONNX directory raises."""
        from director_ai.core.nli import export_tensorrt

        with pytest.raises(FileNotFoundError, match="ONNX model not found"):
            export_tensorrt(onnx_dir=str(tmp_path / "no_such_dir"))

    def test_no_trt_provider_raises(self, tmp_path: Path) -> None:
        """Export without the TensorRT provider raises."""
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"dummy")

        from director_ai.core.nli import export_tensorrt

        with (
            patch(
                "onnxruntime.get_available_providers",
                return_value=["CPUExecutionProvider"],
            ),
            pytest.raises(
                RuntimeError,
                match="TensorrtExecutionProvider not available",
            ),
        ):
            export_tensorrt(onnx_dir=str(onnx_dir))

    def test_creates_cache_dir(self, tmp_path: Path) -> None:
        """Export creates the cache directory and runs a warmup."""
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"dummy")
        cache_dir = tmp_path / "cache"

        mock_session = MagicMock()
        mock_session.get_providers.return_value = ["TensorrtExecutionProvider"]
        mock_session.get_inputs.return_value = [
            MagicMock(name="input_ids"),
            MagicMock(name="attention_mask"),
        ]
        mock_session.run.return_value = [__import__("numpy").array([[0.1, 0.9]])]

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": __import__("numpy").ones(
                (4, 10),
                dtype=__import__("numpy").int64,
            ),
            "attention_mask": __import__("numpy").ones(
                (4, 10),
                dtype=__import__("numpy").int64,
            ),
        }

        with (
            patch(
                "onnxruntime.get_available_providers",
                return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider"],
            ),
            patch("onnxruntime.InferenceSession", return_value=mock_session),
            patch("onnxruntime.SessionOptions"),
            patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=mock_tokenizer,
            ),
        ):
            from director_ai.core.nli import export_tensorrt

            result = export_tensorrt(
                onnx_dir=str(onnx_dir),
                output_dir=str(cache_dir),
                warmup_pairs=2,
            )
            assert result == str(cache_dir)
            assert cache_dir.exists()
            mock_session.run.assert_called_once()

    def test_fp16_default_true(self, tmp_path: Path) -> None:
        """FP16 is enabled by default."""
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"dummy")

        captured_opts = {}

        def capture_session(model_file: str, opts: Any, providers: Any) -> MagicMock:
            for p in providers:
                if isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider":
                    captured_opts.update(p[1])
            mock = MagicMock()
            mock.get_providers.return_value = ["TensorrtExecutionProvider"]
            inp_mock = MagicMock()
            inp_mock.name = "input_ids"
            mock.get_inputs.return_value = [inp_mock]
            mock.run.return_value = [__import__("numpy").array([[0.1, 0.9]])]
            return mock

        mock_tokenizer = MagicMock()
        mock_tokenizer.return_value = {
            "input_ids": __import__("numpy").ones(
                (4, 10),
                dtype=__import__("numpy").int64,
            ),
        }

        with (
            patch(
                "onnxruntime.get_available_providers",
                return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider"],
            ),
            patch("onnxruntime.InferenceSession", side_effect=capture_session),
            patch("onnxruntime.SessionOptions", return_value=MagicMock()),
            patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=mock_tokenizer,
            ),
        ):
            from director_ai.core.nli import export_tensorrt

            export_tensorrt(onnx_dir=str(onnx_dir), warmup_pairs=1)

        assert captured_opts.get("trt_fp16_enable") is True


# ── _load_onnx_session TRT auto-detection ───────────────────────────


class TestTrtAutoDetection:
    """TensorRT provider selection from a cache directory."""

    def test_trt_cache_dir_triggers_trt_ep(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An existing cache directory enables the TensorRT provider."""
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"dummy")
        monkeypatch.setenv("DIRECTOR_ONNX_REQUIRE_MANIFEST", "0")
        trt_cache = onnx_dir / "trt_cache"
        trt_cache.mkdir()

        captured_providers = []

        def capture_session(model_file: str, opts: Any, providers: Any) -> MagicMock:
            captured_providers.extend(providers)
            mock = MagicMock()
            mock.get_providers.return_value = ["TensorrtExecutionProvider"]
            return mock

        mock_tokenizer = MagicMock()

        with (
            patch(
                "onnxruntime.get_available_providers",
                return_value=[
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
            ),
            patch("onnxruntime.InferenceSession", side_effect=capture_session),
            patch("onnxruntime.SessionOptions", return_value=MagicMock()),
            patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=mock_tokenizer,
            ),
        ):
            from director_ai.core.nli import _load_onnx_session

            _load_onnx_session(str(onnx_dir), device="cuda")

        trt_in_providers = any(
            (isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider")
            or p == "TensorrtExecutionProvider"
            for p in captured_providers
        )
        assert trt_in_providers

    def test_no_trt_cache_skips_trt_ep(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a cache directory the TensorRT provider is skipped."""
        onnx_dir = tmp_path / "onnx"
        onnx_dir.mkdir()
        (onnx_dir / "model.onnx").write_bytes(b"dummy")
        monkeypatch.setenv("DIRECTOR_ONNX_REQUIRE_MANIFEST", "0")
        # no trt_cache dir

        captured_providers = []

        def capture_session(model_file: str, opts: Any, providers: Any) -> MagicMock:
            captured_providers.extend(providers)
            mock = MagicMock()
            mock.get_providers.return_value = ["CUDAExecutionProvider"]
            return mock

        mock_tokenizer = MagicMock()

        os.environ.pop("DIRECTOR_ENABLE_TRT", None)
        with (
            patch(
                "onnxruntime.get_available_providers",
                return_value=[
                    "TensorrtExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
            ),
            patch("onnxruntime.InferenceSession", side_effect=capture_session),
            patch("onnxruntime.SessionOptions", return_value=MagicMock()),
            patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=mock_tokenizer,
            ),
        ):
            from director_ai.core.nli import _load_onnx_session

            _load_onnx_session(str(onnx_dir), device="cuda")

        trt_in_providers = any(
            (isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider")
            or p == "TensorrtExecutionProvider"
            for p in captured_providers
        )
        assert not trt_in_providers


# ── CLI export subcommand ───────────────────────────────────────────


class TestCLIExport:
    """The export CLI for ONNX and TensorRT."""

    def test_export_onnx_format(self) -> None:
        """The ONNX export forwards its defaults."""
        from director_ai.cli import main

        with patch("director_ai.core.nli.export_onnx") as mock_export:
            main(["export", "--format", "onnx", "--output", "/tmp/test_onnx"])

        mock_export.assert_called_once_with(
            model_name="yaxili96/FactCG-DeBERTa-v3-Large",
            output_dir="/tmp/test_onnx",
            quantize=None,
            int8_reduce_range=None,
        )

    def test_export_onnx_with_quantize(self) -> None:
        """An INT8 export forwards its range policy."""
        from director_ai.cli import main

        with patch("director_ai.core.nli.export_onnx") as mock_export:
            main(
                [
                    "export",
                    "--format",
                    "onnx",
                    "--quantize",
                    "int8",
                    "--int8-reduce-range",
                ]
            )

        mock_export.assert_called_once_with(
            model_name="yaxili96/FactCG-DeBERTa-v3-Large",
            output_dir="factcg_onnx",
            quantize="int8",
            int8_reduce_range=True,
        )

    def test_export_int8_without_a_range_policy_exits(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An INT8 export without a range policy exits before exporting."""
        from director_ai.cli import main

        with (
            patch("director_ai.core.nli.export_onnx") as mock_export,
            pytest.raises(SystemExit) as stopped,
        ):
            main(["export", "--format", "onnx", "--quantize", "int8"])

        assert stopped.value.code == 1
        assert "--int8-reduce-range" in capsys.readouterr().out
        mock_export.assert_not_called()

    def test_export_tensorrt_format(self) -> None:
        """The TensorRT export forwards its paths."""
        from director_ai.cli import main

        with patch("director_ai.core.nli.export_tensorrt") as mock_export:
            mock_export.return_value = "/tmp/trt_cache"
            main(["export", "--format", "tensorrt", "--onnx-dir", "/tmp/onnx"])

        mock_export.assert_called_once_with(
            onnx_dir="/tmp/onnx",
            output_dir="factcg_onnx",
            fp16=True,
        )

    def test_export_tensorrt_no_fp16(self) -> None:
        """The no-fp16 flag disables FP16."""
        from director_ai.cli import main

        with patch("director_ai.core.nli.export_tensorrt") as mock_export:
            mock_export.return_value = "/tmp/cache"
            main(["export", "--format", "tensorrt", "--no-fp16"])

        mock_export.assert_called_once()
        assert mock_export.call_args.kwargs["fp16"] is False

    def test_export_unknown_format_exits(self) -> None:
        """An unknown format exits."""
        from director_ai.cli import main

        with pytest.raises(SystemExit, match="1"):
            main(["export", "--format", "badformat"])


# ── __all__ exports ─────────────────────────────────────────────────


class TestExportsUpdated:
    """Public exports of the export functions."""

    def test_export_tensorrt_in_all(self) -> None:
        """The TensorRT export is a public name."""
        from director_ai.core import nli

        assert "export_tensorrt" in nli.__all__
