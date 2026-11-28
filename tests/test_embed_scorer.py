# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Embedding Scorer Tests
"""Tests for ``director_ai.core.scoring.embed_scorer``.

Covers construction, lazy loading, scoring, batch scoring, edge cases,
and backend registry integration. Uses mocked SentenceTransformer to
avoid downloading real models in CI.
"""

from __future__ import annotations

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from numpy.typing import NDArray

from director_ai.core.scoring.embed_scorer import DEFAULT_EMBED_MODEL, EmbedBackend

# ── Mock helpers ────────────────────────────────────────────────────────


def _mock_st(similarity: float = 0.8) -> MagicMock:
    """Create a mock SentenceTransformer returning controlled embeddings."""
    mock_model = MagicMock()

    def encode_fn(texts: list[str], **kwargs: object) -> NDArray[np.float32]:
        # Return normalised vectors with controlled cosine similarity
        n = len(texts)
        vecs = np.zeros((n, 10), dtype=np.float32)
        for i in range(n):
            vecs[i, 0] = 1.0  # base direction
            if i % 2 == 1:
                # Rotate second vector to get desired similarity
                angle = np.arccos(np.clip(similarity, -1, 1))
                vecs[i, 0] = np.cos(angle)
                vecs[i, 1] = np.sin(angle)
            # Normalise
            norm = np.linalg.norm(vecs[i])
            if norm > 0:
                vecs[i] /= norm
        return vecs

    mock_model.encode.side_effect = encode_fn
    return mock_model


# ── Construction ────────────────────────────────────────────────────────


class TestConstruction:
    """Check lazy loading and the configured embedding model."""

    def test_default_model_name(self) -> None:
        """The scorer selects the default model when none is supplied."""
        b = EmbedBackend()
        assert b._model_name == DEFAULT_EMBED_MODEL

    def test_custom_model(self) -> None:
        """The scorer retains a caller-supplied model name."""
        b = EmbedBackend(model_name="custom/model")
        assert b._model_name == "custom/model"

    def test_lazy_no_import_at_init(self) -> None:
        """Model is NOT loaded at __init__ time."""
        b = EmbedBackend()
        assert b._model is None

    def test_missing_sentence_transformers_raises(self) -> None:
        """Loading names the missing Sentence Transformers dependency."""
        b = EmbedBackend()
        with (
            patch.dict("sys.modules", {"sentence_transformers": None}),
            pytest.raises(ImportError, match="sentence-transformers"),
        ):
            b._ensure_model()

    def test_ensure_model_loads_sentence_transformer_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Repeated loads reuse the instance and retain its pinned revision."""
        calls: list[dict[str, str | None]] = []
        fake_module = ModuleType("sentence_transformers")

        class FakeSentenceTransformer:
            def __init__(
                self,
                model_name: str,
                *,
                device: str,
                cache_folder: str | None,
                revision: str | None,
            ) -> None:
                calls.append(
                    {
                        "model_name": model_name,
                        "device": device,
                        "cache_folder": cache_folder,
                        "revision": revision,
                    },
                )

        monkeypatch.setattr(
            fake_module, "SentenceTransformer", FakeSentenceTransformer, raising=False
        )
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
        b = EmbedBackend(
            model_name="local/embed",
            device="cuda",
            cache_dir="/models/cache",
            model_revision="a" * 40,
        )

        b._ensure_model()
        first_model = b._model
        b._ensure_model()

        assert first_model is b._model
        assert calls == [
            {
                "model_name": "local/embed",
                "device": "cuda",
                "cache_folder": "/models/cache",
                "revision": "a" * 40,
            },
        ]


# ── Scoring ─────────────────────────────────────────────────────────────


class TestScoring:
    """Check single-pair cosine similarity results and errors."""

    def _backend(self, similarity: float = 0.8) -> EmbedBackend:
        b = EmbedBackend()
        b._model = _mock_st(similarity)
        return b

    def test_score_returns_float(self) -> None:
        """A pair score is returned as a Python float."""
        b = self._backend()
        s = b.score("premise", "hypothesis")
        assert isinstance(s, float)

    def test_score_range(self) -> None:
        """The result stays between zero and one."""
        b = self._backend(0.5)
        s = b.score("a", "b")
        assert 0.0 <= s <= 1.0

    def test_high_similarity(self) -> None:
        """Closely aligned vectors receive a high similarity score."""
        b = self._backend(0.95)
        s = b.score("Water boils at 100.", "Water boils at 100.")
        assert s > 0.9

    def test_low_similarity(self) -> None:
        """Weakly aligned vectors receive a low similarity score."""
        b = self._backend(0.1)
        s = b.score("alpha", "omega")
        assert s < 0.3

    def test_identical_texts_high(self) -> None:
        """Identical vectors score close to one."""
        b = self._backend(1.0)
        s = b.score("same", "same")
        assert s > 0.99

    def test_score_raises_when_loader_does_not_set_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing loaded model raises before scoring a pair."""
        b = EmbedBackend()
        monkeypatch.setattr(b, "_ensure_model", lambda: None)

        with pytest.raises(RuntimeError, match="Embedding model not loaded"):
            b.score("premise", "hypothesis")

    def test_score_clamps_negative_and_above_one_similarity(self) -> None:
        """Values outside the score range are clamped to its endpoints."""
        negative = self._backend(-0.5)
        assert negative.score("premise", "hypothesis") == pytest.approx(0.0)

        over_one = EmbedBackend()
        over_one._model = MagicMock(
            encode=MagicMock(
                return_value=np.array(
                    [
                        [2.0, 0.0],
                        [2.0, 0.0],
                    ],
                    dtype=np.float32,
                ),
            ),
        )

        assert over_one.score("premise", "hypothesis") == pytest.approx(1.0)


# ── Batch scoring ───────────────────────────────────────────────────────


class TestBatchScoring:
    """Check batch size, score bounds and missing-model errors."""

    def test_empty_batch(self) -> None:
        """An empty batch returns an empty result list."""
        b = EmbedBackend()
        b._model = _mock_st()
        assert b.score_batch([]) == []

    def test_batch_length(self) -> None:
        """A result is returned for every input pair."""
        b = EmbedBackend()
        b._model = _mock_st(0.7)
        scores = b.score_batch([("a", "b"), ("c", "d"), ("e", "f")])
        assert len(scores) == 3

    def test_batch_scores_in_range(self) -> None:
        """All scores in the batch stay within the public range."""
        b = EmbedBackend()
        b._model = _mock_st(0.6)
        scores = b.score_batch([("a", "b")] * 5)
        for s in scores:
            assert 0.0 <= s <= 1.0

    def test_batch_raises_when_loader_does_not_set_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing loaded model raises before encoding the batch."""
        b = EmbedBackend()
        monkeypatch.setattr(b, "_ensure_model", lambda: None)

        with pytest.raises(RuntimeError, match="Embedding model not loaded"):
            b.score_batch([("premise", "hypothesis")])

    def test_batch_clamps_each_pair_independently(self) -> None:
        """Each pair is clamped independently and encoded with normalization."""
        b = EmbedBackend()
        b._model = MagicMock()
        b._model.encode.side_effect = [
            np.array([[2.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            np.array([[2.0, 0.0], [-1.0, 0.0]], dtype=np.float32),
        ]

        scores = b.score_batch([("high", "high"), ("low", "opposite")])

        assert scores == [1.0, 0.0]
        assert b._model.encode.call_args_list[0].kwargs == {
            "normalize_embeddings": True,
            "show_progress_bar": False,
            "batch_size": 64,
        }


# ── Backend registry ───────────────────────────────────────────────────


class TestRegistry:
    """Installed backend discovery and lazy dependency boundaries."""

    def test_embed_backend_registered(self) -> None:
        """Discover the installed embedding entry point without loading its model."""
        from director_ai.core.scoring.backends import EmbedBackendWrapper, list_backends

        assert list_backends()["embed"] is EmbedBackendWrapper

    def test_embed_backend_wraps_correctly(self) -> None:
        """Construct the discovered wrapper lazily and accept an empty batch."""
        from director_ai.core.scoring.backends import EmbedBackendWrapper, get_backend

        backend_class = get_backend("embed")
        assert backend_class is EmbedBackendWrapper
        backend = backend_class()
        assert isinstance(backend, EmbedBackendWrapper)
        assert backend.score_batch([]) == []

    @pytest.mark.parametrize("batch", [False, True])
    def test_registered_embed_refuses_scoring_without_dependency(
        self, batch: bool
    ) -> None:
        """Refuse scalar and batch scores when the optional import is unavailable."""
        from director_ai.core.scoring.backends import get_backend

        backend = get_backend("embed")()
        with (
            patch.dict("sys.modules", {"sentence_transformers": None}),
            pytest.raises(ImportError, match="requires sentence-transformers"),
        ):
            if batch:
                backend.score_batch([("premise", "hypothesis")])
            else:
                backend.score("premise", "hypothesis")
