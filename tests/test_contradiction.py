# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — contradiction scorer tests (model-mocked, offline)

"""Tests of the NLI contradiction scorer, offline, over a numpy-backed fake torch.

The scorer is model-backed. Faking torch with numpy, whose softmax is exact,
lets the real inference and loading code run in lean CI, with the production
maths and the assertions unchanged.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType, SimpleNamespace
from typing import Any, Literal

import numpy as np
import pytest

from director_ai.core.scoring.contradiction import (
    ContradictionResult,
    ContradictionScorer,
)

# ── numpy-backed fake torch ─────────────────────────────────────────────
# The contradiction scorer is model-backed, so its full test runs only where
# torch/transformers are installed (skipped in lean CI, where the module shows
# ~41% coverage despite being correct). To exercise the real inference path in
# CI without the heavy ML stack, torch is faked with a numpy backend: softmax is
# numerically exact, so the production math and the assertions stay valid.


class _FakeTensor:
    def __init__(self, data: object) -> None:
        self._a = np.asarray(data, dtype=float)

    def to(self, _device: object) -> _FakeTensor:
        return self

    @property
    def device(self) -> str:
        return "cpu"

    def __getitem__(self, idx: Any) -> _FakeTensor:
        return _FakeTensor(self._a[idx])

    def item(self) -> float:
        return float(self._a)

    def tolist(self) -> object:
        return self._a.tolist()


def _fake_tensor(data: object, dtype: object = None) -> _FakeTensor:
    return _FakeTensor(data)


def _fake_softmax(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
    a = np.asarray(tensor._a, dtype=float)
    shifted = np.exp(a - a.max(axis=dim, keepdims=True))
    return _FakeTensor(shifted / shifted.sum(axis=dim, keepdims=True))


class _FakeNoGrad:
    def __enter__(self) -> _FakeNoGrad:
        return self

    def __exit__(self, *_exc: object) -> Literal[False]:
        return False


def _build_fake_torch() -> ModuleType:
    module = ModuleType("torch")
    module.__dict__.update(
        tensor=_fake_tensor,
        softmax=_fake_softmax,
        no_grad=_FakeNoGrad,
        float32="float32",
        cuda=SimpleNamespace(is_available=lambda: False),
    )
    return module


torch = _build_fake_torch()


@pytest.fixture(autouse=True)
def _fake_ml_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    """Install the numpy-backed fake torch and a fake transformers module.

    The scorer imports both lazily inside its methods, so injecting them into
    ``sys.modules`` lets the real inference/loading code run without the heavy
    dependencies. The same fake ``torch`` object backs the test's own assertions.
    """
    fake_transformers = ModuleType("transformers")
    fake_transformers.__dict__.update(
        AutoTokenizer=SimpleNamespace(from_pretrained=None),
        AutoModelForSequenceClassification=SimpleNamespace(from_pretrained=None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)


class _StubConfig:
    """The ``config`` of a model: only its label map."""

    def __init__(self, id2label: Mapping[int, str] | None) -> None:
        """Hold the label map."""
        self.id2label = id2label


class _PassThrough:
    """Carries the hypotheses through the ``.to(device)`` call the scorer makes."""

    def __init__(self, hyps: Sequence[str]) -> None:
        """Hold the hypotheses of one batch."""
        self.hyps = list(hyps)

    def to(self, _device: object) -> _PassThrough:
        """Stay where it is, as a tensor already on the device does."""
        return self


class _StubModel:
    """Returns fixed per-pair logits; contradiction is index 2."""

    def __init__(
        self,
        logits_by_hyp: Mapping[str, list[float]],
        id2label: Mapping[int, str] | None = None,
    ) -> None:
        """Hold the logits per hypothesis and the label map."""
        self._logits_by_hyp = logits_by_hyp
        self.config = _StubConfig(
            id2label or {0: "entailment", 1: "neutral", 2: "contradiction"}
        )
        self.device = "cpu"

    def eval(self) -> _StubModel:
        """Return the model, as ``torch.nn.Module.eval`` does."""
        return self

    def to(self, _device: object) -> _StubModel:
        """Return the model, as ``torch.nn.Module.to`` does."""
        return self

    def __call__(self, *, _hyps: _PassThrough, **_enc: object) -> SimpleNamespace:
        """Return the fixed logits of each hypothesis in the batch."""
        rows = [self._logits_by_hyp[h] for h in _hyps.hyps]
        return SimpleNamespace(logits=torch.tensor(rows, dtype=torch.float32))


class _StubTokenizer:
    """Passes the raw hypotheses through so the stub model can look them up."""

    def __call__(
        self, premises: Sequence[str], hypotheses: Sequence[str], **kw: object
    ) -> dict[str, _PassThrough]:
        """Encode the batch as its hypotheses."""
        return {"_hyps": _PassThrough(hypotheses)}


def _scorer(
    logits_by_hyp: Mapping[str, list[float]], *, threshold: float = 0.2
) -> ContradictionScorer:
    """Return a scorer over the stub model, contradiction at index 2."""
    model = _StubModel(logits_by_hyp)
    return ContradictionScorer(
        model, _StubTokenizer(), contradiction_idx=2, threshold=threshold
    )


def test_requires_model_and_tokenizer() -> None:
    """A missing model is refused."""
    with pytest.raises(ValueError, match="required"):
        ContradictionScorer(None, object(), contradiction_idx=2)


def test_contradiction_probability_is_softmax_of_class() -> None:
    """The score is the softmax probability of the contradiction class."""
    # logits favouring contradiction (index 2)
    sc = _scorer({"bad claim": [0.0, 0.0, 5.0]})
    p = sc.contradiction("the fact", "bad claim")
    assert p == pytest.approx(torch.softmax(torch.tensor([0.0, 0.0, 5.0]), 0)[2].item())
    assert p > 0.9


def test_entailed_claim_low_contradiction() -> None:
    """An entailed claim scores low."""
    sc = _scorer({"good claim": [5.0, 0.0, 0.0]})  # entailment dominates
    assert sc.contradiction("the fact", "good claim") < 0.05


def test_neutral_claim_low_contradiction() -> None:
    """A neutral, unsupported claim scores low and does not contradict."""
    # A correct-but-unsupported claim is NEUTRAL, not contradiction -> must NOT halt.
    sc = _scorer({"unsupported": [0.0, 5.0, 0.0]})
    assert sc.contradiction("the fact", "unsupported") < 0.05
    assert sc.contradicts("the fact", "unsupported") is False


def test_contradicts_threshold() -> None:
    """``contradicts`` compares the score with the threshold."""
    sc = _scorer({"x": [0.0, 0.0, 1.0]}, threshold=0.5)
    p = sc.contradiction("f", "x")
    assert sc.contradicts("f", "x") is (p >= 0.5)


def test_judge_returns_result() -> None:
    """``judge`` returns the score and the verdict together."""
    sc = _scorer({"x": [0.0, 0.0, 5.0]}, threshold=0.2)
    r = sc.judge("f", "x")
    assert isinstance(r, ContradictionResult)
    assert r.contradicts is True
    assert r.contradiction > 0.9


def test_empty_text_is_zero_without_inference() -> None:
    """A missing or blank side scores 0.0 without inference."""
    sc = _scorer({})
    assert sc.contradiction("", "x") == 0.0
    assert sc.contradiction("f", "   ") == 0.0
    assert sc.contradiction("f", None) == 0.0


def test_batch_matches_single() -> None:
    """The batch scores match the single-pair scores."""
    sc = _scorer({"a": [0.0, 0.0, 5.0], "b": [5.0, 0.0, 0.0]})
    batch = sc.contradiction_batch([("f", "a"), ("f", "b")])
    assert batch[0] > 0.9
    assert batch[1] < 0.05
    assert sc.contradiction_batch([]) == []


def test_resolve_contradiction_idx_variants() -> None:
    """The contradiction index is found from the label map, or not at all."""
    assert (
        ContradictionScorer._resolve_contradiction_idx(
            _StubModel({}, id2label={0: "entail", 1: "neutral", 2: "CONTRADICTION"})
        )
        == 2
    )
    # 'refuted' style label also recognised
    assert (
        ContradictionScorer._resolve_contradiction_idx(
            _StubModel({}, id2label={0: "SUPPORTED", 1: "refuted"})
        )
        == 1
    )
    # two-class supported/not-supported has no contradiction class
    assert (
        ContradictionScorer._resolve_contradiction_idx(
            _StubModel({}, id2label={0: "LABEL_0", 1: "LABEL_1"})
        )
        is None
    )
    # a model without an id2label map resolves to None
    no_labels = type("M", (), {"config": type("C", (), {"id2label": None})()})()
    assert ContradictionScorer._resolve_contradiction_idx(no_labels) is None


def test_from_pretrained_without_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without transformers the error says it is required."""
    import builtins

    real: Callable[..., ModuleType] = builtins.__import__

    def _no_tf(name: str, *a: object, **k: object) -> ModuleType:
        """Refuse transformers and import everything else."""
        if name == "transformers":
            raise ImportError("no transformers")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", _no_tf)
    with pytest.raises(ImportError, match="requires transformers"):
        ContradictionScorer.from_pretrained()


def test_threshold_property() -> None:
    """``threshold`` reports the configured value."""
    sc = _scorer({}, threshold=0.37)
    assert sc.threshold == pytest.approx(0.37)


def test_from_pretrained_loads_and_resolves_contradiction_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading resolves the contradiction index from the model."""
    import transformers

    model = _StubModel({}, id2label={0: "entailment", 1: "neutral", 2: "contradiction"})
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: _StubTokenizer(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        lambda *a, **k: model,
    )
    sc = ContradictionScorer.from_pretrained(
        "some/model", revision="0" * 40, threshold=0.3
    )
    assert sc.threshold == pytest.approx(0.3)
    assert sc._ci == 2


def test_from_pretrained_rejects_model_without_contradiction_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model without a contradiction class is refused."""
    import transformers

    two_class = _StubModel({}, id2label={0: "supported", 1: "not_supported"})
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: _StubTokenizer(),
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        lambda *a, **k: two_class,
    )
    with pytest.raises(ValueError, match="no contradiction class"):
        ContradictionScorer.from_pretrained("two/class", revision="0" * 40)


def test_from_pretrained_moves_model_to_requested_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A requested CUDA device moves the model there."""
    import torch
    import transformers

    model = _StubModel({}, id2label={0: "entailment", 1: "neutral", 2: "contradiction"})
    moved: dict[str, str] = {}
    monkeypatch.setattr(
        model, "to", lambda device: moved.setdefault("device", device) or model
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _StubTokenizer()
    )
    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        lambda *a, **k: model,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    sc = ContradictionScorer.from_pretrained("m/x", revision="0" * 40, device=0)
    assert moved["device"] == "cuda:0"
    assert sc._ci == 2
