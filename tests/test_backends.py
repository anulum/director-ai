# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Backend Registry Tests
"""Multi-angle tests for scorer backend registry and dispatch.

Covers: backend registration, lookup, listing, DeBERTa/Lite/ONNX/Rust
backends, batch scoring, score range invariants, pipeline integration
with CoherenceScorer, and performance documentation.
"""

import importlib
import importlib.machinery
import sys
import types
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from director_ai.core.scoring.backends import (
    LiteBackend,
    ScorerBackend,
    get_backend,
    list_backends,
    register_backend,
)


class TestScorerBackendABC:
    """The abstract scorer backend contract."""

    def test_cannot_instantiate_abc(self) -> None:
        """The abstract base cannot be built."""
        with pytest.raises(TypeError):
            make_backend: Callable[..., object] = ScorerBackend
            make_backend()

    def test_subclass_must_implement_methods(self) -> None:
        """A subclass missing a method cannot be built."""

        class Incomplete(ScorerBackend):
            def score(self, premise: str, hypothesis: str) -> float:
                return 0.5

        with pytest.raises(TypeError):
            make_incomplete: Callable[..., object] = Incomplete
            make_incomplete()


class TestRegistry:
    """Registering and looking up scorer backends."""

    def test_register_and_get(self) -> None:
        """A registered backend can be looked up."""

        class Custom(ScorerBackend):
            def score(self, premise: str, hypothesis: str) -> float:
                return 0.42

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                return [0.42] * len(pairs)

        register_backend("test_custom", Custom)
        assert get_backend("test_custom") is Custom

    def test_list_includes_builtins(self) -> None:
        """The registry lists the built-in backends."""
        backends = list_backends()
        assert "deberta" in backends
        assert "onnx" in backends
        assert "minicheck" in backends
        assert "lite" in backends

    def test_unknown_backend_raises(self) -> None:
        """An unknown backend name raises ``KeyError``."""
        with pytest.raises(KeyError, match="nonexistent"):
            get_backend("nonexistent")

    def test_register_non_subclass_raises(self) -> None:
        """Registering a non-backend raises ``TypeError``."""
        with pytest.raises(TypeError):
            register: Callable[..., object] = register_backend
            register("bad", str)


class TestLiteBackend:
    """The lightweight heuristic backend."""

    def test_score_returns_float(self) -> None:
        """A score is a float in [0, 1]."""
        b = LiteBackend()
        s = b.score("The sky is blue.", "The sky is blue.")
        assert isinstance(s, float)
        assert 0.0 <= s <= 1.0

    def test_score_batch(self) -> None:
        """A batch gives one score per pair."""
        b = LiteBackend()
        results = b.score_batch([("a", "b"), ("c", "d")])
        assert len(results) == 2


class TestNLIScorerCustomBackend:
    """``NLIScorer`` with a custom backend."""

    def test_accepts_backend_instance(self) -> None:
        """A backend instance is accepted."""
        from director_ai.core.scoring.nli import NLIScorer

        class ConstBackend(ScorerBackend):
            def score(self, premise: str, hypothesis: str) -> float:
                return 0.33

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                return [0.33] * len(pairs)

        scorer = NLIScorer(backend=ConstBackend())
        assert scorer.score("a", "b") == 0.33
        assert scorer.score_batch([("a", "b")]) == [0.33]

    def test_rejects_invalid_backend_type(self) -> None:
        """A backend of the wrong type is refused."""
        from director_ai.core.scoring.nli import NLIScorer

        with pytest.raises(TypeError):
            make_scorer: Callable[..., object] = NLIScorer
            make_scorer(backend=42)

    def test_custom_backend_model_available(self) -> None:
        """A custom backend counts as an available model."""
        from director_ai.core.scoring.nli import NLIScorer

        class Dummy(ScorerBackend):
            def score(self, premise: str, hypothesis: str) -> float:
                return 0.5

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                return [0.5] * len(pairs)

        scorer = NLIScorer(backend=Dummy())
        assert scorer.model_available is True


class TestRustBackend:
    """The optional Rust backend."""

    def test_rust_registration_conditional(self) -> None:
        """The Rust backend is registered only when it imports."""
        backends = list_backends()
        # Entry-point always registers RustBackend; actual FFI availability
        # is checked at instantiation time, not registration.
        assert "rust" in backends
        assert "backfire" in backends

    def test_rust_backend_class_exists(self) -> None:
        """The Rust backend class is defined."""
        from director_ai.core.scoring.backends import RustBackend

        assert issubclass(RustBackend, ScorerBackend)

    def test_rust_instantiation_without_backfire_raises(self) -> None:
        """Without the kernel the Rust backend cannot be built."""
        from unittest.mock import patch

        from director_ai.core.scoring.backends import RustBackend

        with (
            patch.dict("sys.modules", {"backfire_kernel": None}),
            pytest.raises((ImportError, ModuleNotFoundError)),
        ):
            RustBackend()

    def test_agent_falls_back_without_rust(self) -> None:
        """The agent falls back to the Python scorer without Rust."""
        from director_ai.core.agent import CoherenceAgent

        agent = CoherenceAgent()
        # Should not raise — falls back to Python scorer
        assert agent.scorer is not None

    def test_rust_backend_forwards_config_and_score_object(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The threshold and the callback reach the Rust scorer, and a score object is read."""
        from director_ai.core.scoring.backends import RustBackend

        created: dict[str, object] = {}

        class FakeBackfireConfig:
            def __init__(self, coherence_threshold: float) -> None:
                self.coherence_threshold = coherence_threshold

        class FakeRustCoherenceScorer:
            def __init__(
                self, config: FakeBackfireConfig, knowledge_callback: object
            ) -> None:
                created["threshold"] = config.coherence_threshold
                created["knowledge_callback"] = knowledge_callback

            def review(self, premise: str, hypothesis: str) -> tuple[bool, object]:
                created["review"] = (premise, hypothesis)
                return True, SimpleNamespace(score=0.73)

        fake_backfire = types.ModuleType("backfire_kernel")
        fake_backfire.__dict__["BackfireConfig"] = FakeBackfireConfig
        fake_backfire.__dict__["RustCoherenceScorer"] = FakeRustCoherenceScorer
        monkeypatch.setitem(sys.modules, "backfire_kernel", fake_backfire)

        callback = object()
        backend = RustBackend(threshold=0.82, knowledge_callback=callback)

        assert backend.score("claim", "evidence") == 0.73
        assert created == {
            "threshold": 0.82,
            "knowledge_callback": callback,
            "review": ("claim", "evidence"),
        }

    def test_rust_backend_batch_accepts_numeric_review_result(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A batch accepts numeric review results."""
        from director_ai.core.scoring.backends import RustBackend

        class FakeBackfireConfig:
            def __init__(self, coherence_threshold: float) -> None:
                self.coherence_threshold = coherence_threshold

        class FakeRustCoherenceScorer:
            def __init__(self, config: object, knowledge_callback: object) -> None:
                self.calls: list[tuple[str, str]] = []

            def review(self, premise: str, hypothesis: str) -> tuple[bool, object]:
                self.calls.append((premise, hypothesis))
                return True, 0.61 + (0.1 * len(self.calls))

        fake_backfire = types.ModuleType("backfire_kernel")
        fake_backfire.__dict__["BackfireConfig"] = FakeBackfireConfig
        fake_backfire.__dict__["RustCoherenceScorer"] = FakeRustCoherenceScorer
        monkeypatch.setitem(sys.modules, "backfire_kernel", fake_backfire)

        backend = RustBackend()

        assert backend.score_batch([("p1", "h1"), ("p2", "h2")]) == [
            pytest.approx(0.71),
            pytest.approx(0.81),
        ]


class TestBackendWrappers:
    """The wrappers that select an optional backend."""

    @pytest.mark.parametrize(
        ("wrapper_name", "expected_backend"),
        [
            ("DeBERTaBackend", "deberta"),
            ("OnnxBackend", "onnx"),
            ("MiniCheckBackend", "minicheck"),
        ],
    )
    def test_nli_wrappers_select_backend_and_forward_scores(
        self, monkeypatch: pytest.MonkeyPatch, wrapper_name: str, expected_backend: str
    ) -> None:
        """Each NLI wrapper selects its backend and forwards scores."""
        import director_ai.core.scoring.backends as backends_mod

        created: dict[str, object] = {}

        class FakeNLIScorer:
            def __init__(self, *, backend: str, **kwargs: object) -> None:
                created["backend"] = backend
                created["kwargs"] = kwargs

            def score(self, premise: str, hypothesis: str) -> float:
                created["score"] = (premise, hypothesis)
                return 0.44

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                created["batch"] = pairs
                return [0.45 for _ in pairs]

        fake_nli = types.ModuleType("director_ai.core.scoring.nli")
        fake_nli.__dict__["NLIScorer"] = FakeNLIScorer
        monkeypatch.setitem(sys.modules, "director_ai.core.scoring.nli", fake_nli)

        wrapper_cls = getattr(backends_mod, wrapper_name)
        wrapper = wrapper_cls(device="cpu", cache_dir="/tmp/director-ai")

        assert wrapper.score("premise", "hypothesis") == 0.44
        assert wrapper.score_batch([("p1", "h1"), ("p2", "h2")]) == [0.45, 0.45]
        assert created == {
            "backend": expected_backend,
            "kwargs": {"device": "cpu", "cache_dir": "/tmp/director-ai"},
            "score": ("premise", "hypothesis"),
            "batch": [("p1", "h1"), ("p2", "h2")],
        }

    def test_rules_wrapper_selects_rules_file_and_forwards_scores(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The rules wrapper passes its file and forwards scores."""
        import director_ai.core.scoring.backends as backends_mod

        created: dict[str, object] = {}

        class FakeRulesBackend:
            def __init__(self, *, rules_file: str | None) -> None:
                created["rules_file"] = rules_file

            def score(self, premise: str, hypothesis: str) -> float:
                created["score"] = (premise, hypothesis)
                return 0.12

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                created["batch"] = pairs
                return [0.13 for _ in pairs]

        fake_rules = types.ModuleType("director_ai.core.scoring.rules_scorer")
        fake_rules.__dict__["RulesBackend"] = FakeRulesBackend
        monkeypatch.setitem(
            sys.modules,
            "director_ai.core.scoring.rules_scorer",
            fake_rules,
        )

        wrapper = backends_mod.RulesBackendWrapper(rules_file="rules.yaml")

        assert wrapper.score("claim", "policy") == 0.12
        assert wrapper.score_batch([("claim 1", "policy 1")]) == [0.13]
        assert created == {
            "rules_file": "rules.yaml",
            "score": ("claim", "policy"),
            "batch": [("claim 1", "policy 1")],
        }

    def test_embed_wrapper_selects_model_device_cache_and_forwards_scores(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The embedding wrapper forwards the model pin and converts similarity."""
        import director_ai.core.scoring.backends as backends_mod

        created: dict[str, object] = {}

        revision = "a" * 40

        class FakeEmbedBackend:
            def __init__(
                self,
                *,
                model_name: str,
                device: str | None,
                cache_dir: str | None,
                model_revision: str | None,
            ) -> None:
                created["init"] = (model_name, device, cache_dir, model_revision)

            def score(self, premise: str, hypothesis: str) -> float:
                created["score"] = (premise, hypothesis)
                return 0.23

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                created["batch"] = pairs
                return [0.24 for _ in pairs]

        fake_embed = types.ModuleType("director_ai.core.scoring.embed_scorer")
        fake_embed.__dict__["EmbedBackend"] = FakeEmbedBackend
        monkeypatch.setitem(
            sys.modules,
            "director_ai.core.scoring.embed_scorer",
            fake_embed,
        )

        wrapper = backends_mod.EmbedBackendWrapper(
            model_name="local/embed",
            device="cuda",
            cache_dir="/cache",
            model_revision=revision,
        )

        # EmbedBackend reports *similarity* (1 = supported); the wrapper must
        # expose *divergence* (1 = contradicted) to honour the ScorerBackend
        # contract, so similarity 0.23 -> divergence 0.77.
        assert wrapper.score("premise", "hypothesis") == pytest.approx(0.77)
        assert wrapper.score_batch([("p", "h")]) == pytest.approx([0.76])
        assert created == {
            "init": ("local/embed", "cuda", "/cache", revision),
            "score": ("premise", "hypothesis"),
            "batch": [("p", "h")],
        }

    def test_distilled_wrapper_selects_artifact_mode_and_forwards_scores(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The distilled wrapper passes its artifact and mode, and forwards scores."""
        import director_ai.core.scoring.backends as backends_mod

        created: dict[str, object] = {}

        class FakeDistilledNLIBackend:
            def __init__(
                self, *, model_path: str, use_onnx: bool, device: str | None
            ) -> None:
                created["init"] = (model_path, use_onnx, device)

            def score(self, premise: str, hypothesis: str) -> float:
                created["score"] = (premise, hypothesis)
                return 0.34

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                created["batch"] = pairs
                return [0.35 for _ in pairs]

        fake_distilled = types.ModuleType("director_ai.core.scoring.distilled_scorer")
        fake_distilled.__dict__["DistilledNLIBackend"] = FakeDistilledNLIBackend
        monkeypatch.setitem(
            sys.modules,
            "director_ai.core.scoring.distilled_scorer",
            fake_distilled,
        )

        wrapper = backends_mod.DistilledNLIBackendWrapper(
            model_path="/models/nli-lite",
            use_onnx=False,
            device="cuda",
        )

        # DistilledNLIBackend reports P(supported) (1 = supported); the wrapper
        # must expose *divergence* (1 = contradicted), so 0.34 -> 0.66.
        assert wrapper.score("premise", "hypothesis") == pytest.approx(0.66)
        assert wrapper.score_batch([("p", "h")]) == pytest.approx([0.65])
        assert created == {
            "init": ("/models/nli-lite", False, "cuda"),
            "score": ("premise", "hypothesis"),
            "batch": [("p", "h")],
        }

    def test_optional_backend_registration_skips_missing_dependencies(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Optional backends without their dependencies are not registered."""
        import director_ai.core.scoring.backends as backends_mod

        original_find_spec = importlib.util.find_spec

        def fake_find_spec(
            name: str, package: str | None = None
        ) -> importlib.machinery.ModuleSpec | None:
            if name in {"sentence_transformers", "backfire_kernel"}:
                return None
            return original_find_spec(name, package)

        monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
        spec = importlib.util.spec_from_file_location(
            "director_ai.core.scoring._backends_optional_dependency_test",
            backends_mod.__file__,
        )
        assert spec is not None
        assert spec.loader is not None
        isolated = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(isolated)

        # Inspect the import-time registry directly; list_backends() may add
        # separately installed entry-point backends after module import.
        assert "embed" not in isolated._REGISTRY
        assert "rust" not in isolated._REGISTRY
        assert "backfire" not in isolated._REGISTRY


class TestEntryPointDiscovery:
    """Backends discovered through entry points and wired into scoring."""

    @pytest.mark.parametrize("backend_kind", ["scorer", "vector"])
    def test_discovers_installed_backends_with_deprecations_fatal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        backend_kind: str,
    ) -> None:
        """Discover real distribution metadata on the first public lookup."""
        dist = tmp_path / "director_registry_probe-1.0.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            "Metadata-Version: 2.1\nName: director-registry-probe\nVersion: 1.0\n",
            encoding="utf-8",
        )
        (dist / "entry_points.txt").write_text(
            "[director_ai.backends]\n"
            "metadata-scorer = director_ai.core.scoring.backends:LiteBackend\n"
            "lite = director_ai.core.scoring.backends:RulesBackendWrapper\n"
            "bad-metadata-scorer = director_ai.core.vector_store:InMemoryBackend\n"
            "\n[director_ai.vector_backends]\n"
            "metadata-vector = director_ai.core.vector_store:InMemoryBackend\n"
            "memory = director_ai.core.retrieval.parent_child:ParentChildBackend\n"
            "bad-metadata-vector = director_ai.core.scoring.backends:LiteBackend\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            if backend_kind == "scorer":
                from director_ai.core.scoring import backends

                monkeypatch.setattr(backends, "_REGISTRY", dict(backends._REGISTRY))
                monkeypatch.setattr(backends, "_ENTRY_POINTS_LOADED", False)
                assert get_backend("metadata-scorer") is LiteBackend
                assert get_backend("lite") is LiteBackend
                assert list_backends()["metadata-scorer"] is LiteBackend
                assert "bad-metadata-scorer" not in list_backends()
            else:
                from director_ai.core.retrieval.vector_store import base

                monkeypatch.setattr(
                    base, "_VECTOR_REGISTRY", dict(base._VECTOR_REGISTRY)
                )
                monkeypatch.setattr(base, "_VECTOR_EP_LOADED", False)
                assert (
                    base.get_vector_backend("metadata-vector") is base.InMemoryBackend
                )
                assert base.get_vector_backend("memory") is base.InMemoryBackend
                assert (
                    base.list_vector_backends()["metadata-vector"]
                    is base.InMemoryBackend
                )
                assert "bad-metadata-vector" not in base.list_vector_backends()
        assert (
            sum(
                f"entry point bad-metadata-{backend_kind}:" in message
                for message in caplog.messages
            )
            == 1
        )


def test_backend_registry_allows_explicit_replacement() -> None:
    """An explicit registration can replace a backend."""
    from director_ai.core.scoring.backends import (
        ScorerBackend,
        get_backend,
        register_backend,
    )

    class FirstBackend(ScorerBackend):
        def score(self, premise: str, hypothesis: str) -> float:
            return 0.1

        def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.1] * len(pairs)

    class SecondBackend(ScorerBackend):
        def score(self, premise: str, hypothesis: str) -> float:
            return 0.2

        def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.2] * len(pairs)

    register_backend("test_replacement_contract", FirstBackend)
    register_backend("test_replacement_contract", SecondBackend)

    assert get_backend("test_replacement_contract") is SecondBackend


class TestScorerBackendBuildPathWiring:
    """CoherenceScorer routes non-native scorer_backend names through the registry.

    Regression for the gap where ``scorer_backend="embed"`` (and any other
    registered backend) silently produced a heuristic-only scorer because the
    build path never consulted the scorer-backend registry.
    """

    @staticmethod
    def _register(name: str, value: float) -> type:
        from director_ai.core.scoring.backends import register_backend

        class _Stub(ScorerBackend):
            def __init__(self, **kwargs: object) -> None:
                self.kwargs = kwargs

            def score(self, premise: str, hypothesis: str) -> float:
                return value

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                return [value] * len(pairs)

        register_backend(name, _Stub)
        return _Stub

    def test_registered_backend_is_wired_as_custom_nli(self) -> None:
        """A registered backend becomes the scorer's NLI."""
        from director_ai import CoherenceScorer
        from director_ai.core.scoring.backends import _REGISTRY

        name = "test_wire_embed"
        stub_cls = self._register(name, 0.9)
        try:
            scorer = CoherenceScorer(scorer_backend=name, use_nli=False)
            assert scorer._nli is not None
            assert isinstance(scorer._nli._custom_backend, stub_cls)
            assert scorer._nli.model_available is True
            assert scorer._nli.score("a", "b") == 0.9
            assert scorer._nli.score_batch([("a", "b"), ("c", "d")]) == [0.9, 0.9]
        finally:
            _REGISTRY.pop(name, None)

    def test_device_hint_forwarded_to_backend(self) -> None:
        """The device hint reaches the backend."""
        from director_ai import CoherenceScorer
        from director_ai.core.scoring.backends import _REGISTRY

        name = "test_wire_device"
        self._register(name, 0.5)
        try:
            scorer = CoherenceScorer(
                scorer_backend=name, use_nli=False, nli_device="cpu"
            )
            assert scorer._nli is not None
            assert scorer._nli._custom_backend.kwargs == {"device": "cpu"}
        finally:
            _REGISTRY.pop(name, None)

    def test_unregistered_backend_falls_back_to_heuristic(self) -> None:
        """An unregistered backend name falls back to the heuristic."""
        from director_ai import CoherenceScorer

        scorer = CoherenceScorer(scorer_backend="no-such-backend-xyz", use_nli=False)
        assert scorer._nli is None

    def test_unregistered_backend_strict_raises(self) -> None:
        """In strict mode an unregistered backend name raises."""
        from director_ai import CoherenceScorer

        with pytest.raises(KeyError):
            CoherenceScorer(
                scorer_backend="no-such-backend-xyz",
                use_nli=False,
                strict_mode=True,
            )

    def test_native_lite_backend_not_routed_through_registry(self) -> None:
        """The native lite backend does not go through the registry."""
        from director_ai import CoherenceScorer

        scorer = CoherenceScorer(scorer_backend="lite", use_nli=False)
        assert scorer._nli is not None
        assert scorer._nli.backend == "lite"
        assert scorer._nli._custom_backend is None

    def test_rules_backend_stays_heuristic_only(self) -> None:
        # "rules" is an intentional heuristic profile, not a registry backend:
        # it must keep its calibrated heuristic behaviour (no NLI surface).
        """The rules backend stays heuristic."""
        from director_ai import CoherenceScorer

        scorer = CoherenceScorer(scorer_backend="rules", use_nli=False)
        assert scorer._nli is None

    def test_groundedness_backend_verdicts_not_inverted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A groundedness-convention backend must not invert the guardrail.

        ``EmbedBackend``/``DistilledNLIBackend`` report *groundedness*
        (1 = supported); their registry wrappers convert to *divergence*
        (1 = contradicted). Regression for the inversion where, wired through
        ``CoherenceScorer``, a well-supported answer was rejected and a
        contradiction approved. Exercises the real ``EmbedBackendWrapper``
        conversion end to end with a faked underlying embedding model.
        """
        import director_ai.core.scoring.backends as backends_mod
        from director_ai import CoherenceScorer
        from director_ai.core.scoring.backends import _REGISTRY, register_backend

        class FakeGroundednessEmbed:
            """Reports similarity/groundedness: high = supported."""

            def __init__(self, **_kwargs: object) -> None: ...

            def _grounded(self, hypothesis: str) -> float:
                return 0.05 if "CONTRADICTS" in hypothesis else 0.95

            def score(self, premise: str, hypothesis: str) -> float:
                return self._grounded(hypothesis)

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                return [self._grounded(h) for _p, h in pairs]

        fake_module = types.ModuleType("director_ai.core.scoring.embed_scorer")
        fake_module.__dict__["EmbedBackend"] = FakeGroundednessEmbed
        monkeypatch.setitem(
            sys.modules, "director_ai.core.scoring.embed_scorer", fake_module
        )

        name = "test_groundedness_direction"
        register_backend(name, backends_mod.EmbedBackendWrapper)
        try:
            scorer = CoherenceScorer(scorer_backend=name, use_nli=False)
            premise = "Water boils at 100 degrees Celsius at sea level."
            _supported, cs_supported = scorer.review(
                premise, "At sea level water boils at 100C."
            )
            _contra, cs_contra = scorer.review(
                premise, "CONTRADICTS: water boils at 5 degrees."
            )
        finally:
            _REGISTRY.pop(name, None)

        # Supported answer must score HIGHER coherence than the contradiction.
        assert cs_supported.score > cs_contra.score
        assert cs_supported.score > 0.5 > cs_contra.score

    def test_custom_backend_skips_nli_checkpoint_load(self) -> None:
        """A custom backend skips loading the NLI checkpoint."""
        from director_ai.core.scoring.nli import NLIScorer

        class _Const(ScorerBackend):
            def score(self, premise: str, hypothesis: str) -> float:
                return 0.4

            def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
                return [0.4] * len(pairs)

        nli = NLIScorer(backend=_Const(), use_model=True)
        assert nli.model_available is True
        assert nli._model is None
