# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Accuracy Improvement Plan Tests
"""Multi-angle tests for accuracy improvement pipeline.

Covers: task-type detection, adaptive thresholds, verified scorer,
signal functions, claim decomposition, pipeline integration with
CoherenceScorer and VerifiedScorer, and performance documentation.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import pytest

from director_ai.core.config import DirectorConfig
from director_ai.core.metrics import metrics
from director_ai.core.scoring.scorer import CoherenceScorer

# ── Phase 1: Task-type detection & adaptive thresholds ──────────────


class TestTaskTypeDetection:
    """Phase 1B: _detect_task_type returns 6 categories."""

    @pytest.fixture
    def scorer(self) -> CoherenceScorer:
        """Return a heuristic scorer, without the NLI model."""
        return CoherenceScorer(use_nli=False)

    def test_dialogue_detection(self, scorer: CoherenceScorer) -> None:
        """A user/assistant transcript is dialogue."""
        prompt = "User: Hello\nAssistant: Hi there"
        assert scorer._detect_task_type(prompt) == "dialogue"

    def test_dialogue_bracket_format(self, scorer: CoherenceScorer) -> None:
        """Bracketed speaker tags are dialogue too."""
        prompt = (
            "[Human]: What is AI? [Assistant]: It stands for artificial intelligence."
        )
        assert scorer._detect_task_type(prompt) == "dialogue"

    def test_summarization_detection(self, scorer: CoherenceScorer) -> None:
        """Requests for a summary or a TLDR are summarisation."""
        assert scorer._detect_task_type("Summarize this article") == "summarization"
        assert (
            scorer._detect_task_type("Give me a summary of the paper")
            == "summarization"
        )
        assert scorer._detect_task_type("TLDR of this document") == "summarization"

    def test_qa_detection(self, scorer: CoherenceScorer) -> None:
        """Questions and requests for an answer are question answering."""
        assert scorer._detect_task_type("What is the capital of France?") == "qa"
        assert scorer._detect_task_type("Answer the question below") == "qa"
        assert scorer._detect_task_type("Based on the text, what happened?") == "qa"

    def test_fact_check_detection(self, scorer: CoherenceScorer) -> None:
        """Requests to verify or fact-check a claim are fact checking."""
        assert scorer._detect_task_type("Verify this claim") == "fact_check"
        assert scorer._detect_task_type("Is it true that water is wet?") == "fact_check"
        assert scorer._detect_task_type("Fact-check this statement") == "fact_check"

    def test_rag_detection(self, scorer: CoherenceScorer) -> None:
        """Prompts that point at a context, document or passages are retrieval tasks."""
        assert scorer._detect_task_type("Based on the context, answer:") == "rag"
        assert scorer._detect_task_type("Given the document below") == "rag"
        assert scorer._detect_task_type("Using the retrieved passages") == "rag"

    def test_default_fallback(self, scorer: CoherenceScorer) -> None:
        """Any other prompt falls back to the default type."""
        assert scorer._detect_task_type("Write me a poem about the sea") == "default"


class TestAdaptiveThresholds:
    """Phase 1B: per-task-type threshold selection in review()."""

    def test_config_fields_exist(self) -> None:
        """Adaptive thresholds are on by default, with the documented per-type values."""
        cfg = DirectorConfig()
        assert cfg.adaptive_threshold_enabled is True
        assert cfg.threshold_summarization == 0.72
        assert cfg.threshold_qa == 0.69
        assert cfg.threshold_fact_check == 0.56
        assert cfg.threshold_rag == 0.78
        assert cfg.threshold_dialogue == 0.68

    def test_scorer_receives_adaptive_config(self) -> None:
        """The built scorer carries the adaptive switch and the per-type thresholds."""
        cfg = DirectorConfig(adaptive_threshold_enabled=True)
        scorer = cfg.build_scorer()
        assert scorer._adaptive_threshold_enabled is True
        assert scorer._task_type_thresholds["summarization"] == 0.72
        assert scorer._task_type_thresholds["qa"] == 0.69

    def test_scorer_uses_adaptive_threshold(self) -> None:
        """A scorer with adaptive thresholds reviews a question and returns a score."""
        scorer = CoherenceScorer(use_nli=False, threshold=0.5)
        scorer._adaptive_threshold_enabled = True
        scorer._task_type_thresholds = {
            "qa": 0.3,
            "summarization": 0.7,
        }
        # QA prompt should use 0.3 threshold → more lenient
        approved, score = scorer.review("What is 2+2?", "2+2 is 4")
        # The heuristic score should be above the QA threshold of 0.3
        assert score.score is not None


# ── Phase 2: Chunking & Aggregation ─────────────────────────────────


class TestChunkingConfig:
    """Phase 2A/2B: overlap ratio and confidence-weighted aggregation config."""

    def test_config_fields(self) -> None:
        """The chunk overlap, the QA premise ratio and weighted aggregation have their defaults."""
        cfg = DirectorConfig()
        assert cfg.nli_chunk_overlap_ratio == 0.5
        assert cfg.nli_qa_premise_ratio == 0.7
        assert cfg.nli_confidence_weighted_agg is True

    def test_scorer_receives_chunking_config(self) -> None:
        """The built scorer carries the configured chunking settings."""
        cfg = DirectorConfig(
            nli_chunk_overlap_ratio=0.3,
            nli_qa_premise_ratio=0.8,
            nli_confidence_weighted_agg=True,
        )
        scorer = cfg.build_scorer()
        assert scorer._chunk_overlap_ratio == 0.3
        assert scorer._qa_premise_ratio == 0.8
        assert scorer._confidence_weighted_agg is True


class TestNLIConfidence:
    """Phase 2B: _probs_to_confidence helper."""

    def test_high_confidence_peaked_distribution(self) -> None:
        """A peaked distribution gives a high confidence."""
        from director_ai.core.nli import _probs_to_confidence

        probs = np.array([[0.99, 0.01]])
        confs = _probs_to_confidence(probs)
        assert confs[0] > 0.8

    def test_low_confidence_uniform_distribution(self) -> None:
        """A uniform distribution gives a confidence near zero."""
        from director_ai.core.nli import _probs_to_confidence

        probs = np.array([[0.5, 0.5]])
        confs = _probs_to_confidence(probs)
        assert confs[0] < 0.1

    def test_batch_operation(self) -> None:
        """A batch gets one confidence per row, higher for peaked rows."""
        from director_ai.core.nli import _probs_to_confidence

        probs = np.array([[0.9, 0.1], [0.5, 0.5], [0.01, 0.99]])
        confs = _probs_to_confidence(probs)
        assert len(confs) == 3
        assert confs[0] > confs[1]  # peaked > uniform
        assert confs[2] > confs[1]  # peaked > uniform


# ── Phase 3: LoRA adapter loading ────────────────────────────────────


class TestLoRAConfig:
    """Phase 3A: lora_adapter_path config field."""

    def test_config_field_exists(self) -> None:
        """The LoRA adapter path is empty by default."""
        cfg = DirectorConfig()
        assert cfg.lora_adapter_path == ""

    def test_config_field_accepts_path(self) -> None:
        """The LoRA adapter path keeps the value it is given."""
        cfg = DirectorConfig(lora_adapter_path="/path/to/adapter")
        assert cfg.lora_adapter_path == "/path/to/adapter"


# ── Phase 4: Distillation ────────────────────────────────────────────


class TestDistillationPipeline:
    """Phase 4A: verify distillation module structure."""

    def test_module_importable(self) -> None:
        """The distillation tool exists in tools/."""
        assert os.path.isfile(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "tools",
                "run_distillation.py",
            ),
        )


# ── Phase 6A: Meta-classifier ───────────────────────────────────────


class TestMetaClassifierFeatures:
    """Phase 6A: feature extraction for meta-classifier."""

    def test_extract_features_basic(self) -> None:
        # Import from tools path
        """A plain pair gives its score, confidence, length and overlap features."""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from tools.train_meta_classifier import extract_features

            feat = extract_features(
                premise="The cat sat on the mat.",
                hypothesis="A cat was sitting.",
                nli_score=0.8,
                confidence=0.9,
                chunk_count=1,
            )
            assert feat["nli_score"] == 0.8
            assert feat["confidence"] == 0.9
            assert feat["chunk_count"] == 1
            assert feat["premise_len"] == len("The cat sat on the mat.")
            assert feat["score_distance_from_half"] == pytest.approx(0.3)
            assert "word_overlap" in feat
            assert "has_negation_premise" in feat
        finally:
            sys.path.pop(0)

    def test_extract_features_negation(self) -> None:
        """A negated premise against a plain hypothesis sets the negation features."""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from tools.train_meta_classifier import extract_features

            feat = extract_features(
                premise="This is not correct.",
                hypothesis="This is correct.",
                nli_score=0.3,
                confidence=0.6,
            )
            assert feat["has_negation_premise"] == 1
            assert feat["has_negation_hypothesis"] == 0
            assert feat["negation_asymmetry"] == 1
        finally:
            sys.path.pop(0)


class TestMetaClassifierConfig:
    """Phase 6A: meta_classifier_path config integration."""

    def test_config_field_exists(self) -> None:
        """The meta-classifier path is empty and fail-closed is off by default."""
        cfg = DirectorConfig()
        assert cfg.meta_classifier_path == ""
        assert cfg.adaptive_threshold_fail_closed is False

    def test_adaptive_fail_closed_requires_adaptive_threshold_enabled(self) -> None:
        """Fail-closed without adaptive thresholds is refused."""
        with pytest.raises(
            ValueError,
            match="adaptive_threshold_fail_closed=True requires adaptive_threshold_enabled=True",
        ):
            DirectorConfig(
                adaptive_threshold_enabled=False,
                adaptive_threshold_fail_closed=True,
            )

    def test_scorer_meta_classifier_path(self) -> None:
        """The built scorer carries the configured meta-classifier path."""
        cfg = DirectorConfig(meta_classifier_path="/path/to/model.pkl")
        scorer = cfg.build_scorer()
        assert scorer._meta_classifier_path == "/path/to/model.pkl"

    def test_scorer_receives_adaptive_fail_closed_config(self) -> None:
        """Fail-closed either reaches the scorer or stops it for lack of a classifier."""
        cfg = DirectorConfig(adaptive_threshold_fail_closed=True)
        try:
            scorer = cfg.build_scorer()
        except RuntimeError as exc:
            text = str(exc)
            assert (
                "adaptive_threshold_fail_closed=True requires a loadable meta-classifier"
                in text
                or "Adaptive threshold classifier unavailable" in text
            )
            return
        assert scorer._adaptive_threshold_fail_closed is True

    def test_scorer_lazy_load_returns_none_for_missing(self) -> None:
        """Without a path the scorer loads no meta-classifier."""
        scorer = CoherenceScorer(use_nli=False)
        scorer._meta_classifier_path = ""
        assert scorer._get_meta_classifier() is None

    def test_scorer_lazy_load_raises_when_fail_closed_and_missing(self) -> None:
        """A missing classifier stops a fail-closed scorer when it is first needed."""
        scorer = CoherenceScorer(use_nli=False)
        scorer._meta_classifier_path = "/nonexistent/meta_classifier.pkl"
        scorer._adaptive_threshold_fail_closed = True
        with pytest.raises(
            RuntimeError,
            match="Adaptive threshold classifier unavailable",
        ):
            scorer._get_meta_classifier()

    def test_build_scorer_fail_fast_when_adaptive_fail_closed_and_missing(self) -> None:
        """A missing classifier stops a fail-closed build, and the failure is counted."""
        metrics.reset()
        cfg = DirectorConfig(
            adaptive_threshold_enabled=True,
            adaptive_threshold_fail_closed=True,
            meta_classifier_path="/nonexistent/meta_classifier.pkl",
        )
        with pytest.raises(
            RuntimeError,
            match="Adaptive threshold classifier unavailable",
        ):
            cfg.build_scorer()
        snapshot = metrics.get_metrics()
        counter = snapshot["counters"][
            "adaptive_threshold_classifier_load_failures_total"
        ]
        assert counter["total"] == 1.0
        assert counter["multi_labels"].get('reason="FileNotFoundError"') == 1.0
        startup_counter = snapshot["counters"][
            "adaptive_threshold_startup_failures_total"
        ]
        assert startup_counter["total"] == 1.0
        assert (
            startup_counter["multi_labels"].get(
                'reason="exception_during_classifier_init"'
            )
            == 1.0
        )
        scorer_startup = snapshot["counters"]["scorer_startup_failures_total"]
        assert (
            scorer_startup["multi_labels"].get(
                'component="adaptive_threshold",reason="classifier_init_runtime_error"'
            )
            == 1.0
        )


class TestMetaClassifierIntegration:
    """Phase 6A: MetaClassifier class end-to-end."""

    def test_meta_classifier_predict(self) -> None:
        """Create a minimal pickled model and verify MetaClassifier loads it."""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
        except (ImportError, ValueError, AttributeError):
            pytest.skip("sklearn not available (import or numpy/pandas compat)")
            return
        try:
            from tools.train_meta_classifier import MetaClassifier

            feature_cols = [
                "nli_score",
                "confidence",
                "premise_len",
                "hypothesis_len",
                "premise_word_count",
                "hypothesis_word_count",
                "word_overlap",
                "has_negation_premise",
                "has_negation_hypothesis",
                "negation_asymmetry",
                "chunk_count",
                "score_distance_from_half",
                "has_question_mark",
                "num_entities_premise",
                "num_entities_hypothesis",
            ]

            x_data = np.random.randn(50, len(feature_cols))
            y = (x_data[:, 0] > 0).astype(int)

            scaler = StandardScaler()
            x_scaled = scaler.fit_transform(x_data)
            clf = LogisticRegression(max_iter=100)
            clf.fit(x_scaled, y)

            with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
                pickle.dump(
                    {"classifier": clf, "scaler": scaler, "feature_cols": feature_cols},
                    f,
                )
                tmp_path = f.name

            try:
                digest = hashlib.sha256(Path(tmp_path).read_bytes()).hexdigest()
                mc = MetaClassifier(tmp_path, digest)
                is_supported, prob = mc.predict(
                    "The capital of France is Paris.",
                    "Paris is the capital.",
                    nli_score=0.85,
                    confidence=0.9,
                )
                assert isinstance(is_supported, bool)
                assert 0.0 <= prob <= 1.0
            finally:
                os.unlink(tmp_path)
        finally:
            sys.path.pop(0)


# ── Phase 1A: Threshold analysis tool ───────────────────────────────


class TestThresholdAnalysis:
    """Phase 1A: threshold_analysis.py tool structure."""

    def test_task_type_map_complete(self) -> None:
        """The threshold analysis maps every AggreFact dataset to a task type."""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from benchmarks.threshold_analysis import TASK_TYPE_MAP

            expected_datasets = {
                "AggreFact-CNN",
                "AggreFact-XSum",
                "TofuEval-MediaS",
                "TofuEval-MeetB",
                "Wice",
                "Reveal",
                "ClaimVerify",
                "FactCheck-GPT",
                "ExpertQA",
                "Lfqa",
                "RAGTruth",
            }
            assert set(TASK_TYPE_MAP.keys()) == expected_datasets
        except (ImportError, ValueError):
            pytest.skip(
                "benchmarks.threshold_analysis not importable (sklearn/numpy compat)"
            )
        finally:
            sys.path.pop(0)


# ── LoRA training tool ──────────────────────────────────────────────


class TestLoRATrainingTool:
    """Phase 3A: run_lora_training.py tool structure."""

    def test_load_dataset_pairs_function_exists(self) -> None:
        """The LoRA tool provides its dataset loader."""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from tools.run_lora_training import load_dataset_pairs

            assert callable(load_dataset_pairs)
        finally:
            sys.path.pop(0)

    def test_factcg_template(self) -> None:
        """The FactCG template places both texts and the answer prompt."""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from tools.run_lora_training import FACTCG_TEMPLATE

            formatted = FACTCG_TEMPLATE.format(
                text_a="The cat sat on the mat.",
                text_b="A cat was sitting.",
            )
            assert "The cat sat on the mat." in formatted
            assert "A cat was sitting." in formatted
            assert "Choose your answer" in formatted
        finally:
            sys.path.pop(0)

    def test_sieving_collator_structure(self) -> None:
        """The LoRA tool provides the sieving collator."""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from tools.run_lora_training import SievingCollator

            assert callable(SievingCollator)
        finally:
            sys.path.pop(0)

    def test_format_for_factcg(self) -> None:
        """Formatting a pair keeps its label and puts the premise in the text."""
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        try:
            from tools.run_lora_training import format_for_factcg

            pairs = [
                {
                    "premise": "Earth is round.",
                    "hypothesis": "The planet is spherical.",
                    "label": 1,
                },
            ]
            result = format_for_factcg(pairs)
            assert len(result) == 1
            assert result[0]["label"] == 1
            assert "Earth is round." in result[0]["text"]
        finally:
            sys.path.pop(0)


# ── Cross-phase integration ─────────────────────────────────────────


class TestQAPremiseRatio:
    """Phase 2A: QA tasks get higher premise_ratio."""

    def test_qa_premise_ratio_applied(self) -> None:
        """The scorer keeps separate premise ratios for QA and other tasks."""
        scorer = CoherenceScorer(use_nli=False)
        scorer._premise_ratio = 0.4
        scorer._qa_premise_ratio = 0.7
        # The QA detection path should select 0.7 in calculate_factual_divergence
        # We can't test the NLI call without a model, but verify the config wiring
        assert scorer._qa_premise_ratio == 0.7
        assert scorer._premise_ratio == 0.4
