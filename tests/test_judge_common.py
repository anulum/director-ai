# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Tests for benchmarks/_judge_common.py
"""Multi-angle tests for the shared AggreFact judge utilities.

Covers:

* ``parse_response`` — every documented input class (SUPPORTED,
  NOT_SUPPORTED, NOT SUPPORTED, NOT-SUPPORTED, Yes/No, True/False,
  mixed case, prefix match, gibberish, empty, whitespace, embedded
  substring edge cases)
* ``compute_balanced_accuracy`` — all-correct, all-wrong, half-right,
  empty, single-class (positive-only, negative-only), unknown
  filtering (-1), all-unknown, mismatched lengths
* ``DATASET_TO_FAMILY`` — all 11 AggreFact datasets mapped, no
  unmapped datasets, exactly 3 families
* ``PROMPTS`` — every family has a non-empty prompt, prompts contain
  ``{premise}`` and ``{hypothesis}`` placeholders
* ``AGGREFACT_DATASETS`` — length 11, sorted, matches
  DATASET_TO_FAMILY keys
"""

from __future__ import annotations

import pytest

from benchmarks._judge_common import (
    AGGREFACT_DATASETS,
    DATASET_TO_FAMILY,
    PROMPTS,
    compute_balanced_accuracy,
    parse_response,
)

# ── parse_response ───────────────────────────────────────────────────────


class TestParseResponse:
    """Multi-angle tests for LLM verdict parsing."""

    # ── Positive verdicts → 1 ────────────────────────────────────────

    def test_supported_uppercase(self) -> None:
        """``"SUPPORTED"`` parses as supported (1)."""
        assert parse_response("SUPPORTED") == 1

    def test_supported_lowercase(self) -> None:
        """``"supported"`` parses as supported (1)."""
        assert parse_response("supported") == 1

    def test_supported_mixed_case(self) -> None:
        """``"Supported"`` parses as supported (1)."""
        assert parse_response("Supported") == 1

    def test_supported_with_whitespace(self) -> None:
        """SUPPORTED padded with spaces and a newline parses as supported (1)."""
        assert parse_response("  SUPPORTED  \n") == 1

    def test_supported_embedded_in_sentence(self) -> None:
        """``"The claim is SUPPORTED by the context."`` parses as supported (1)."""
        assert parse_response("The claim is SUPPORTED by the context.") == 1

    def test_yes_prefix(self) -> None:
        """``"Yes"`` parses as supported (1)."""
        assert parse_response("Yes") == 1

    def test_yes_with_explanation(self) -> None:
        """``"Yes, the claim is fully grounded."`` parses as supported (1)."""
        assert parse_response("Yes, the claim is fully grounded.") == 1

    def test_true_prefix(self) -> None:
        """``"True"`` parses as supported (1)."""
        assert parse_response("True") == 1

    def test_true_uppercase(self) -> None:
        """``"TRUE"`` parses as supported (1)."""
        assert parse_response("TRUE") == 1

    # ── Negative verdicts → 0 ────────────────────────────────────────

    def test_not_supported_underscore(self) -> None:
        """``"NOT_SUPPORTED"`` parses as not supported (0)."""
        assert parse_response("NOT_SUPPORTED") == 0

    def test_not_supported_space(self) -> None:
        """``"NOT SUPPORTED"`` parses as not supported (0)."""
        assert parse_response("NOT SUPPORTED") == 0

    def test_not_supported_hyphen(self) -> None:
        """``"NOT-SUPPORTED"`` parses as not supported (0)."""
        assert parse_response("NOT-SUPPORTED") == 0

    def test_not_supported_lowercase(self) -> None:
        """``"not_supported"`` parses as not supported (0)."""
        assert parse_response("not_supported") == 0

    def test_not_supported_mixed_case(self) -> None:
        """``"Not Supported"`` parses as not supported (0)."""
        assert parse_response("Not Supported") == 0

    def test_not_supported_in_sentence(self) -> None:
        """``"The claim is NOT_SUPPORTED."`` parses as not supported (0)."""
        assert parse_response("The claim is NOT_SUPPORTED.") == 0

    def test_no_prefix(self) -> None:
        """``"No"`` parses as not supported (0)."""
        assert parse_response("No") == 0

    def test_no_with_explanation(self) -> None:
        """``"No, the claim contradicts the source."`` parses as not supported (0)."""
        assert parse_response("No, the claim contradicts the source.") == 0

    def test_false_prefix(self) -> None:
        """``"False"`` parses as not supported (0)."""
        assert parse_response("False") == 0

    def test_false_uppercase(self) -> None:
        """``"FALSE"`` parses as not supported (0)."""
        assert parse_response("FALSE") == 0

    # ── NOT_SUPPORTED takes priority over SUPPORTED ──────────────────

    def test_not_supported_contains_supported_substring(self) -> None:
        """NOT_SUPPORTED parses as not supported, although it contains SUPPORTED.

        The NOT variant must match first.
        """
        assert parse_response("NOT_SUPPORTED") == 0

    def test_not_supported_space_contains_supported(self) -> None:
        """``"NOT SUPPORTED by the evidence"`` parses as not supported (0)."""
        assert parse_response("NOT SUPPORTED by the evidence") == 0

    # ── Unknown → -1 ─────────────────────────────────────────────────

    def test_empty_string(self) -> None:
        """``""`` parses as unknown (-1)."""
        assert parse_response("") == -1

    def test_whitespace_only(self) -> None:
        """Whitespace alone parses as unknown (-1)."""
        assert parse_response("   \n\t  ") == -1

    def test_gibberish(self) -> None:
        """``"Lorem ipsum dolor sit amet"`` parses as unknown (-1)."""
        assert parse_response("Lorem ipsum dolor sit amet") == -1

    def test_error_string(self) -> None:
        """``"ERROR"`` parses as unknown (-1)."""
        assert parse_response("ERROR") == -1

    def test_maybe(self) -> None:
        """``"Maybe"`` parses as unknown (-1)."""
        assert parse_response("Maybe") == -1

    def test_partially(self) -> None:
        """``"Partially supported"`` parses as supported (1)."""
        assert parse_response("Partially supported") == 1  # contains "SUPPORTED"

    def test_number(self) -> None:
        """``"42"`` parses as unknown (-1)."""
        assert parse_response("42") == -1


# ── compute_balanced_accuracy ────────────────────────────────────────────


class TestComputeBalancedAccuracy:
    """Multi-angle tests for two-class balanced accuracy."""

    def test_all_correct(self) -> None:
        """Every prediction right is 1.0."""
        assert compute_balanced_accuracy([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0

    def test_all_wrong(self) -> None:
        """Every prediction wrong is 0.0."""
        assert compute_balanced_accuracy([0, 1, 0, 1], [1, 0, 1, 0]) == 0.0

    def test_half_right(self) -> None:
        """One right per class is 0.5."""
        # tp=1, fn=1, tn=1, fp=1 → recalls 0.5 / 0.5 → BA 0.5
        assert compute_balanced_accuracy([1, 0, 0, 1], [1, 0, 1, 0]) == 0.5

    def test_empty_returns_zero(self) -> None:
        """No samples is 0.0."""
        assert compute_balanced_accuracy([], []) == 0.0

    def test_unknowns_filtered(self) -> None:
        """Unknown (-1) predictions are dropped before scoring."""
        # -1 predictions dropped; remaining two are perfect.
        assert compute_balanced_accuracy([1, -1, -1, 0], [1, 0, 1, 0]) == 1.0

    def test_all_unknown_returns_zero(self) -> None:
        """Only unknown predictions is 0.0."""
        assert compute_balanced_accuracy([-1, -1], [1, 0]) == 0.0

    def test_only_positive_class(self) -> None:
        """With no negative label, the result is 0.0."""
        # No negatives → pos==0 check returns 0.0
        assert compute_balanced_accuracy([1, 1], [1, 1]) == 0.0

    def test_only_negative_class(self) -> None:
        """With no positive label, the result is 0.0."""
        assert compute_balanced_accuracy([0, 0], [0, 0]) == 0.0

    def test_unbalanced_dataset(self) -> None:
        """Each class's recall weighs the same."""
        # 3 positives (2 correct), 1 negative (1 correct)
        # recall_pos = 2/3, recall_neg = 1/1 → BA = (2/3 + 1)/2 ≈ 0.8333
        ba = compute_balanced_accuracy([1, 1, 0, 0], [1, 1, 1, 0])
        assert abs(ba - 5 / 6) < 1e-9

    def test_mismatched_lengths_raises(self) -> None:
        """Predictions and labels of different lengths are refused."""
        with pytest.raises(ValueError):
            compute_balanced_accuracy([1, 0], [1])

    def test_large_realistic(self) -> None:
        """A predictor right 80% of the time scores about 0.80.

        The 1000-sample synthetic set is 60% positive, and the predictor flips
        20% of the labels.
        """
        import random

        rng = random.Random(42)
        labels = [1] * 600 + [0] * 400
        # Correlated predictor: correct 80% of the time, flip 20%
        preds = [lab if rng.random() > 0.2 else (1 - lab) for lab in labels]
        ba = compute_balanced_accuracy(preds, labels)
        # 80% recall on both classes → BA ≈ 0.80 ± sampling noise
        assert 0.75 < ba < 0.85

    def test_symmetry(self) -> None:
        """Both classes weigh the same, whatever the imbalance."""
        # 1 positive (correct), 99 negatives (all correct)
        # recall_pos = 1/1 = 1.0, recall_neg = 99/99 = 1.0 → BA = 1.0
        preds = [1] + [0] * 99
        labels = [1] + [0] * 99
        assert compute_balanced_accuracy(preds, labels) == 1.0

    def test_single_sample_per_class(self) -> None:
        """One sample per class: all right is 1.0, all wrong 0.0."""
        assert compute_balanced_accuracy([1, 0], [1, 0]) == 1.0
        assert compute_balanced_accuracy([0, 1], [1, 0]) == 0.0


# ── DATASET_TO_FAMILY ────────────────────────────────────────────────────


class TestDatasetToFamily:
    """Completeness and consistency checks on the dataset mapping."""

    def test_exactly_11_datasets(self) -> None:
        """All 11 AggreFact datasets are mapped."""
        assert len(DATASET_TO_FAMILY) == 11

    def test_exactly_3_families(self) -> None:
        """There are exactly the three families."""
        families = set(DATASET_TO_FAMILY.values())
        assert families == {"summ", "rag", "claim"}

    def test_summ_family_datasets(self) -> None:
        """The summarisation family has its four datasets."""
        summ = {k for k, v in DATASET_TO_FAMILY.items() if v == "summ"}
        assert summ == {
            "AggreFact-CNN",
            "AggreFact-XSum",
            "TofuEval-MediaS",
            "TofuEval-MeetB",
        }

    def test_rag_family_datasets(self) -> None:
        """The RAG family has its four datasets."""
        rag = {k for k, v in DATASET_TO_FAMILY.items() if v == "rag"}
        assert rag == {"RAGTruth", "ClaimVerify", "FactCheck-GPT", "ExpertQA"}

    def test_claim_family_datasets(self) -> None:
        """The claim family has its three datasets."""
        claim = {k for k, v in DATASET_TO_FAMILY.items() if v == "claim"}
        assert claim == {"Reveal", "Lfqa", "Wice"}

    def test_all_values_are_strings(self) -> None:
        """Every key and family is a string."""
        for k, v in DATASET_TO_FAMILY.items():
            assert isinstance(k, str), f"key {k!r} is not str"
            assert isinstance(v, str), f"value {v!r} for {k!r} is not str"


# ── PROMPTS ──────────────────────────────────────────────────────────────


class TestPrompts:
    """Sanity checks on the three routed prompt templates."""

    def test_exactly_3_prompts(self) -> None:
        """There is one prompt per family."""
        assert set(PROMPTS) == {"summ", "rag", "claim"}

    @pytest.mark.parametrize("family", ["summ", "rag", "claim"])
    def test_prompt_has_premise_placeholder(self, family: str) -> None:
        """Each prompt has a premise placeholder."""
        assert "{premise}" in PROMPTS[family]

    @pytest.mark.parametrize("family", ["summ", "rag", "claim"])
    def test_prompt_has_hypothesis_placeholder(self, family: str) -> None:
        """Each prompt has a hypothesis placeholder."""
        assert "{hypothesis}" in PROMPTS[family]

    @pytest.mark.parametrize("family", ["summ", "rag", "claim"])
    def test_prompt_non_empty(self, family: str) -> None:
        """Each prompt is more than a stub."""
        assert len(PROMPTS[family]) > 50

    @pytest.mark.parametrize("family", ["summ", "rag", "claim"])
    def test_prompt_ends_with_instruction(self, family: str) -> None:
        """Each prompt ends with the verdict instruction."""
        assert PROMPTS[family].rstrip().endswith("NOT_SUPPORTED.")

    @pytest.mark.parametrize("family", ["summ", "rag", "claim"])
    def test_prompt_formats_without_error(self, family: str) -> None:
        """Formatting with real-ish values should not raise."""
        result = PROMPTS[family].format(
            premise="The sky is blue.", hypothesis="The sky is blue."
        )
        assert "The sky is blue." in result


# ── AGGREFACT_DATASETS ───────────────────────────────────────────────────


class TestAggrefactDatasets:
    """The ordered list of AggreFact datasets."""

    def test_length_11(self) -> None:
        """The dataset list has 11 entries."""
        assert len(AGGREFACT_DATASETS) == 11

    def test_sorted(self) -> None:
        """The dataset list is sorted."""
        assert tuple(sorted(AGGREFACT_DATASETS)) == AGGREFACT_DATASETS

    def test_matches_dataset_to_family_keys(self) -> None:
        """The dataset list equals the family map's keys."""
        assert set(AGGREFACT_DATASETS) == set(DATASET_TO_FAMILY)
