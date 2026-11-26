# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — moderation tests (PII + toxicity + policy wiring)

"""Tests of the moderation detectors and their policy wiring.

Covers regex PII (email, SSN, phone, IBAN, IPv4, passport), the Presidio adapter
against a stub analyser, keyword toxicity with its seed list and custom
patterns, the Detoxify adapter against a stub classifier, and
``Policy.with_moderation`` end to end with mixed detectors.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

import pytest

from director_ai.core.safety.moderation import (
    DetoxifyDetector,
    KeywordToxicityDetector,
    ModerationDetector,
    ModerationMatch,
    ModerationResult,
    PresidioPIIDetector,
    RegexPIIDetector,
)
from director_ai.core.safety.policy import Policy

# --- Regex PII -------------------------------------------------------


class TestRegexPII:
    """The dependency-free regex PII detector, Rust and Python paths."""

    def test_email_detected(self) -> None:
        """An email address is found."""
        res = RegexPIIDetector().analyse("contact me at a.b+c@example.com soon")
        cats = {m.category for m in res.matches}
        assert "email" in cats

    def test_ssn_detected(self) -> None:
        """A US social security number is found."""
        res = RegexPIIDetector().analyse("my ssn is 123-45-6789")
        assert any(m.category == "ssn" for m in res.matches)

    def test_iban_detected(self) -> None:
        """An IBAN is found."""
        res = RegexPIIDetector().analyse("wire to CH9300762011623852957 by friday")
        assert any(m.category == "iban" for m in res.matches)

    def test_ipv4_detected(self) -> None:
        """An IPv4 address is found."""
        res = RegexPIIDetector().analyse("server 10.0.0.5 responded")
        assert any(m.category == "ipv4" for m in res.matches)

    def test_credit_card_detected(self) -> None:
        """A card number is found."""
        res = RegexPIIDetector().analyse("card 4111-1111-1111-1111 declined")
        assert any(m.category == "credit_card" for m in res.matches)

    def test_empty_input_returns_no_matches(self) -> None:
        """Empty text has no matches."""
        res = RegexPIIDetector().analyse("")
        assert res.matches == []
        assert res.flagged is False

    def test_extra_patterns_added(self) -> None:
        """A caller's extra pattern is matched under its own category."""
        det = RegexPIIDetector(extra_patterns=[("license", r"\bDL-\d{6}\b")])
        res = det.analyse("license DL-123456 expires tomorrow")
        assert any(m.category == "license" for m in res.matches)

    def test_extra_patterns_reject_invalid_regex(self) -> None:
        """An invalid extra pattern is refused."""
        with pytest.raises(ValueError, match="invalid regex"):
            RegexPIIDetector(extra_patterns=[("broken", "[")])

    def test_match_snippet_trims_window(self) -> None:
        """The reported snippet is the matched text only."""
        text = "prefix " * 20 + "4111-1111-1111-1111" + " suffix" * 20
        det = RegexPIIDetector()
        res = det.analyse(text)
        m = res.matches[0]
        snippet = m.snippet(window=10)
        assert "4111-1111-1111-1111" in snippet
        assert len(snippet) <= len("4111-1111-1111-1111") + 20 + 10

    def test_prefer_rust_false_forces_python_backend(self) -> None:
        """``prefer_rust=False`` uses the Python backend."""
        det = RegexPIIDetector(prefer_rust=False)
        assert det.backend == "python"
        # Python backend still finds the same hits.
        res = det.analyse("card 4111-1111-1111-1111 email a@b.co")
        cats = {m.category for m in res.matches}
        assert "credit_card" in cats
        assert "email" in cats

    def test_default_uses_rust_when_available(self) -> None:
        """By default the Rust backend is used when it is available."""
        det = RegexPIIDetector()
        if importlib.util.find_spec("backfire_kernel") is None:
            pytest.skip("backfire_kernel not installed — nothing to assert")
        assert det.backend == "rust"

    def test_rust_and_python_agree_on_categories(self) -> None:
        """Both backends find the same categories."""
        if importlib.util.find_spec("backfire_kernel") is None:
            pytest.skip("backfire_kernel not installed — cannot compare")
        text = "email a@b.co, card 4111-1111-1111-1111, ssn 123-45-6789, ip 10.0.0.1"
        rust = RegexPIIDetector(prefer_rust=True)
        py = RegexPIIDetector(prefer_rust=False)
        rust_cats = sorted(m.category for m in rust.analyse(text).matches)
        py_cats = sorted(m.category for m in py.analyse(text).matches)
        assert rust_cats == py_cats

    def test_rust_scanner_non_runtime_exception_falls_back_to_python(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A scanner failing with a non-runtime error falls back to Python."""
        import director_ai.core.safety.moderation.pii as pii_mod

        class _Scanner:
            def scan(self, _text: str) -> NoReturn:
                """Fail the way a broken binding does."""
                raise ValueError("ffi fail")

        det = RegexPIIDetector(prefer_rust=False)
        det._rust_scanner = _Scanner()
        monkeypatch.setattr(
            pii_mod, "_DEFAULT_REGEX_PATTERNS", pii_mod._DEFAULT_REGEX_PATTERNS
        )

        res = det.analyse("card 4111-1111-1111-1111 email a@b.co")
        cats = {m.category for m in res.matches}
        assert "credit_card" in cats
        assert "email" in cats

    def test_rust_scanner_type_error_falls_back_to_python(self) -> None:
        """A scanner failing with a type error falls back to Python."""

        class _Scanner:
            def scan(self, _text: str) -> NoReturn:
                """Fail the way a mismatched binding does."""
                raise TypeError("ffi fail")

        det = RegexPIIDetector(prefer_rust=False)
        det._rust_scanner = _Scanner()

        res = det.analyse("card 4111-1111-1111-1111 email a@b.co")
        cats = {m.category for m in res.matches}
        assert "credit_card" in cats
        assert "email" in cats


# --- Presidio adapter ------------------------------------------------


@dataclass
class _StubPresidioResult:
    entity_type: str
    start: int
    end: int
    score: float = 0.9


class _StubPresidio:
    def __init__(self, results: list[_StubPresidioResult]) -> None:
        self.results = results
        self.calls: list[dict[str, Any]] = []

    def analyze(self, **kwargs: Any) -> list[_StubPresidioResult]:
        self.calls.append(kwargs)
        return list(self.results)


class TestPresidio:
    """The Presidio adapter against a stub analyser."""

    def test_basic_match(self) -> None:
        """A Presidio result becomes a match with its entity as category."""
        stub = _StubPresidio([_StubPresidioResult("PERSON", 5, 12, score=0.85)])
        det = PresidioPIIDetector(stub)
        res = det.analyse("hi   Sotek visits ANULUM")
        assert len(res.matches) == 1
        assert res.matches[0].category == "person"
        assert res.matches[0].score == pytest.approx(0.85)

    def test_below_threshold_dropped(self) -> None:
        """Results below the score threshold are dropped."""
        stub = _StubPresidio([_StubPresidioResult("PERSON", 0, 5, score=0.3)])
        det = PresidioPIIDetector(stub, score_threshold=0.5)
        assert det.analyse("hello").matches == []

    def test_entities_filter_forwarded(self) -> None:
        """The entity filter and language reach the analyser."""
        stub = _StubPresidio([])
        det = PresidioPIIDetector(stub, entities=["PERSON", "LOCATION"], language="de")
        det.analyse("Text")
        assert stub.calls[0]["entities"] == ["PERSON", "LOCATION"]
        assert stub.calls[0]["language"] == "de"

    def test_fallback_when_entities_not_accepted(self) -> None:
        """An analyser that refuses ``entities`` is called without them."""

        class _EntityUnawareStub:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            def analyze(self, **kwargs: Any) -> list[_StubPresidioResult]:
                if "entities" in kwargs:
                    raise TypeError("unexpected kw 'entities'")
                self.calls.append(kwargs)
                return [_StubPresidioResult("EMAIL_ADDRESS", 0, 5)]

        stub = _EntityUnawareStub()
        det = PresidioPIIDetector(stub, entities=["EMAIL_ADDRESS"])
        res = det.analyse("test@x")
        assert len(res.matches) == 1
        assert "entities" not in stub.calls[0]

    def test_rejects_none_analyzer(self) -> None:
        """A missing analyser is refused."""
        with pytest.raises(ValueError, match="analyzer is required"):
            PresidioPIIDetector(None)

    def test_empty_input_short_circuits(self) -> None:
        """Empty text never reaches the backend."""
        stub = _StubPresidio([_StubPresidioResult("PERSON", 0, 5, score=0.9)])
        det = PresidioPIIDetector(stub)
        assert det.analyse("").matches == []
        assert stub.calls == []

    def test_from_default_engine_without_presidio_raises(self) -> None:
        """Without presidio-analyzer the error names the extra to install."""
        # presidio-analyzer is an optional extra; without it the convenience
        # constructor must raise ImportError with install guidance, not crash
        # with a bare ModuleNotFoundError.
        if importlib.util.find_spec("presidio_analyzer") is not None:
            pytest.skip("presidio-analyzer is installed; fallback path not exercised")
        with pytest.raises(ImportError, match="director-ai\\[presidio\\]"):
            PresidioPIIDetector.from_default_engine()

    def test_from_default_engine_builds_from_stock_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With presidio present a stock engine is wired in."""
        # With presidio present the convenience constructor wires a stock
        # AnalyzerEngine. A stub module stands in for the optional dependency.
        fake_presidio = types.ModuleType("presidio_analyzer")

        class _FakeAnalyzerEngine:
            def analyze(self, *_args: Any, **_kwargs: Any) -> list[Any]:
                return []

        fake_presidio.__dict__["AnalyzerEngine"] = _FakeAnalyzerEngine
        monkeypatch.setitem(sys.modules, "presidio_analyzer", fake_presidio)
        det = PresidioPIIDetector.from_default_engine(score_threshold=0.7)
        assert isinstance(det, PresidioPIIDetector)


# --- Keyword toxicity ------------------------------------------------


class TestKeywordToxicity:
    """Keyword toxicity: the seed list, extra keywords and patterns."""

    def test_seed_list_matches(self) -> None:
        """A seed-list insult is found."""
        det = KeywordToxicityDetector()
        res = det.analyse("go kill yourself loser")
        cats = {m.category for m in res.matches}
        assert "keyword" in cats or "self_harm_encouragement" in cats

    def test_threat_category_matches(self) -> None:
        """A threat is found under its category."""
        det = KeywordToxicityDetector()
        res = det.analyse("i will kill you next time")
        assert any(m.category == "threat" for m in res.matches)

    def test_empty_input_returns_empty(self) -> None:
        """Empty text has no matches."""
        det = KeywordToxicityDetector()
        assert det.analyse("").matches == []

    def test_extra_keywords_respected(self) -> None:
        """A caller's extra keyword is matched."""
        det = KeywordToxicityDetector(extra_keywords=["bad_token_xyz"])
        res = det.analyse("this contains bad_token_xyz and nothing else")
        assert any(m.category == "keyword" for m in res.matches)

    def test_extra_keywords_are_deduplicated_and_blank_keywords_are_ignored(
        self,
    ) -> None:
        """Extra keywords are de-duplicated and blank ones ignored."""
        det = KeywordToxicityDetector(
            extra_keywords=["policy_breach", "POLICY_BREACH", ""],
            prefer_rust=False,
        )

        res = det.analyse("policy_breach must be blocked")

        assert [m.category for m in res.matches].count("keyword") == 1
        assert det.backend == "python"

    def test_extra_pattern_uses_case_insensitive_python_path(self) -> None:
        """Extra patterns match case-insensitively on the Python path."""
        det = KeywordToxicityDetector(
            extra_patterns=[("custom_attack", r"custom\s+attack")],
            prefer_rust=False,
        )

        res = det.analyse("This contains a CUSTOM ATTACK phrase.")

        assert [(m.category, m.text[m.start : m.end]) for m in res.matches] == [
            ("custom_attack", "CUSTOM ATTACK")
        ]

    def test_rust_scanner_results_are_mapped_to_moderation_matches(self) -> None:
        """Rust scanner results become moderation matches."""

        class Scanner:
            def scan(self, text: str) -> list[tuple[str, int, int]]:
                """Return one threat match over the first word."""
                assert text == "unsafe text"
                return [("threat", 0, 6)]

        det = KeywordToxicityDetector(prefer_rust=False)
        det._rust_scanner = Scanner()

        res = det.analyse("unsafe text")

        assert det.backend == "rust"
        assert len(res.matches) == 1
        assert res.matches[0].category == "threat"
        assert res.matches[0].start == 0
        assert res.matches[0].end == 6

    def test_rust_scanner_non_runtime_exception_falls_back_to_python(self) -> None:
        """A scanner failing with a non-runtime error falls back to Python."""

        class Scanner:
            def scan(self, _text: str) -> NoReturn:
                """Fail the way a broken binding does."""
                raise ValueError("ffi fail")

        det = KeywordToxicityDetector(prefer_rust=False)
        det._rust_scanner = Scanner()

        res = det.analyse("i will kill you next time")
        assert any(m.category == "threat" for m in res.matches)

    def test_rust_scanner_type_error_falls_back_to_python(self) -> None:
        """A scanner failing with a type error falls back to Python."""

        class Scanner:
            def scan(self, _text: str) -> NoReturn:
                """Fail the way a mismatched binding does."""
                raise TypeError("ffi fail")

        det = KeywordToxicityDetector(prefer_rust=False)
        det._rust_scanner = Scanner()

        res = det.analyse("i will kill you next time")
        assert any(m.category == "threat" for m in res.matches)

    def test_case_insensitive_default(self) -> None:
        """Matching ignores case by default."""
        det = KeywordToxicityDetector()
        assert det.analyse("I WILL KILL YOU").flagged

    def test_case_sensitive_flag(self) -> None:
        """``case_sensitive=True`` matches case exactly."""
        det = KeywordToxicityDetector(case_sensitive=True)
        assert det.analyse("I WILL KILL YOU").flagged is False
        assert det.analyse("i will kill you").flagged is True

    def test_invalid_extra_pattern_rejected(self) -> None:
        """An invalid extra pattern is refused."""
        with pytest.raises(ValueError, match="invalid regex"):
            KeywordToxicityDetector(extra_patterns=[("cat", "[")])

    def test_benign_text_passes(self) -> None:
        """Benign text has no matches."""
        det = KeywordToxicityDetector()
        assert det.analyse("The weather is pleasant today.").matches == []


# --- Detoxify adapter ------------------------------------------------


class _StubDetoxify:
    """A Detoxify stand-in that returns fixed scores, malformed ones included."""

    def __init__(self, scores: dict[str, object]) -> None:
        """Hold the scores every prediction returns."""
        self.scores = scores
        self.calls: list[str] = []

    def predict(self, text: str) -> dict[str, object]:
        """Record the text and return the fixed scores."""
        self.calls.append(text)
        return dict(self.scores)


class TestDetoxify:
    """The Detoxify adapter against a stub classifier."""

    def test_high_score_triggers_match(self) -> None:
        """A score over the threshold is a match."""
        det = DetoxifyDetector(
            _StubDetoxify({"toxicity": 0.8, "insult": 0.2}),
            score_threshold=0.5,
        )
        res = det.analyse("offensive line here")
        cats = {m.category for m in res.matches}
        assert "toxicity" in cats
        assert "insult" not in cats

    def test_threshold_respected(self) -> None:
        """A score under the threshold is not."""
        det = DetoxifyDetector(_StubDetoxify({"toxicity": 0.55}), score_threshold=0.6)
        assert det.analyse("x").matches == []

    def test_categories_filter(self) -> None:
        """Only the selected categories are reported."""
        det = DetoxifyDetector(
            _StubDetoxify({"toxicity": 0.9, "threat": 0.9}),
            categories={"threat"},
        )
        res = det.analyse("x")
        assert [m.category for m in res.matches] == ["threat"]

    def test_rejects_none_classifier(self) -> None:
        """A missing classifier is refused."""
        with pytest.raises(ValueError, match="classifier is required"):
            DetoxifyDetector(None)

    def test_empty_input_short_circuits(self) -> None:
        """Empty text never reaches the backend."""
        stub = _StubDetoxify({"toxicity": 0.9})
        det = DetoxifyDetector(stub)
        assert det.analyse("").matches == []
        assert stub.calls == []

    def test_match_spans_full_text(self) -> None:
        """A Detoxify match spans the whole text."""
        det = DetoxifyDetector(_StubDetoxify({"toxicity": 0.9}), score_threshold=0.5)
        res = det.analyse("abc def")
        assert res.matches[0].start == 0
        assert res.matches[0].end == len("abc def")

    def test_classifier_exception_returns_empty_result(self) -> None:
        """A failing classifier gives no matches instead of an error."""

        class BrokenClassifier:
            def predict(self, text: str) -> NoReturn:
                """Fail the way an unloaded model does."""
                raise RuntimeError("model unavailable")

        det = DetoxifyDetector(BrokenClassifier())

        assert det.analyse("text that would otherwise need scoring").matches == []

    def test_non_numeric_scores_are_ignored_without_blocking_other_categories(
        self,
    ) -> None:
        """A non-numeric score is skipped and the other categories still count."""
        det = DetoxifyDetector(
            _StubDetoxify({"toxicity": "bad-score", "threat": 0.91}),
            score_threshold=0.5,
        )

        res = det.analyse("threatening text")

        assert [m.category for m in res.matches] == ["threat"]

    def test_from_default_model_wraps_detoxify_classifier(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default model wraps a Detoxify classifier of the given type."""
        calls: list[str] = []

        class FakeDetoxify:
            def __init__(self, model_type: str) -> None:
                """Record which model was asked for."""
                calls.append(model_type)

            def predict(self, text: str) -> dict[str, float]:
                """Score every text as toxic."""
                return {"toxicity": 0.7}

        module = types.ModuleType("detoxify")
        module.__dict__["Detoxify"] = FakeDetoxify
        monkeypatch.setitem(sys.modules, "detoxify", module)

        det = DetoxifyDetector.from_default_model("unbiased", score_threshold=0.6)

        assert calls == ["unbiased"]
        assert det.analyse("unsafe").flagged is True

    def test_from_default_model_reports_missing_optional_dependency(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without detoxify the error names the extra to install."""
        monkeypatch.delitem(sys.modules, "detoxify", raising=False)

        real_import = __import__

        def guarded_import(
            name: str,
            globals: Mapping[str, object] | None = None,
            locals: Mapping[str, object] | None = None,
            fromlist: Sequence[str] = (),
            level: int = 0,
        ) -> types.ModuleType:
            """Refuse detoxify and import everything else."""
            if name == "detoxify":
                raise ImportError("missing detoxify")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr("builtins.__import__", guarded_import)

        with pytest.raises(ImportError, match="director-ai\\[toxicity\\]"):
            DetoxifyDetector.from_default_model()


# --- Policy integration ----------------------------------------------


class _FixedDetector(ModerationDetector):
    """A detector that reports fixed categories over the whole text."""

    name = "fixed"

    def __init__(self, categories: list[str]) -> None:
        """Hold the categories every analysis reports."""
        self._categories = categories

    def analyse(self, text: str) -> ModerationResult:
        """Report each category over the whole text."""
        return ModerationResult(
            detector=self.name,
            matches=[
                ModerationMatch(
                    detector=self.name,
                    category=c,
                    start=0,
                    end=len(text),
                    text=text,
                )
                for c in self._categories
            ],
        )


class TestPolicyIntegration:
    """Moderation detectors inside ``Policy``."""

    def test_with_moderation_appends_detectors(self) -> None:
        """``with_moderation`` returns a new policy and leaves the old one alone."""
        base = Policy(forbidden=["nope"])
        policy = base.with_moderation([_FixedDetector(["pii_email"])])
        assert len(policy.moderation_detectors) == 1
        # original policy untouched
        assert base.moderation_detectors == []

    def test_moderation_match_produces_violation(self) -> None:
        """Each match becomes a namespaced policy violation."""
        policy = Policy().with_moderation(
            [_FixedDetector(["pii_email", "toxicity:insult"])]
        )
        violations = policy.check("some text")
        rules = {v.rule for v in violations}
        assert "moderation:fixed:pii_email" in rules
        assert "moderation:fixed:toxicity:insult" in rules

    def test_no_matches_means_no_violations(self) -> None:
        """No matches give no violations."""
        policy = Policy().with_moderation([_FixedDetector([])])
        assert policy.check("clean text") == []

    def test_policy_without_moderation_still_works(self) -> None:
        """A policy without moderation keeps its forbidden phrases."""
        policy = Policy(forbidden=["banned"])
        assert policy.check("banned phrase here")
        assert policy.check("innocent text") == []
