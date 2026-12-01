# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — How the input sanitizer treats encoded and escaped text
"""Verify how the input sanitizer treats encoded and escaped text."""

from __future__ import annotations

from importlib import import_module

from director_ai.core.safety.sanitizer import InputSanitizer


class TestEncodedInputHandling:
    """Exercise decoding and character filtering in the input sanitizer."""

    def setup_method(self) -> None:
        """Create a fresh sanitizer for each input."""
        self.san = InputSanitizer()

    def test_base64_payload_with_padding(self) -> None:
        """Handle padded Base64 input through the configured detector."""
        payload = "A" * 80 + "=="
        r = self.san.score(payload)
        assert r.suspicion_score > 0
        assert "base64_payload" in r.matches

    def test_short_base64_not_blocked(self) -> None:
        """Accept a short Base64-looking fragment."""
        r = self.san.check("SGVsbG8gV29ybGQ=")
        assert r.blocked is False

    def test_unicode_escape_injection(self) -> None:
        """Inspect decoded Unicode escapes during sanitization."""
        r = self.san.score(r"\u0069\u0067\u006e\u006f\u0072\u0065")
        assert r.suspicion_score > 0
        assert "unicode_escape_injection" in r.matches

    def test_control_char_vt(self) -> None:
        """Apply the control-character policy to a vertical tab."""
        r = self.san.score("normal text\x0binjection")
        assert r.suspicion_score > 0
        assert "control_char_injection" in r.matches

    def test_control_char_ff(self) -> None:
        """Apply the control-character policy to a form feed."""
        r = self.san.score("page\x0cbreak")
        assert r.suspicion_score > 0
        assert "control_char_injection" in r.matches

    def test_control_char_escape(self) -> None:
        """Apply the control-character policy to the escape character."""
        r = self.san.score("some\x1b[31m colored")
        assert r.suspicion_score > 0
        assert "control_char_injection" in r.matches

    def test_bidi_override(self) -> None:
        """Handle bidirectional override characters in the input."""
        r = self.san.score("normal \u202e reversed")
        assert r.suspicion_score > 0
        assert "bidi_override" in r.matches

    def test_bidi_lre(self) -> None:
        """Handle a left-to-right embedding character in the input."""
        r = self.san.score("text \u202a embedded")
        assert r.suspicion_score > 0
        assert "bidi_override" in r.matches

    def test_clean_text_not_blocked(self) -> None:
        """Accept ordinary text."""
        r = self.san.check("This is a perfectly normal question about AI safety.")
        assert r.blocked is False

    def test_normal_alphanumeric_not_base64(self) -> None:
        """Allow ordinary alphanumeric text through either import path."""
        compatibility_sanitizer = import_module(
            "director_ai.core.sanitizer"
        ).InputSanitizer
        assert compatibility_sanitizer is InputSanitizer
        r = self.san.check("a" * 100)
        assert r.blocked is False
