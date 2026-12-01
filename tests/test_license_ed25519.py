# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Ed25519 License Signing Tests
"""Test Ed25519 licence signing and verification."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from director_ai.core import license as lic
from tools.generate_license_keypair import generate_keypair
from tools.generate_license_keypair import main as keygen_main


@pytest.fixture
def signing_keypair(monkeypatch: pytest.MonkeyPatch) -> tuple[str, str]:
    """Embed a fresh test public key and expose its private key for signing."""
    private_hex, public_hex = generate_keypair()
    monkeypatch.setattr(lic, "_LICENSE_ED25519_PUBLIC_KEY_HEX", public_hex)
    monkeypatch.setenv("DIRECTOR_LICENSE_PRIVATE_KEY", private_hex)
    monkeypatch.delenv("DIRECTOR_LICENSE_SIGNING_KEY", raising=False)
    return private_hex, public_hex


class TestKeygenTool:
    """Generate signing keys and enforce safe key-output paths."""

    def test_generate_keypair_returns_two_distinct_32_byte_keys(self) -> None:
        """Return distinct 32-byte public and private keys."""
        private_hex, public_hex = generate_keypair()
        assert len(bytes.fromhex(private_hex)) == 32
        assert len(bytes.fromhex(public_hex)) == 32
        assert private_hex != public_hex

    def test_keypair_round_trips_sign_and_verify(self) -> None:
        """Verify a message signature with the generated public key."""
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )

        private_hex, public_hex = generate_keypair()
        message = b"licence-payload"
        signature = Ed25519PrivateKey.from_private_bytes(
            bytes.fromhex(private_hex)
        ).sign(message)
        # verify() raises on mismatch; a clean call means the pair is consistent.
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_hex)).verify(
            signature, message
        )

    def test_main_writes_private_key_0600_and_prints_public(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Write the private key with owner-only permissions and print the public key."""
        private_dir = tmp_path / "private"
        public_dir = tmp_path / "public"
        private_dir.mkdir()
        public_dir.mkdir()
        out = private_dir / "priv.hex"
        public_out = public_dir / "PUBLIC_KEY_ONLY.txt"
        assert (
            keygen_main(
                [
                    "--private-out",
                    str(out),
                    "--public-out",
                    str(public_out),
                ]
            )
            == 0
        )
        if os.name != "nt":
            assert stat.S_IMODE(out.stat().st_mode) == 0o600
        assert len(bytes.fromhex(out.read_text().strip())) == 32
        assert len(bytes.fromhex(public_out.read_text().strip())) == 32
        captured = capsys.readouterr()
        assert "Public key" in captured.out
        assert out.read_text().strip() not in captured.out

    def test_main_refuses_to_overwrite_private_key(self, tmp_path: Path) -> None:
        """Preserve an existing file when asked to overwrite the private key."""
        out = tmp_path / "priv.hex"
        out.write_text("keep-me", encoding="utf-8")

        with pytest.raises(FileExistsError):
            keygen_main(["--private-out", str(out)])

        assert out.read_text(encoding="utf-8") == "keep-me"

    def test_main_refuses_existing_public_output_without_private_residue(
        self, tmp_path: Path
    ) -> None:
        """Refuse an occupied public output path without leaving a private key behind."""
        private_dir = tmp_path / "private"
        public_dir = tmp_path / "public"
        private_dir.mkdir()
        public_dir.mkdir()
        private_out = private_dir / "priv.hex"
        public_out = public_dir / "PUBLIC_KEY_ONLY.txt"
        public_out.write_text("keep-public", encoding="utf-8")

        with pytest.raises(FileExistsError):
            keygen_main(
                [
                    "--private-out",
                    str(private_out),
                    "--public-out",
                    str(public_out),
                ]
            )

        assert not private_out.exists()
        assert public_out.read_text(encoding="utf-8") == "keep-public"

    def test_main_refuses_private_and_public_outputs_in_same_directory(
        self, tmp_path: Path
    ) -> None:
        """Require separate directories for public and private key output."""
        with pytest.raises(SystemExit):
            keygen_main(
                [
                    "--private-out",
                    str(tmp_path / "priv.hex"),
                    "--public-out",
                    str(tmp_path / "PUBLIC_KEY_ONLY.txt"),
                ]
            )
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.skipif(os.name == "nt", reason="symlink setup varies on Windows")
    def test_main_refuses_private_output_symlink(self, tmp_path: Path) -> None:
        """Refuse a symlink as the private key output and preserve its target."""
        target = tmp_path / "target.hex"
        target.write_text("keep-target", encoding="utf-8")
        link = tmp_path / "priv.hex"
        link.symlink_to(target)

        with pytest.raises(FileExistsError):
            keygen_main(["--private-out", str(link)])

        assert target.read_text(encoding="utf-8") == "keep-target"

    def test_main_requires_explicit_absolute_private_output(self) -> None:
        """Require the caller to supply an absolute private key path."""
        with pytest.raises(SystemExit):
            keygen_main([])
        with pytest.raises(SystemExit):
            keygen_main(["--private-out", "relative.hex"])


class TestEd25519SigningAndVerification:
    """Sign and validate licences with Ed25519."""

    def test_generate_signs_with_ed25519_when_private_key_present(
        self, signing_keypair: tuple[str, str]
    ) -> None:
        """Choose Ed25519 signing when the private key is configured."""
        payload = lic.generate_license("pro", "Acme", "a@acme.example")
        assert "ed25519_signature" in payload
        assert "signature" not in payload

    def test_signed_license_validates(
        self, signing_keypair: tuple[str, str], tmp_path: Path
    ) -> None:
        """Verify a signed licence and recover its tier."""
        payload = lic.generate_license("pro", "Acme", "a@acme.example")
        path = tmp_path / "lic.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        info = lic.validate_file(path)

        assert info.valid is True
        assert info.tier == "pro"

    def test_tampered_tier_is_rejected(
        self, signing_keypair: tuple[str, str], tmp_path: Path
    ) -> None:
        """Reject a licence after its signed tier is changed."""
        payload = lic.generate_license("pro", "Acme", "a@acme.example")
        payload["tier"] = "enterprise"  # attempt a self-serve tier upgrade
        path = tmp_path / "lic.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        info = lic.validate_file(path)

        assert info.valid is False
        assert "signature" in info.message.lower()

    def test_forged_signature_is_rejected(
        self, signing_keypair: tuple[str, str], tmp_path: Path
    ) -> None:
        """Reject a licence whose signature fails verification."""
        payload = lic.generate_license("pro", "Acme", "a@acme.example")
        payload["ed25519_signature"] = "00" * 64
        path = tmp_path / "lic.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        info = lic.validate_file(path)

        assert info.valid is False

    def test_malformed_signature_hex_is_rejected_with_clear_message(
        self, signing_keypair: tuple[str, str], tmp_path: Path
    ) -> None:
        """Explain an invalid hexadecimal licence signature."""
        payload = lic.generate_license("pro", "Acme", "a@acme.example")
        payload["ed25519_signature"] = "not-hex!"
        path = tmp_path / "malformed.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        info = lic.validate_file(path)

        assert info.valid is False
        assert "malformed" in info.message.lower()

    def test_signature_from_a_different_key_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reject a licence signed by a different key."""
        # A client with only the public key cannot forge: signing with their own
        # private key fails verification against ANULUM's embedded public key.
        attacker_priv, _attacker_pub = generate_keypair()
        _anulum_priv, anulum_pub = generate_keypair()
        monkeypatch.setattr(lic, "_LICENSE_ED25519_PUBLIC_KEY_HEX", anulum_pub)
        monkeypatch.setenv("DIRECTOR_LICENSE_PRIVATE_KEY", attacker_priv)
        monkeypatch.delenv("DIRECTOR_LICENSE_SIGNING_KEY", raising=False)

        payload = lic.generate_license("enterprise", "Attacker", "x@x.example")
        path = tmp_path / "forged.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        info = lic.validate_file(path)

        assert info.valid is False
        assert "signature" in info.message.lower()


class TestEmbeddedKeyAndBackwardCompatibility:
    """Control verification keys and explicitly enabled legacy licence handling."""

    def test_signed_license_without_embedded_key_cannot_verify(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refuse verification when the embedded public key is absent."""
        private_hex, _public_hex = generate_keypair()
        monkeypatch.setenv("DIRECTOR_LICENSE_PRIVATE_KEY", private_hex)
        monkeypatch.setattr(lic, "_LICENSE_ED25519_PUBLIC_KEY_HEX", "")
        payload = lic.generate_license("pro", "Acme", "a@acme.example")
        path = tmp_path / "lic.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        info = lic.validate_file(path)

        assert info.valid is False
        assert "public key" in info.message.lower()

    def test_legacy_hmac_license_validates_only_with_explicit_opt_in(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Accept a legacy HMAC licence only when legacy validation is enabled."""
        monkeypatch.delenv("DIRECTOR_LICENSE_PRIVATE_KEY", raising=False)
        monkeypatch.setenv("DIRECTOR_LICENSE_SIGNING_KEY", "legacy-secret")
        monkeypatch.setenv("DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC", "1")
        payload = lic.generate_license("indie", "Old Corp", "old@x.example")
        assert "signature" in payload
        assert "ed25519_signature" not in payload
        path = tmp_path / "legacy.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        info = lic.validate_file(path)

        assert info.valid is True
        assert info.tier == "indie"

    def test_default_build_ships_no_embedded_public_key(self) -> None:
        """Keep the licence verification key unset in the default build."""
        # Empty until ANULUM completes the key ceremony (see the module comment);
        # this test guards against an accidental placeholder key being committed.
        assert lic._LICENSE_ED25519_PUBLIC_KEY_HEX == ""


class TestLegacyHmacDowngradeIsClosed:
    """Keep Ed25519 verification separate from opt-in legacy HMAC signing."""

    @pytest.fixture
    def legacy_minting_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> Path:
        """Mint a legacy HMAC licence, then drop the migration opt-in."""
        monkeypatch.delenv("DIRECTOR_LICENSE_PRIVATE_KEY", raising=False)
        monkeypatch.setenv("DIRECTOR_LICENSE_SIGNING_KEY", "shared-secret")
        monkeypatch.setenv("DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC", "1")
        payload = lic.generate_license("enterprise", "Forger", "f@x.example")
        path = tmp_path / "hmac.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        monkeypatch.delenv("DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC", raising=False)
        return path

    def test_hmac_licence_rejected_by_default(self, legacy_minting_env: Path) -> None:
        """Reject a legacy HMAC licence with default settings."""
        # Holding the shared HMAC secret must NOT be enough to mint a licence:
        # without the migration opt-in the HMAC branch is closed outright.
        info = lic.validate_file(legacy_minting_env)

        assert info.valid is False
        assert "deprecated" in info.message.lower()
        assert "DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC" in info.message

    def test_stripping_ed25519_signature_cannot_downgrade_to_hmac(
        self,
        signing_keypair: tuple[str, str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Require Ed25519 verification for licences issued with an Ed25519 signature."""
        # Downgrade attack: take a signed licence, strip the Ed25519 signature,
        # re-sign the upgraded payload with the known shared HMAC secret.
        import hashlib
        import hmac as hmac_mod

        payload = lic.generate_license("pro", "Acme", "a@acme.example")
        del payload["ed25519_signature"]
        payload["tier"] = "enterprise"
        key = payload["key"]
        assert isinstance(key, str)
        payload["key"] = key.replace("DAI-PRO-", "DAI-ENTERPRISE-")
        secret = b"shared-secret"
        payload["signature"] = hmac_mod.new(
            secret, json.dumps(payload, sort_keys=True).encode(), hashlib.sha256
        ).hexdigest()
        monkeypatch.setenv("DIRECTOR_LICENSE_SIGNING_KEY", "shared-secret")
        monkeypatch.delenv("DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC", raising=False)
        path = tmp_path / "downgraded.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        info = lic.validate_file(path)

        assert info.valid is False
        assert "deprecated" in info.message.lower()

    def test_generate_refuses_hmac_minting_by_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Require explicit opt-in before minting a legacy HMAC licence."""
        monkeypatch.delenv("DIRECTOR_LICENSE_PRIVATE_KEY", raising=False)
        monkeypatch.delenv("DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC", raising=False)
        monkeypatch.setenv("DIRECTOR_LICENSE_SIGNING_KEY", "shared-secret")

        with pytest.raises(RuntimeError, match="Ed25519"):
            lic.generate_license("pro", "Acme", "a@acme.example")
