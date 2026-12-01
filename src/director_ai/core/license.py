# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Licence validation
"""License validation for commercial Director-AI deployments.

License keys follow the format: DAI-{TIER}-{UUID}
Example: DAI-PRO-a8f3e2b1-9c4d-4e5f-b6a7-1234567890ab

License files are signed JSON containing key, tier, licensee, and dates.
Validation is offline-only — no phone-home, no DRM.

Offline signing and verification
--------------------------------
Licences are signed with an offline Ed25519 private key
(``DIRECTOR_LICENSE_PRIVATE_KEY``, held by ANULUM, never distributed) and
verified against the public key embedded below — holders of the public key
cannot mint licences. The legacy symmetric-HMAC scheme
(``DIRECTOR_LICENSE_SIGNING_KEY``) is forgeable by design: the verification
secret IS the signing secret, so any deployment able to validate could also
mint any tier. Legacy HMAC licences are therefore rejected by default and
accepted only during migration when ``DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC`` is
explicitly set; re-issue customer licences with Ed25519 signatures instead.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

logger = logging.getLogger("director_ai.license")

TIERS = {"community", "indie", "pro", "enterprise", "trial"}

# Capability rank of each tier for gating: a higher rank unlocks everything at
# or below it. Community/open-core is 0; ``trial`` grants pro-level access for
# the trial window. The exact tier-to-capability matrix (which features require
# which tier, and whether enforcement is on by default) is a commercial policy
# decision layered on top of this mechanism.
_TIER_RANK = {"community": 0, "indie": 1, "trial": 2, "pro": 2, "enterprise": 3}
_ENFORCE_ENV = "DIRECTOR_ENFORCE_LICENSE_TIER"
_LEGACY_HMAC_ENV = "DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC"


class LicenseError(RuntimeError):
    """Raised when the active license does not cover a requested capability."""


def tier_rank(tier: str) -> int:
    """Return the capability rank of a tier; unknown tiers rank as community (0)."""
    return _TIER_RANK.get(tier.strip().lower(), 0)


def require_tier(info: LicenseInfo, minimum: str, *, capability: str = "") -> None:
    """Raise :class:`LicenseError` unless the license reaches ``minimum``.

    Rank-based, so a higher tier satisfies a lower minimum. A ``minimum`` at
    community rank (0) always passes. An invalid license is treated as
    community. The message names the required and active tiers so the caller can
    surface an actionable upgrade path.
    """
    required = tier_rank(minimum)
    if required <= 0:
        return
    current = tier_rank(info.tier) if info.valid else 0
    if current < required:
        detail = f" for {capability}" if capability else ""
        active = info.tier if info.valid else "community"
        raise LicenseError(
            f"This capability{detail} requires the '{minimum}' tier or higher; "
            f"the active license is '{active}'. See https://anulum.li for licensing."
        )


def tier_enforcement_enabled() -> bool:
    """Whether runtime license-tier enforcement is opted in via the environment."""
    return os.environ.get(_ENFORCE_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def enforce_capability_tier(capability: str, *, minimum: str = "pro") -> None:
    """Enforce the license tier for an advanced capability when opted in.

    No-op unless ``DIRECTOR_ENFORCE_LICENSE_TIER`` is truthy, so the default
    stays backward-compatible (advisory). When enabled, loads the active license
    and raises :class:`LicenseError` if it does not reach ``minimum``.
    """
    if not tier_enforcement_enabled():
        return
    require_tier(load_license(), minimum, capability=capability)


def _signing_secret() -> bytes:
    secret = os.environ.get("DIRECTOR_LICENSE_SIGNING_KEY", "").strip()
    if not secret:
        raise RuntimeError(
            "DIRECTOR_LICENSE_SIGNING_KEY not set. "
            "License generation/validation requires the signing key in the environment."
        )
    return secret.encode("utf-8")


def _legacy_hmac_allowed() -> bool:
    """Whether the deprecated symmetric-HMAC licence path is explicitly opted in.

    The HMAC scheme is forgeable by any holder of the shared secret, so both
    validating and minting HMAC licences require ``DIRECTOR_LICENSE_ALLOW_LEGACY_HMAC``
    to be set truthily — a migration-window escape hatch, not a supported mode.
    """
    return os.environ.get(_LEGACY_HMAC_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


# ANULUM's Ed25519 license-verification public key (hex, 32 bytes / 64 hex chars).
# Signed licences are verified against THIS embedded key; the matching private
# key is held OFFLINE by ANULUM and never ships, so a client — who only has the
# public key — cannot forge a licence (unlike the legacy symmetric HMAC scheme,
# where possessing the verification secret is enough to mint any tier).
#
# Generate the keypair with ``python tools/generate_license_keypair.py`` on an
# offline machine and paste the printed public key below. Until the key ceremony
# is complete this is empty and signed-licence verification is unavailable in
# this build (legacy HMAC licences still validate).
_LICENSE_ED25519_PUBLIC_KEY_HEX = ""

# Signature fields excluded from the canonically-serialised message that both the
# signer and verifier hash over.
_SIGNATURE_FIELDS = ("signature", "ed25519_signature")

_ED25519_CRYPTO_HINT = (
    "Ed25519 license verification requires the 'cryptography' package "
    "(pip install director-ai[crypto])."
)


def _canonical_license_message(data: dict[str, Any]) -> bytes:
    """Serialise the licence payload (minus signature fields) for signing/verifying."""
    payload = {k: v for k, v in data.items() if k not in _SIGNATURE_FIELDS}
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _verify_ed25519_signature(
    data: dict[str, Any], signature_hex: str
) -> tuple[bool, str]:
    """Verify a licence's Ed25519 signature against the embedded public key.

    Returns ``(ok, message)``. ``ok`` is ``False`` (with an explanatory message)
    when no public key is embedded, ``cryptography`` is unavailable, or the
    signature does not verify.
    """
    if not _LICENSE_ED25519_PUBLIC_KEY_HEX:
        return False, (
            "This build has no embedded license public key; cannot verify signed "
            "licences. Complete the key ceremony (tools/generate_license_keypair.py)."
        )
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        return False, _ED25519_CRYPTO_HINT
    try:
        public_key = Ed25519PublicKey.from_public_bytes(
            bytes.fromhex(_LICENSE_ED25519_PUBLIC_KEY_HEX)
        )
        public_key.verify(
            bytes.fromhex(signature_hex), _canonical_license_message(data)
        )
    except InvalidSignature:
        return False, "Invalid license signature"
    except ValueError:
        return False, "Malformed license signature or public key"
    return True, ""


@dataclass(frozen=True)
class LicenseInfo:
    """Validated license state returned by local license checks."""

    tier: str = "community"
    licensee: str = ""
    email: str = ""
    key: str = ""
    issued: str = ""
    expires: str = ""
    deployments: int = 0
    valid: bool = False
    message: str = ""

    @property
    def is_commercial(self) -> bool:
        """Return whether the license unlocks paid deployment rights."""
        return self.valid and self.tier in ("indie", "pro", "enterprise")

    @property
    def is_trial(self) -> bool:
        """Return whether the license is an active trial license."""
        return self.valid and self.tier == "trial"

    @property
    def expired(self) -> bool:
        """Return whether the license expiry is missing or already past."""
        if not self.expires:
            return False
        try:
            exp = datetime.fromisoformat(self.expires)
            return datetime.now(UTC) > exp
        except (ValueError, TypeError):
            return True  # malformed expiry = expired (fail closed)


def validate_key(key: str) -> LicenseInfo:
    """Validate a license key string (DAI-TIER-UUID format)."""
    return _validate_key(key, show_tier=True)


def _validate_key(key: str, *, show_tier: bool) -> LicenseInfo:
    """Validate key syntax, with optional detail for standalone diagnostics."""
    if not key or not key.startswith("DAI-"):
        return LicenseInfo(message="No license key provided")

    parts = key.split("-", 2)
    if len(parts) != 3:
        return LicenseInfo(message="Invalid key format")

    tier = parts[1].lower()
    if tier not in TIERS:
        return LicenseInfo(
            message=f"Unknown tier: {tier}" if show_tier else "Unknown tier"
        )

    key_id = parts[2].strip()
    if not key_id:
        return LicenseInfo(message="Invalid key format")

    try:
        parsed = UUID(key_id)
    except ValueError:
        return LicenseInfo(message="Invalid key UUID")

    if str(parsed) != key_id.lower():
        return LicenseInfo(message="Invalid key UUID")

    return LicenseInfo(
        tier=tier,
        key=key,
        valid=True,
        message=f"License key accepted ({tier})",
    )


def validate_file(path: str | Path) -> LicenseInfo:
    """Read and validate a signed JSON licence object.

    Parameters
    ----------
    path : str or Path
        Location of the UTF-8 JSON licence file.

    Returns
    -------
    LicenseInfo
        Validation result, including an invalid result for unreadable files
        and malformed JSON roots or field types.
    """
    return _validate_file(path)


def _validate_file(
    path: str | Path, *, legacy_key: Callable[[], str | None] | None = None
) -> LicenseInfo:
    """Validate a licence file using its existing or an explicit legacy signer."""
    try:
        p = Path(path).expanduser()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return LicenseInfo(message=f"License file not found: {p}")
    except (ValueError, OSError, RuntimeError):
        return LicenseInfo(message="Cannot read license file")

    if not isinstance(data, dict):
        return LicenseInfo(message="License file must contain a JSON object")

    for field in (
        "key",
        "tier",
        "licensee",
        "email",
        "issued",
        "expires",
        "signature",
        "ed25519_signature",
    ):
        if field in data and not isinstance(data[field], str):
            return LicenseInfo(message=f"Invalid type for license field: {field}")
    if "deployments" in data and type(data["deployments"]) is not int:
        return LicenseInfo(message="Invalid type for license field: deployments")

    # Prefer the asymmetric Ed25519 signature (forgery-resistant: the private key
    # never ships). The legacy symmetric HMAC signature is rejected by default —
    # accepting it unconditionally would let any holder of the shared secret
    # forge a licence simply by omitting ``ed25519_signature`` (downgrade attack).
    ed25519_sig = str(data.get("ed25519_signature", ""))
    if ed25519_sig:
        ok, message = _verify_ed25519_signature(data, ed25519_sig)
        if not ok:
            return LicenseInfo(message=message)
    else:
        if not _legacy_hmac_allowed():
            return LicenseInfo(
                message=(
                    "License file has no Ed25519 signature. Legacy HMAC licences "
                    "are deprecated and rejected by default (the shared secret can "
                    "mint any tier); re-issue the licence with an Ed25519 signature "
                    f"or set {_LEGACY_HMAC_ENV}=1 during migration."
                )
            )
        if legacy_key is not None:
            explicit = (legacy_key() or "").strip()
            if not explicit:
                return LicenseInfo(
                    message="Signing key not configured; cannot validate license file"
                )
            secret = explicit.encode("utf-8")
        else:
            try:
                secret = _signing_secret()
            except RuntimeError:
                return LicenseInfo(
                    message="Signing key not configured; cannot validate license file"
                )
        sig = data.get("signature", "")
        payload = {k: v for k, v in data.items() if k != "signature"}
        expected_sig = hmac.new(
            secret, json.dumps(payload, sort_keys=True).encode(), hashlib.sha256
        ).hexdigest()
        if not sig.isascii() or not hmac.compare_digest(sig, expected_sig):
            return LicenseInfo(message="Invalid license signature")

    tier = data.get("tier", "").lower()
    if tier not in TIERS:
        return LicenseInfo(message=f"Unknown tier in license: {tier}")

    key_info = validate_key(str(data.get("key", "")).strip())
    if not key_info.valid:
        return LicenseInfo(message=f"Invalid license key in file: {key_info.message}")
    if key_info.tier != tier:
        return LicenseInfo(message="License tier does not match key tier")

    info = LicenseInfo(
        tier=tier,
        licensee=data.get("licensee", ""),
        email=data.get("email", ""),
        key=data.get("key", ""),
        issued=data.get("issued", ""),
        expires=data.get("expires", ""),
        deployments=data.get("deployments", 0),
        valid=True,
        message=f"License valid ({tier})",
    )

    if info.expired:
        return LicenseInfo(
            tier=info.tier,
            licensee=info.licensee,
            email=info.email,
            key=info.key,
            expires=info.expires,
            valid=False,
            message=f"License expired on {info.expires}",
        )

    return info


@dataclass(frozen=True, repr=False)
class _WorkerLicenseInputs:
    """Private licence inputs that carry no repr of their credential values."""

    key: str
    polar_token: Callable[[], str]
    legacy_key: Callable[[], str | None]


def load_license(*, _worker: _WorkerLicenseInputs | None = None) -> LicenseInfo:
    """Load license from environment or file.

    Checks in order:
    1. DIRECTOR_LICENSE_KEY + DIRECTOR_AI_POLAR_ORG_ID via Polar validation
    2. DIRECTOR_LICENSE_KEY env var (syntax check only; does not activate)
    3. DIRECTOR_LICENSE_FILE env var (path to signed JSON)
    4. ~/.director-ai/license.json (default file location)
    5. Falls back to the open-core community tier (Apache-2.0 core + LicenseRef-BUSL-1.1-ANULUM-TDM
       advanced, free for non-production)
    """
    key = (
        _worker.key
        if _worker is not None
        else os.environ.get("DIRECTOR_LICENSE_KEY", "")
    ).strip()
    if key:
        polar_org_id = os.environ.get("DIRECTOR_AI_POLAR_ORG_ID", "").strip()
        if polar_org_id:
            from director_ai.core.polar_license import (
                _validate_polar_key,
                validate_polar_key,
            )

            if _worker is None:
                polar_info = validate_polar_key(key, polar_org_id)
            else:
                polar_info = _validate_polar_key(
                    key, polar_org_id, worker_token=_worker.polar_token
                )
            if polar_info.valid:
                logger.info("License: %s (Polar)", polar_info.message)
                return polar_info
            logger.warning("Polar license invalid: %s", polar_info.message)

        key_info = _validate_key(key, show_tier=_worker is None)
        if key_info.valid:
            logger.warning(
                "Bare DIRECTOR_LICENSE_KEY is not sufficient; "
                "provide DIRECTOR_LICENSE_FILE with a signed license.",
            )
        else:
            logger.warning("License key invalid: %s", key_info.message)

    file_path = os.environ.get("DIRECTOR_LICENSE_FILE", "").strip()
    if file_path:
        if _worker is None:
            info = validate_file(file_path)
        else:
            info = _validate_file(file_path, legacy_key=_worker.legacy_key)
        if info.valid:
            logger.info(
                "License: %s (file)", info.message if _worker is None else info.tier
            )
            return info
        logger.warning(
            "License file invalid: %s",
            info.message if _worker is None else "validation refused",
        )

    default_path = Path.home() / ".director-ai" / "license.json"
    if default_path.exists():
        if _worker is None:
            info = validate_file(default_path)
        else:
            info = _validate_file(default_path, legacy_key=_worker.legacy_key)
        if info.valid:
            logger.info(
                "License: %s (default file)",
                info.message if _worker is None else info.tier,
            )
            return info

    logger.info(
        "License: open core (Apache-2.0 + LicenseRef-BUSL-1.1-ANULUM-TDM, community)"
    )
    return LicenseInfo(
        tier="community",
        valid=True,
        message="open core: Apache-2.0 + LicenseRef-BUSL-1.1-ANULUM-TDM (no commercial license)",
    )


def generate_license(
    tier: str,
    licensee: str,
    email: str,
    days: int = 365,
    deployments: int = 1,
) -> dict[str, str | int]:
    """Generate a signed license file (for admin/sales use).

    Returns a dict ready to be written as JSON.
    """
    import uuid

    now = datetime.now(UTC)
    from datetime import timedelta

    payload: dict[str, str | int] = {
        "key": f"DAI-{tier.upper()}-{uuid.uuid4()}",
        "tier": tier.lower(),
        "licensee": licensee,
        "email": email,
        "issued": now.isoformat(),
        "expires": (now + timedelta(days=days)).isoformat() if days > 0 else "",
        "deployments": deployments,
        "version": "1",
    }
    # Sign asymmetrically with the offline Ed25519 private key
    # (DIRECTOR_LICENSE_PRIVATE_KEY, hex). Minting new licences with the legacy
    # symmetric HMAC signature is deprecated — such licences are forgeable by
    # any secret holder and are rejected by default at validation — so it
    # requires the same explicit migration opt-in as validating them.
    private_key_hex = os.environ.get("DIRECTOR_LICENSE_PRIVATE_KEY", "").strip()
    if private_key_hex:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        private_key = Ed25519PrivateKey.from_private_bytes(
            bytes.fromhex(private_key_hex)
        )
        signature = private_key.sign(_canonical_license_message(payload))
        payload["ed25519_signature"] = signature.hex()
    else:
        if not _legacy_hmac_allowed():
            raise RuntimeError(
                "DIRECTOR_LICENSE_PRIVATE_KEY not set. New licences are signed "
                "with Ed25519; the legacy HMAC path is deprecated (forgeable by "
                f"any secret holder) and requires {_LEGACY_HMAC_ENV}=1."
            )
        payload["signature"] = hmac.new(
            _signing_secret(),
            json.dumps(payload, sort_keys=True).encode(),
            hashlib.sha256,
        ).hexdigest()
    return payload
