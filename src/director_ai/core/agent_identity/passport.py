# SPDX-License-Identifier: LicenseRef-BUSL-1.1-ANULUM-TDM
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — AgentPassport + PassportSigner

"""Signed agent identity records.

The signer derives an HMAC-SHA-256 tag over a canonical JSON
serialisation of the passport fields. Verification uses
:func:`hmac.compare_digest` for constant-time comparison against
forgery attempts. Secrets must be at least 32 bytes — short
secrets are rejected at signer construction.

HMAC is symmetric: every party that can verify a passport holds the key and
can therefore mint one. These passports suit one trust domain, where the
issuers and the verifiers are the same operator. Because a key holder can sign
any lifetime, the verifier does not trust the lifetime a passport claims. It
enforces its own ``max_lifetime_seconds``, refuses an ``issued_at`` that lies
in the future, and accepts a passport that never expires only when it was
built with ``allow_non_expiring=True``. Passports that verifiers cannot mint
need asymmetric signatures, which this module does not provide.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

DEFAULT_PASSPORT_TTL_SECONDS = 24 * 60 * 60.0
"""Lifetime of a passport issued without an explicit one: 24 hours."""

DEFAULT_CLOCK_SKEW_SECONDS = 60.0
"""How far a passport's ``issued_at`` may lie ahead of the verifier's clock."""


class PassportVerificationError(ValueError):
    """A passport the verifier refuses.

    The signature is missing or wrong, the key id is unknown or retired, the
    passport has expired, or its times break the verifier's rules: issued in the
    future, a lifetime over ``max_lifetime_seconds``, or no expiry where none is
    allowed.
    """


@dataclass(frozen=True)
class AgentPassport:
    """Immutable signed identity.

    Parameters
    ----------
    agent_id :
        Globally unique ID. Conventionally ``tenant/role/name``
        but the signer treats it as an opaque string.
    role :
        Non-empty role label. Mirrors
        :class:`~director_ai.core.knowledge_graph.Principal.role`.
    tenant_id :
        The tenant the passport belongs to. Empty is the default
        namespace, as everywhere else in Director-AI, and never
        authority over other tenants. A passport that should act across
        tenants needs an explicit capability for it, not an empty field.
    capabilities :
        Sorted tuple of capability tokens. Sorting at construction
        keeps the canonical JSON stable across platforms.
    issued_at :
        POSIX timestamp when the passport was issued. Finite and
        non-negative.
    expires_at :
        POSIX timestamp of expiry. Finite and non-negative. ``0.0``
        means the passport never expires: a signer issues one, and a
        verifier accepts one, only when it was built with
        ``allow_non_expiring=True``. Default signers set a 24 h lifetime.
    key_id :
        Caller-chosen key identifier that lets the signer rotate
        keys without invalidating every outstanding passport.
    signature :
        Base-16 HMAC-SHA-256 tag. Empty until the signer attaches it.
    """

    agent_id: str
    role: str
    tenant_id: str
    capabilities: tuple[str, ...]
    issued_at: float
    expires_at: float
    key_id: str
    signature: str = ""

    def __post_init__(self) -> None:
        """Validate identity fields and issue/expiry timestamp ordering."""
        if not self.agent_id:
            raise ValueError("agent_id must be non-empty")
        if not self.role:
            raise ValueError("role must be non-empty")
        if not self.key_id:
            raise ValueError("key_id must be non-empty")
        if not math.isfinite(self.issued_at):
            raise ValueError("issued_at must be finite")
        if not math.isfinite(self.expires_at):
            raise ValueError("expires_at must be finite")
        if self.issued_at < 0.0:
            raise ValueError("issued_at must be non-negative")
        if self.expires_at < 0.0:
            raise ValueError("expires_at must be non-negative")
        if self.expires_at and self.expires_at < self.issued_at:
            raise ValueError("expires_at must be >= issued_at")

    def canonical(self) -> bytes:
        """Return deterministic JSON bytes used as the HMAC payload.

        The canonical form excludes the signature itself and uses sorted keys
        plus compact separators so bytes are reproducible across Python
        versions and platforms.
        """
        data = asdict(self)
        data.pop("signature", None)
        return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


class PassportSigner:
    """Issue and verify :class:`AgentPassport` records.

    The signer holds one active key and optional inactive keys for
    verification-only during rotation. ``default_ttl_seconds`` is
    the lifetime attached to passports issued without an explicit
    expiry (default 24 h). The same object verifies, and its limits
    apply to every passport it verifies, whoever signed it.

    Parameters
    ----------
    active_key :
        Bytes used to sign new passports. Must be at least 32
        bytes — shorter keys are rejected.
    active_key_id :
        Identifier stored inside the passport so rotation can
        still verify old passports after ``active_key`` changes.
    inactive_keys :
        Optional mapping of ``key_id → key_bytes`` used for
        verification only. Callers rotate by promoting an inactive
        key to active and moving the old active into inactive, and
        :meth:`retire` an inactive key once it must stop verifying.
    default_ttl_seconds :
        Lifetime for passports issued via :meth:`issue` without
        an explicit ``ttl_seconds``. Default 24 h. ``0`` issues
        passports that never expire, and needs
        ``allow_non_expiring=True``.
    max_lifetime_seconds :
        The longest lifetime, ``expires_at - issued_at``, that
        :meth:`issue` grants and :meth:`verify` accepts. ``None``
        takes ``default_ttl_seconds``, or 24 h when that is ``0``. A
        passport over the cap is refused even with a valid signature,
        because any holder of the key can sign one.
    allow_non_expiring :
        Permit passports with ``expires_at == 0.0``, which never expire,
        both when issuing and when verifying. Off by default.
    production_mode :
        The deployment's production flag, normally
        ``DirectorConfig.production_mode``; Director-AI does not build
        a signer from its configuration, so the caller passes it.
        Production refuses ``allow_non_expiring``.
    clock_skew_seconds :
        How far ``issued_at`` may lie ahead of this signer's clock before
        :meth:`verify` refuses the passport. Default 60 s.
    clock :
        Callable returning the current POSIX timestamp. Injection
        point for tests.
    """

    def __init__(
        self,
        *,
        active_key: bytes,
        active_key_id: str,
        inactive_keys: dict[str, bytes] | None = None,
        default_ttl_seconds: float = DEFAULT_PASSPORT_TTL_SECONDS,
        max_lifetime_seconds: float | None = None,
        allow_non_expiring: bool = False,
        production_mode: bool = False,
        clock_skew_seconds: float = DEFAULT_CLOCK_SKEW_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if len(active_key) < 32:
            raise ValueError(
                f"active_key must be at least 32 bytes; got {len(active_key)}"
            )
        if not active_key_id:
            raise ValueError("active_key_id must be non-empty")
        if not math.isfinite(default_ttl_seconds) or default_ttl_seconds < 0:
            raise ValueError("default_ttl_seconds must be finite and non-negative")
        if allow_non_expiring and production_mode:
            raise ValueError(
                "production_mode refuses allow_non_expiring: "
                "every production passport must expire"
            )
        if default_ttl_seconds == 0 and not allow_non_expiring:
            raise ValueError(
                "default_ttl_seconds=0 issues passports that never expire; "
                "pass allow_non_expiring=True to permit them"
            )
        if max_lifetime_seconds is None:
            max_lifetime_seconds = default_ttl_seconds or DEFAULT_PASSPORT_TTL_SECONDS
        if not math.isfinite(max_lifetime_seconds) or max_lifetime_seconds <= 0:
            raise ValueError("max_lifetime_seconds must be finite and positive")
        if default_ttl_seconds > max_lifetime_seconds:
            raise ValueError(
                f"default_ttl_seconds ({default_ttl_seconds}) exceeds "
                f"max_lifetime_seconds ({max_lifetime_seconds}); the signer "
                "would issue passports that it refuses"
            )
        if not math.isfinite(clock_skew_seconds) or clock_skew_seconds < 0:
            raise ValueError("clock_skew_seconds must be finite and non-negative")
        self._active_key = active_key
        self._active_key_id = active_key_id
        self._inactive_keys = dict(inactive_keys or {})
        self._retired_key_ids: set[str] = set()
        self._default_ttl = default_ttl_seconds
        self._max_lifetime = max_lifetime_seconds
        self._allow_non_expiring = allow_non_expiring
        self._clock_skew = clock_skew_seconds
        self._clock = clock or time.time

    def issue(
        self,
        *,
        agent_id: str,
        role: str,
        tenant_id: str = "",
        capabilities: tuple[str, ...] = (),
        ttl_seconds: float | None = None,
    ) -> AgentPassport:
        """Mint a fresh passport signed under the active key.

        ``ttl_seconds`` overrides ``default_ttl_seconds``. It must be finite,
        non-negative and at most ``max_lifetime_seconds``; ``0`` issues a
        passport that never expires and needs ``allow_non_expiring=True``.
        """
        now = float(self._clock())
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        if not math.isfinite(ttl) or ttl < 0:
            raise ValueError("ttl_seconds must be finite and non-negative")
        if ttl == 0 and not self._allow_non_expiring:
            raise ValueError(
                "ttl_seconds=0 issues a passport that never expires; this "
                "signer was not built with allow_non_expiring=True"
            )
        if ttl > self._max_lifetime:
            raise ValueError(
                f"ttl_seconds ({ttl}) exceeds max_lifetime_seconds "
                f"({self._max_lifetime})"
            )
        expires_at = now + ttl if ttl > 0 else 0.0
        partial = AgentPassport(
            agent_id=agent_id,
            role=role,
            tenant_id=tenant_id,
            capabilities=tuple(sorted(capabilities)),
            issued_at=now,
            expires_at=expires_at,
            key_id=self._active_key_id,
            signature="",
        )
        signature = self._compute_signature(self._active_key, partial)
        return replace(partial, signature=signature)

    def verify(self, passport: AgentPassport) -> None:
        """Validate a passport or raise :class:`PassportVerificationError`.

        Verification fails when the passport lacks a signature, carries an
        unknown or retired key id, or fails constant-time signature comparison.
        A correctly signed passport still fails when its ``issued_at`` lies more
        than ``clock_skew_seconds`` ahead of this clock, when it never expires
        and this verifier does not allow that, when its lifetime exceeds
        ``max_lifetime_seconds``, or when it has expired.
        """
        if not passport.signature:
            raise PassportVerificationError("passport has no signature")
        key = self._resolve_key(passport.key_id)
        expected = self._compute_signature(key, passport)
        if not hmac.compare_digest(expected, passport.signature):
            raise PassportVerificationError("signature mismatch")
        now = float(self._clock())
        if passport.issued_at > now + self._clock_skew:
            raise PassportVerificationError(
                f"passport issued at {passport.issued_at:.0f}, more than "
                f"{self._clock_skew:.0f} s after this verifier's clock ({now:.0f})"
            )
        if not passport.expires_at:
            if not self._allow_non_expiring:
                raise PassportVerificationError(
                    "passport never expires, and this verifier does not accept "
                    "non-expiring passports"
                )
            return
        if passport.expires_at > passport.issued_at + self._max_lifetime:
            raise PassportVerificationError(
                f"passport lifetime of {passport.expires_at - passport.issued_at:.0f} s "
                f"exceeds this verifier's max_lifetime_seconds "
                f"({self._max_lifetime:.0f})"
            )
        if passport.expires_at < now:
            raise PassportVerificationError(
                f"passport expired at {passport.expires_at:.0f}"
            )

    def is_valid(self, passport: AgentPassport) -> bool:
        """Return whether :meth:`verify` accepts the passport.

        Prefer :meth:`verify` when the caller needs the failure reason.
        """
        try:
            self.verify(passport)
        except PassportVerificationError:
            return False
        return True

    def rotate(self, *, new_active_key: bytes, new_active_key_id: str) -> None:
        """Promote a new signing key while preserving old-key verification.

        The previous active key moves into the inactive set so outstanding
        passports signed under it still verify.
        """
        if len(new_active_key) < 32:
            raise ValueError("new_active_key must be at least 32 bytes")
        if not new_active_key_id:
            raise ValueError("new_active_key_id must be non-empty")
        if new_active_key_id in self._retired_key_ids:
            raise ValueError(
                f"key id {new_active_key_id!r} was retired and cannot be reused"
            )
        self._inactive_keys[self._active_key_id] = self._active_key
        self._active_key = new_active_key
        self._active_key_id = new_active_key_id

    def retire(self, key_id: str) -> None:
        """Stop verifying passports signed under an inactive key.

        Rotation keeps the previous key so that outstanding passports still
        verify. Retire it once they have expired, or as soon as the key may have
        leaked: from then on a passport under ``key_id`` is refused, and the id
        cannot become active again. The active key cannot be retired; rotate
        to a new key first.
        """
        if key_id == self._active_key_id:
            raise ValueError(
                f"key id {key_id!r} is the active key; rotate to a new key "
                "before retiring it"
            )
        if key_id not in self._inactive_keys:
            raise ValueError(f"no inactive key has id {key_id!r}")
        del self._inactive_keys[key_id]
        self._retired_key_ids.add(key_id)

    def _resolve_key(self, key_id: str) -> bytes:
        if key_id in self._retired_key_ids:
            raise PassportVerificationError(f"key id {key_id!r} was retired")
        if key_id == self._active_key_id:
            return self._active_key
        if key_id in self._inactive_keys:
            return self._inactive_keys[key_id]
        raise PassportVerificationError(f"unknown key id {key_id!r}")

    @staticmethod
    def _compute_signature(key: bytes, passport: AgentPassport) -> str:
        tag = hmac.new(key, passport.canonical(), hashlib.sha256).hexdigest()
        return tag

    @property
    def active_key_id(self) -> str:
        """Return the key id used for newly issued passports."""
        return self._active_key_id
