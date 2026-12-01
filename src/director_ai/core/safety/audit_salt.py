# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Per-installation audit salt loader

"""Load a per-installation salt for audit-log fingerprints.

Fingerprints in audit logs hash API keys with this salt so that leaked
logs cannot be directly mapped back to keys. A static salt shared across
all Director-AI installations would let audit fingerprints be compared
across deployments. Set a unique salt for each deployment.

Resolution order:

1. ``DIRECTOR_AUDIT_SALT`` environment variable (utf-8 string).
2. ``DIRECTOR_AUDIT_SALT_FILE`` path pointing at a file whose contents
   are stripped and used as the salt.
3. A legacy default with a one-time warning — preserved so that existing
   audit logs remain comparable after the patch lands. Set one of the
   variables above to silence the warning and rotate the salt.

In **strict mode** (``strict=True`` or ``DIRECTOR_AUDIT_SALT_STRICT`` truthy) the
legacy default is refused outright: with no per-installation salt configured,
:func:`get_audit_salt` raises instead of returning the shared constant. The
server enforces this whenever ``production_mode`` is on, so a production
deployment cannot silently share one salt across tenants/installations.
"""

from __future__ import annotations

import logging
import os
import pathlib
import threading

logger = logging.getLogger("DirectorAI.AuditSalt")

_LEGACY_DEFAULT = b"director-ai-audit-v1"
_ENV_VAR = "DIRECTOR_AUDIT_SALT"
_ENV_FILE = "DIRECTOR_AUDIT_SALT_FILE"
_ENV_STRICT = "DIRECTOR_AUDIT_SALT_STRICT"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _strict_from_env() -> bool:
    return os.environ.get(_ENV_STRICT, "").strip().lower() in _TRUTHY


_warn_lock = threading.Lock()
_warned = False


def _warn_legacy_once() -> None:
    global _warned
    with _warn_lock:
        if _warned:
            return
        _warned = True
    logger.warning(
        "Using legacy default audit salt. Set %s or %s to a "
        "per-installation secret to mitigate rainbow-table attacks on "
        "leaked audit logs.",
        _ENV_VAR,
        _ENV_FILE,
    )


def reset_warning_for_tests() -> None:
    """Test hook — re-arm the one-shot legacy warning."""
    global _warned
    with _warn_lock:
        _warned = False


def get_audit_salt(*, strict: bool = False) -> bytes:
    """Return the audit-log salt for this installation.

    Returns a non-empty bytes value so call sites never need to branch on
    absence. When ``strict`` (or ``DIRECTOR_AUDIT_SALT_STRICT`` is truthy) and no
    per-installation salt is configured, raises :class:`RuntimeError` instead of
    returning the shared legacy default — used to fail a production deployment
    fast rather than silently weaken tenant isolation.
    """
    env_value = os.environ.get(_ENV_VAR)
    if env_value:
        return env_value.encode("utf-8")
    env_file = os.environ.get(_ENV_FILE)
    if env_file:
        path = pathlib.Path(env_file)
        try:
            content = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(
                f"{_ENV_FILE}={env_file!r} cannot be read: {exc}"
            ) from exc
        if not content:
            raise RuntimeError(f"{_ENV_FILE}={env_file!r} is empty")
        return content.encode("utf-8")
    if strict or _strict_from_env():
        raise RuntimeError(
            f"No per-installation audit salt configured. Set {_ENV_VAR} or "
            f"{_ENV_FILE}; the shared legacy default is refused in strict/"
            f"production mode (rainbow-table / cross-tenant correlation risk)."
        )
    _warn_legacy_once()
    return _LEGACY_DEFAULT


__all__ = ["get_audit_salt", "reset_warning_for_tests"]
