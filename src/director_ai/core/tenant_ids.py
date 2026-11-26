# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the shared tenant-id format and the key-to-tenant map
"""The tenant-id format, and the validated API-key-to-tenant map.

The server takes tenant ids from outside in two places: the ``X-Tenant-ID``
header, which the fine-tuning API checks, and the tenants bound to API keys in
``api_key_tenant_map``. Both use the one format defined here, so they cannot
drift apart. An empty tenant id is never accepted in the map: a key bound to
``""`` would reach every tenant of a multi-tenant store.
"""

from __future__ import annotations

import json
import re
from typing import TypeGuard

__all__ = ["TENANT_ID_RULE", "is_valid_tenant_id", "load_api_key_tenant_map"]

TENANT_ID_RULE = "1-128 chars: letters, numbers, dot, underscore, colon, dash"
"""The tenant-id format in words; the first character is a letter or number."""

_TENANT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def is_valid_tenant_id(value: object) -> TypeGuard[str]:
    """Return whether *value* is a string in the shared tenant-id format.

    Parameters
    ----------
    value : object
        The candidate tenant id.

    Returns
    -------
    bool
        True for a string of 1 to 128 letters, numbers, dots, underscores,
        colons and dashes that starts with a letter or number.
    """
    return isinstance(value, str) and _TENANT_ID_RE.fullmatch(value) is not None


class _Members(list[tuple[str, object]]):
    """The members of one JSON object, in order, with any repeated key kept."""


def load_api_key_tenant_map(raw: str) -> dict[str, str]:
    """Parse ``api_key_tenant_map`` and check every entry.

    Parameters
    ----------
    raw : str
        The configured JSON object mapping API keys to tenant ids.

    Returns
    -------
    dict[str, str]
        The map, every key non-blank and every tenant id in the shared format.

    Raises
    ------
    RuntimeError
        If the text is not a JSON object, or an entry has a blank key, a key
        with leading or trailing whitespace, a key that repeats an earlier one,
        or a tenant id outside the format. A repeated key would otherwise keep
        only its last tenant, silently. A padded key can never match: the REST
        server strips the key a request presents. The message names the
        entry's position and never its key, which is a secret.
    """
    try:
        parsed = json.loads(raw, object_pairs_hook=_Members)
    except json.JSONDecodeError:
        raise RuntimeError("api_key_tenant_map is not valid JSON") from None
    if not isinstance(parsed, _Members):
        raise RuntimeError(
            "api_key_tenant_map must be a JSON object mapping API keys to tenant ids"
        )
    entries: dict[str, str] = {}
    for position, (key, tenant) in enumerate(parsed):
        if not key.strip():
            raise RuntimeError(
                f"api_key_tenant_map entry {position}: the API key is blank"
            )
        if key != key.strip():
            raise RuntimeError(
                f"api_key_tenant_map entry {position}: the API key has leading or "
                "trailing whitespace, so no request can present it"
            )
        if key in entries:
            raise RuntimeError(
                f"api_key_tenant_map entry {position}: the API key repeats an "
                "earlier entry"
            )
        if not is_valid_tenant_id(tenant):
            raise RuntimeError(
                f"api_key_tenant_map entry {position}: the tenant id must be "
                f"{TENANT_ID_RULE}, starting with a letter or number"
            )
        entries[key] = tenant
    return entries
