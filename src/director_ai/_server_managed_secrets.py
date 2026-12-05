# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — worker-local credential resolution
"""Resolve private authentication inputs for one HTTP worker."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING

from .core.secrets import SecretsProvider, _build_backend_from_environment
from .core.tenant_ids import load_api_key_tenant_map

if TYPE_CHECKING:
    from .core.config import DirectorConfig

_CONFIG_NAMES = (
    "DIRECTOR_API_KEYS",
    "DIRECTOR_API_KEY_TENANT_MAP",
    "DIRECTOR_KNOWLEDGE_WRITE_HMAC_KEYS",
)
_PROVIDER_NAMES = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


class _WorkerCredentials:
    """Resolve managed values from one provider and one operator snapshot."""

    def __init__(
        self, environment: Mapping[str, str], provider: SecretsProvider
    ) -> None:
        self._environment = environment
        self._provider = provider

    def get(self, name: str) -> str | None:
        """Return the original operator value or privately resolve the name."""
        value = self._environment.get(name)
        if value:
            return value
        try:
            return self._provider.get(name) or None
        except Exception:
            failure = ValueError(f"Managed credential lookup failed for {name}")
        raise failure from None

    def polar_token(self) -> str:
        """Resolve the primary managed bearer before the old operator alias."""
        return (
            self.get("DIRECTOR_AI_POLAR_ACCESS_TOKEN") or ""
        ).strip() or self._environment.get("POLAR_ACCESS_TOKEN", "").strip()

    def build_config(self) -> DirectorConfig:
        """Build implicit HTTP config with checked, app-local authentication."""
        from .core.config import DirectorConfig

        values = dict(self._environment)
        for name in _CONFIG_NAMES:
            value = self.get(name)
            if value is not None:
                _check_config_credential(name, value)
                values[name] = value
        profile = values.get("DIRECTOR_PROFILE", "")
        if profile and profile != "default":
            return DirectorConfig._from_profile_input(
                profile, with_environment=True, values=values
            )
        return DirectorConfig(**DirectorConfig._environment_fields(values=values))

    def provider_keys(self, cfg: DirectorConfig) -> dict[str, str]:
        """Resolve each cloud credential needed by the worker's active consumers."""
        providers = {cfg.claim_decomposition_provider}
        if not cfg.llm_api_key:
            providers.add(cfg.llm_provider)
        if cfg.llm_judge_enabled or cfg._resolve_scorer_backend() == "hybrid":
            providers.add(cfg.llm_judge_provider)
        if cfg.reasoning_enabled:
            providers.add(cfg.reasoning_provider)
        keys = {}
        for provider, name in _PROVIDER_NAMES.items():
            if provider in providers and (value := self.get(name)):
                keys[provider] = value
        return keys


def _check_config_credential(name: str, value: str) -> None:
    """Validate structured inputs without retaining the raw parser exception."""
    if name == "DIRECTOR_API_KEY_TENANT_MAP" and value.strip():
        try:
            load_api_key_tenant_map(value)
        except RuntimeError:
            failure = ValueError(f"Invalid value for env var {name}")
        else:
            return
        raise failure from None
    if name == "DIRECTOR_API_KEYS" and value.lstrip().startswith("["):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            decoded = None
        if isinstance(decoded, list) and all(isinstance(key, str) for key in decoded):
            return
        raise ValueError(f"Invalid value for env var {name}") from None


def managed_backend_selected(environment: Mapping[str, str]) -> bool:
    """Return whether HTTP startup needs a provider beyond the environment."""
    return environment.get("DIRECTOR_SECRETS_BACKEND", "env").strip().lower() not in (
        "",
        "env",
    )


def worker_credentials() -> _WorkerCredentials | None:
    """Create a private provider for this app when a managed backend is selected."""
    environment = os.environ.copy()
    if not managed_backend_selected(environment):
        return None
    try:
        return _WorkerCredentials(
            environment,
            SecretsProvider(
                _build_backend_from_environment(environment, strict_azure=True)
            ),
        )
    except Exception:
        failure = ValueError("Unable to initialise DIRECTOR_SECRETS_BACKEND")
    raise failure from None
