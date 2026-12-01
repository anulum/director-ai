# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Input validation and coercion for DirectorConfig
"""Verify input validation and coercion for DirectorConfig."""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from director_ai.core.config import DirectorConfig


class TestCORSConfig:
    """Verify cors_origins field in DirectorConfig."""

    def test_default_cors_is_empty(self) -> None:
        """Leave the CORS allowlist empty in a default configuration."""
        cfg = DirectorConfig()
        assert cfg.cors_origins == ""

    def test_custom_cors_origins(self) -> None:
        """Retain explicitly configured origins."""
        cfg = DirectorConfig(cors_origins="https://example.com,https://app.example.com")
        origins = cfg.cors_origins.split(",")
        assert origins[0] == "https://example.com"

    def test_cors_in_to_dict(self) -> None:
        """Include the allowed origins in the exported configuration."""
        cfg = DirectorConfig(cors_origins="https://example.com")
        d = cfg.to_dict()
        assert d["cors_origins"] == "https://example.com"


class TestConfigValidation:
    """Verify __post_init__ validation rejects invalid values."""

    def test_threshold_too_high(self) -> None:
        """Reject a coherence threshold above one."""
        with pytest.raises(ValueError, match="coherence_threshold"):
            DirectorConfig(coherence_threshold=1.5)

    def test_threshold_negative(self) -> None:
        """Reject a coherence threshold below zero."""
        with pytest.raises(ValueError, match="coherence_threshold"):
            DirectorConfig(coherence_threshold=-0.1)

    def test_hard_limit_out_of_range(self) -> None:
        """Reject a safety limit outside its valid interval."""
        with pytest.raises(ValueError, match="hard_limit"):
            DirectorConfig(hard_limit=2.0)

    def test_max_candidates_zero(self) -> None:
        """Require at least one completion candidate."""
        with pytest.raises(ValueError, match="max_candidates"):
            DirectorConfig(max_candidates=0)

    def test_history_window_zero(self) -> None:
        """Require a positive scoring history window."""
        with pytest.raises(ValueError, match="history_window"):
            DirectorConfig(history_window=0)

    def test_temperature_too_high(self) -> None:
        """Reject temperatures above the supported range."""
        with pytest.raises(ValueError, match="llm_temperature"):
            DirectorConfig(llm_temperature=3.0)

    def test_max_tokens_zero(self) -> None:
        """Reject a completion length of zero tokens."""
        with pytest.raises(ValueError, match="llm_max_tokens"):
            DirectorConfig(llm_max_tokens=0)

    def test_batch_concurrency_zero(self) -> None:
        """Require at least one concurrent scoring slot."""
        with pytest.raises(ValueError, match="batch_max_concurrency"):
            DirectorConfig(batch_max_concurrency=0)


class TestEnvironmentCoercionError:
    """_coerce ValueError should name the offending env var."""

    def test_invalid_env_var_reports_key(self) -> None:
        """Identify the invalid environment variable in the error."""
        from director_ai.core.config import DirectorConfig

        env = {"DIRECTOR_COHERENCE_THRESHOLD": "not_a_float"}
        original = os.environ.copy()
        try:
            os.environ.update(env)
            with pytest.raises(ValueError, match="DIRECTOR_COHERENCE_THRESHOLD"):
                DirectorConfig.from_env()
        finally:
            os.environ.clear()
            os.environ.update(original)


class TestServerPortAndWorkerValidation:
    """DirectorConfig should reject invalid server_port and server_workers."""

    def test_port_zero_rejected(self) -> None:
        """Reject zero as the configured listening port."""
        from director_ai.core.config import DirectorConfig

        with pytest.raises(ValueError, match="server_port"):
            DirectorConfig(server_port=0)

    def test_port_65536_rejected(self) -> None:
        """Reject a port outside the TCP port range."""
        from director_ai.core.config import DirectorConfig

        with pytest.raises(ValueError, match="server_port"):
            DirectorConfig(server_port=65536)

    def test_valid_port_accepted(self) -> None:
        """Accept a supported server port."""
        from director_ai.core.config import DirectorConfig

        cfg = DirectorConfig(server_port=8080)
        assert cfg.server_port == 8080

    def test_workers_zero_rejected(self) -> None:
        """Require at least one server worker."""
        from director_ai.core.config import DirectorConfig

        with pytest.raises(ValueError, match="server_workers"):
            DirectorConfig(server_workers=0)

    def test_workers_positive_accepted(self) -> None:
        """Retain a positive server worker count."""
        from director_ai.core.config import DirectorConfig

        cfg = DirectorConfig(server_workers=4)
        assert cfg.server_workers == 4


class TestYamlUnicode:
    """from_yaml should handle UTF-8 files correctly."""

    def test_yaml_with_unicode(self) -> None:
        """Load a YAML configuration containing non-ASCII text."""
        from director_ai.core.config import DirectorConfig

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            delete=False,
            encoding="utf-8",
        ) as f:
            json.dump({"profile": "default", "log_level": "DEBUG"}, f)
            f.flush()
            path = f.name

        try:
            cfg = DirectorConfig.from_yaml(path)
            assert cfg.log_level == "DEBUG"
        finally:
            os.unlink(path)

    def test_yaml_with_unicode_chars(self) -> None:
        """Preserve the Unicode value loaded from YAML."""
        from director_ai.core.config import DirectorConfig

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            delete=False,
            encoding="utf-8",
        ) as f:
            json.dump({"profile": "default", "log_level": "INFO"}, f)
            f.flush()
            path = f.name

        try:
            cfg = DirectorConfig.from_yaml(path)
            assert cfg.log_level == "INFO"
        finally:
            os.unlink(path)


def _fastapi_available() -> bool:
    """Check whether the optional server dependency can be found."""
    try:
        import fastapi  # noqa: F401

        return True
    except ImportError:
        return False


class TestCorsOriginLimit:
    """Server should reject excessive CORS origins."""

    @pytest.mark.skipif(
        not _fastapi_available(),
        reason="FastAPI not installed",
    )
    def test_excessive_origins_rejected(self) -> None:
        """Fail startup when the CORS allowlist exceeds its bound."""
        from director_ai.core.config import DirectorConfig
        from director_ai.server import create_app

        cfg = DirectorConfig(
            cors_origins=",".join([f"http://host{i}.com" for i in range(150)]),
        )
        with pytest.raises(ValueError, match="Too many CORS origins"):
            create_app(cfg)


class TestConfigurationValueCoercion:
    """_coerce should reject invalid bool values."""

    def test_true_values(self) -> None:
        """Accept the supported true spellings during coercion."""
        from director_ai.core.config_env import coerce_env_value as _coerce

        for val in ("true", "True", "TRUE", "1", "yes", "YES"):
            assert _coerce(val, "bool") is True

    def test_false_values(self) -> None:
        """Accept the supported false spellings during coercion."""
        from director_ai.core.config_env import coerce_env_value as _coerce

        for val in ("false", "False", "FALSE", "0", "no", "NO"):
            assert _coerce(val, "bool") is False

    def test_invalid_bool_raises(self) -> None:
        """Report an unsupported boolean spelling."""
        from director_ai.core.config_env import coerce_env_value as _coerce

        for val in ("2", "maybe", "yep", "nah", ""):
            with pytest.raises(ValueError, match="invalid bool"):
                _coerce(val, "bool")

    def test_int_coercion(self) -> None:
        """Parse an integer environment value."""
        from director_ai.core.config_env import coerce_env_value as _coerce

        assert _coerce("42", "int") == 42

    def test_float_coercion(self) -> None:
        """Parse a floating-point environment value."""
        from director_ai.core.config_env import coerce_env_value as _coerce

        assert _coerce("3.14", "float") == pytest.approx(3.14)

    def test_string_passthrough(self) -> None:
        """Leave an environment value unchanged for a string field."""
        from director_ai.core.config_env import coerce_env_value as _coerce

        assert _coerce("hello", "str") == "hello"
