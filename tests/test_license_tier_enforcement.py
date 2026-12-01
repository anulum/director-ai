# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — License Tier Enforcement Tests
"""Test runtime licence-tier enforcement."""

from __future__ import annotations

import pytest

from director_ai.core.license import (
    LicenseError,
    LicenseInfo,
    enforce_capability_tier,
    require_tier,
    tier_enforcement_enabled,
    tier_rank,
)
from director_ai.guard import ProductionGuard

_ENV = "DIRECTOR_ENFORCE_LICENSE_TIER"


def _license(tier: str, *, valid: bool = True) -> LicenseInfo:
    return LicenseInfo(tier=tier, valid=valid)


class TestTierRank:
    """Order licence tiers for minimum-tier comparisons."""

    @pytest.mark.parametrize(
        ("tier", "expected"),
        [("community", 0), ("indie", 1), ("trial", 2), ("pro", 2), ("enterprise", 3)],
    )
    def test_known_tiers_rank_in_order(self, tier: str, expected: int) -> None:
        """Return the expected rank for each supported tier."""
        assert tier_rank(tier) == expected

    def test_unknown_tier_ranks_as_community(self) -> None:
        """Use Community rank when the tier is unknown."""
        assert tier_rank("platinum") == 0

    def test_rank_is_case_insensitive(self) -> None:
        """Resolve rank independently of letter case."""
        assert tier_rank("PRO") == tier_rank("pro")


class TestRequireTier:
    """Compare an active licence against a minimum tier."""

    def test_higher_tier_satisfies_lower_minimum(self) -> None:
        """Accept a licence above the minimum tier."""
        require_tier(_license("enterprise"), "pro")

    def test_equal_tier_passes(self) -> None:
        """Accept a licence exactly at the minimum tier."""
        require_tier(_license("pro"), "pro")

    def test_below_minimum_raises_naming_required_and_active_tiers(self) -> None:
        """Name the active and required tiers when refusing access."""
        with pytest.raises(LicenseError, match="pro") as exc:
            require_tier(_license("indie"), "pro", capability="sector_policy")
        message = str(exc.value)
        assert "indie" in message
        assert "sector_policy" in message

    def test_community_minimum_always_passes(self) -> None:
        """Permit access when the minimum tier is Community."""
        require_tier(_license("community", valid=False), "community")

    def test_invalid_license_is_treated_as_community(self) -> None:
        """Treat invalid licence metadata as Community in tier comparisons."""
        with pytest.raises(LicenseError):
            require_tier(_license("enterprise", valid=False), "pro")

    def test_trial_satisfies_pro_but_not_enterprise(self) -> None:
        """Allow a Trial licence to satisfy Pro and refuse Enterprise."""
        require_tier(_license("trial"), "pro")
        with pytest.raises(LicenseError):
            require_tier(_license("trial"), "enterprise")


class TestEnforcementToggle:
    """Read the enforcement flag from the environment."""

    @pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on"])
    def test_truthy_values_enable(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        """Enable enforcement for recognised truthy settings."""
        monkeypatch.setenv(_ENV, value)
        assert tier_enforcement_enabled() is True

    @pytest.mark.parametrize("value", ["", "0", "false", "no", "off"])
    def test_falsy_values_disable(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        """Disable enforcement for recognised false-valued settings."""
        monkeypatch.setenv(_ENV, value)
        assert tier_enforcement_enabled() is False

    def test_absent_env_disables(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Leave enforcement disabled when the setting is absent."""
        monkeypatch.delenv(_ENV, raising=False)
        assert tier_enforcement_enabled() is False


class TestEnforceCapabilityTier:
    """Apply the configured tier rule to a gated capability."""

    def test_noop_when_disabled_does_not_load_license(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Avoid loading licence data when enforcement is disabled."""
        monkeypatch.delenv(_ENV, raising=False)

        def _boom() -> LicenseInfo:
            raise AssertionError("load_license must not run when enforcement is off")

        monkeypatch.setattr("director_ai.core.license.load_license", _boom)
        enforce_capability_tier("sector_policy")

    def test_raises_when_enabled_and_license_insufficient(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refuse the capability when enforcement is on and the tier is too low."""
        monkeypatch.setenv(_ENV, "1")
        monkeypatch.setattr(
            "director_ai.core.license.load_license", lambda: _license("community")
        )
        with pytest.raises(LicenseError, match="sector_policy"):
            enforce_capability_tier("sector_policy")

    def test_passes_when_enabled_and_license_sufficient(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Permit the capability when enforcement is on and the tier qualifies."""
        monkeypatch.setenv(_ENV, "1")
        monkeypatch.setattr(
            "director_ai.core.license.load_license", lambda: _license("enterprise")
        )
        enforce_capability_tier("sector_policy")

    def test_custom_minimum_is_honoured(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Use the caller's minimum tier for the capability decision."""
        monkeypatch.setenv(_ENV, "1")
        monkeypatch.setattr(
            "director_ai.core.license.load_license", lambda: _license("pro")
        )
        with pytest.raises(LicenseError, match="enterprise"):
            enforce_capability_tier(
                "future_enterprise_capability", minimum="enterprise"
            )

    def test_federated_dp_is_gated_at_pro(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Require the Pro tier for federated differential privacy."""
        monkeypatch.setenv(_ENV, "1")
        monkeypatch.setattr(
            "director_ai.core.license.load_license", lambda: _license("pro")
        )
        enforce_capability_tier("federated_dp")

        monkeypatch.setattr(
            "director_ai.core.license.load_license", lambda: _license("community")
        )
        with pytest.raises(LicenseError, match="federated_dp"):
            enforce_capability_tier("federated_dp")


def _gate_raises(capability: str, *, minimum: str = "pro") -> None:
    """enforce_capability_tier stand-in that always gates the given capability."""
    raise LicenseError(f"gated: {capability}")


class TestGuardTierWiring:
    """Check the licence requirement at production guard entry points."""

    def test_repair_stream_gates_on_tier(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Apply the capability's tier rule when starting stream repair."""
        guard = ProductionGuard()
        monkeypatch.setattr(
            "director_ai._guard_defence.enforce_capability_tier", _gate_raises
        )
        with pytest.raises(LicenseError, match="repair_stream"):
            guard.repair_stream("prompt", "response")

    def test_sector_policy_gates_on_tier(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Apply the capability's tier rule when evaluating sector policy."""
        guard = ProductionGuard()
        monkeypatch.setattr("director_ai.guard.enforce_capability_tier", _gate_raises)
        with pytest.raises(LicenseError, match="sector_policy"):
            guard._evaluate_sector_policy(
                sector_policy="banking",
                prompt="p",
                response="r",
                evidence_refs=[],
                numeric_evidence_refs=[],
                policy_refs=[],
                jurisdiction="",
                product_line="",
                human_review_acknowledged=False,
            )
