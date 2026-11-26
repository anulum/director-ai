# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — passport lifetime, clock skew and key retirement tests
"""Witnesses for the limits a passport verifier enforces on its own.

HMAC passports can be minted by anyone who holds the key, so the lifetime a
passport claims is never the whole check. The verifier caps the lifetime,
refuses an ``issued_at`` in the future, refuses a passport that never expires
unless it was built to allow one, refuses non-finite timestamps, and refuses
every passport under a retired key. Production refuses non-expiring passports
outright.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from director_ai.core.agent_identity import (
    AgentPassport,
    AgentPassportRegistry,
    PassportSigner,
    PassportVerificationError,
)
from director_ai.core.guard_control import RiskEnvelope

KEY = b"k" * 32
DAY = 24 * 60 * 60.0
"""The signer's default lifetime and cap, 24 hours."""
START = 1_795_565_431.123


class _Clock:
    """A clock the test sets by hand."""

    def __init__(self, now: float = START) -> None:
        """Start the clock at ``now``."""
        self.now = now

    def __call__(self) -> float:
        """Return the current time."""
        return self.now


def _signer(clock: _Clock | None = None) -> PassportSigner:
    """Return a signer with every default, the 24-hour lifetime included."""
    return PassportSigner(active_key=KEY, active_key_id="k1", clock=clock or _Clock())


def _passport(*, issued_at: float, expires_at: float) -> AgentPassport:
    """Build an unsigned passport with the given times."""
    return AgentPassport(
        agent_id="tenant-a/worker/1",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
        issued_at=issued_at,
        expires_at=expires_at,
        key_id="k1",
    )


def test_a_zero_ttl_is_refused_by_default() -> None:
    """``ttl_seconds=0`` would never expire, so a default signer refuses it."""
    with pytest.raises(ValueError, match="never expires"):
        _signer().issue(agent_id="a1", role="agent", ttl_seconds=0.0)


def test_a_zero_default_ttl_is_refused_by_default() -> None:
    """A signer whose default lifetime is 0 needs the explicit opt-in."""
    with pytest.raises(ValueError, match="allow_non_expiring=True"):
        PassportSigner(active_key=KEY, active_key_id="k1", default_ttl_seconds=0.0)


def test_the_opt_in_issues_and_verifies_a_non_expiring_passport() -> None:
    """Outside production, ``allow_non_expiring`` permits a passport with no expiry."""
    clock = _Clock()
    signer = PassportSigner(
        active_key=KEY, active_key_id="k1", allow_non_expiring=True, clock=clock
    )
    passport = signer.issue(agent_id="a1", role="agent", ttl_seconds=0.0)
    clock.now = START + 10**9

    signer.verify(passport)
    assert passport.expires_at == 0.0


def test_production_refuses_the_opt_in() -> None:
    """Every production passport must expire."""
    with pytest.raises(ValueError, match="production_mode refuses allow_non_expiring"):
        PassportSigner(
            active_key=KEY,
            active_key_id="k1",
            allow_non_expiring=True,
            production_mode=True,
        )


def test_production_without_the_opt_in_issues_expiring_passports() -> None:
    """``production_mode`` alone changes nothing for an expiring passport."""
    signer = PassportSigner(
        active_key=KEY, active_key_id="k1", production_mode=True, clock=_Clock()
    )
    passport = signer.issue(agent_id="a1", role="agent")

    signer.verify(passport)
    assert passport.expires_at == START + DAY


def test_a_minted_non_expiring_passport_is_refused() -> None:
    """Another key holder may mint a passport with no expiry; the verifier refuses it."""
    clock = _Clock()
    minter = PassportSigner(
        active_key=KEY, active_key_id="k1", allow_non_expiring=True, clock=clock
    )
    passport = minter.issue(agent_id="a1", role="agent", ttl_seconds=0.0)

    with pytest.raises(PassportVerificationError, match="never expires"):
        _signer(clock).verify(passport)


def test_a_lifetime_over_the_cap_is_refused_despite_a_valid_tag() -> None:
    """A key holder may sign a hundred-year passport; only the verifier can cap it."""
    clock = _Clock()
    century = 100 * 365 * DAY
    minter = PassportSigner(
        active_key=KEY,
        active_key_id="k1",
        default_ttl_seconds=century,
        clock=clock,
    )
    passport = minter.issue(agent_id="a1", role="agent")

    minter.verify(passport)
    with pytest.raises(PassportVerificationError, match="max_lifetime_seconds"):
        _signer(clock).verify(passport)


def test_a_lifetime_equal_to_the_cap_is_accepted() -> None:
    """The cap is inclusive, at a realistic timestamp where floats round."""
    clock = _Clock()
    signer = _signer(clock)
    passport = signer.issue(agent_id="a1", role="agent", ttl_seconds=DAY)

    signer.verify(passport)
    assert passport.expires_at == START + DAY


def test_issue_refuses_a_ttl_over_the_cap() -> None:
    """A signer never issues a passport that it would refuse."""
    with pytest.raises(ValueError, match="exceeds max_lifetime_seconds"):
        _signer().issue(agent_id="a1", role="agent", ttl_seconds=DAY + 1.0)


def test_a_default_ttl_over_the_cap_is_refused() -> None:
    """A default lifetime longer than the cap would issue refused passports."""
    with pytest.raises(ValueError, match="would issue passports that it refuses"):
        PassportSigner(
            active_key=KEY,
            active_key_id="k1",
            default_ttl_seconds=2 * DAY,
            max_lifetime_seconds=DAY,
        )


def test_the_cap_defaults_to_the_default_ttl() -> None:
    """Without ``max_lifetime_seconds`` the cap is ``default_ttl_seconds``."""
    signer = PassportSigner(
        active_key=KEY, active_key_id="k1", default_ttl_seconds=3600.0
    )

    signer.issue(agent_id="a1", role="agent", ttl_seconds=3600.0)
    with pytest.raises(ValueError, match="max_lifetime_seconds"):
        signer.issue(agent_id="a1", role="agent", ttl_seconds=3601.0)


def test_the_cap_is_a_day_when_the_default_never_expires() -> None:
    """A signer whose default is 0 still caps expiring passports at 24 hours."""
    signer = PassportSigner(
        active_key=KEY,
        active_key_id="k1",
        default_ttl_seconds=0.0,
        allow_non_expiring=True,
    )

    signer.issue(agent_id="a1", role="agent", ttl_seconds=DAY)
    with pytest.raises(ValueError, match="max_lifetime_seconds"):
        signer.issue(agent_id="a1", role="agent", ttl_seconds=DAY + 1)


@pytest.mark.parametrize(
    ("ahead", "accepted"),
    [(30.0, True), (60.0, True), (61.0, False), (DAY, False)],
    ids=["within the skew", "at the skew", "past the skew", "a day ahead"],
)
def test_an_issue_time_in_the_future_is_refused(ahead: float, accepted: bool) -> None:
    """``issued_at`` may lead the verifier's clock by at most 60 s by default."""
    minter = _signer(_Clock(START + ahead))
    passport = minter.issue(agent_id="a1", role="agent", ttl_seconds=60.0)
    verifier = _signer(_Clock(START))

    if accepted:
        verifier.verify(passport)
    else:
        with pytest.raises(PassportVerificationError, match="after this verifier"):
            verifier.verify(passport)


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (
            lambda: PassportSigner(
                active_key=KEY, active_key_id="k1", max_lifetime_seconds=0.0
            ),
            "max_lifetime_seconds must be finite and positive",
        ),
        (
            lambda: PassportSigner(
                active_key=KEY, active_key_id="k1", max_lifetime_seconds=math.inf
            ),
            "max_lifetime_seconds must be finite and positive",
        ),
        (
            lambda: PassportSigner(
                active_key=KEY, active_key_id="k1", max_lifetime_seconds=math.nan
            ),
            "max_lifetime_seconds must be finite and positive",
        ),
        (
            lambda: PassportSigner(
                active_key=KEY, active_key_id="k1", default_ttl_seconds=math.nan
            ),
            "default_ttl_seconds must be finite",
        ),
        (
            lambda: PassportSigner(
                active_key=KEY, active_key_id="k1", default_ttl_seconds=math.inf
            ),
            "default_ttl_seconds must be finite",
        ),
        (
            lambda: PassportSigner(
                active_key=KEY, active_key_id="k1", clock_skew_seconds=-1.0
            ),
            "clock_skew_seconds must be finite and non-negative",
        ),
        (
            lambda: PassportSigner(
                active_key=KEY, active_key_id="k1", clock_skew_seconds=math.nan
            ),
            "clock_skew_seconds must be finite and non-negative",
        ),
    ],
    ids=[
        "zero cap",
        "infinite cap",
        "NaN cap",
        "NaN default",
        "infinite default",
        "negative skew",
        "NaN skew",
    ],
)
def test_bad_limits_are_refused(build: Callable[[], object], message: str) -> None:
    """Every limit must be a finite number in its range."""
    with pytest.raises(ValueError, match=message):
        build()


@pytest.mark.parametrize("ttl", [math.nan, math.inf], ids=["NaN", "infinite"])
def test_a_non_finite_ttl_is_refused(ttl: float) -> None:
    """``ttl_seconds`` must be finite."""
    with pytest.raises(ValueError, match="ttl_seconds must be finite"):
        _signer().issue(agent_id="a1", role="agent", ttl_seconds=ttl)


@pytest.mark.parametrize(
    ("issued_at", "expires_at", "field"),
    [
        (math.nan, START, "issued_at"),
        (math.inf, START, "issued_at"),
        (START, math.nan, "expires_at"),
        (START, math.inf, "expires_at"),
    ],
    ids=["NaN issue", "infinite issue", "NaN expiry", "infinite expiry"],
)
def test_non_finite_timestamps_are_refused(
    issued_at: float, expires_at: float, field: str
) -> None:
    """A NaN expiry would never compare as expired, so no passport may carry one."""
    with pytest.raises(ValueError, match=f"{field} must be finite"):
        _passport(issued_at=issued_at, expires_at=expires_at)


def test_a_retired_key_is_refused() -> None:
    """After rotation the old key verifies until it is retired, then never again."""
    signer = _signer()
    old = signer.issue(agent_id="a1", role="agent")
    signer.rotate(new_active_key=b"j" * 32, new_active_key_id="k2")
    signer.verify(old)

    signer.retire("k1")

    with pytest.raises(PassportVerificationError, match="'k1' was retired"):
        signer.verify(old)
    signer.verify(signer.issue(agent_id="a2", role="agent"))


def test_the_active_key_cannot_be_retired() -> None:
    """Retiring the signing key would leave the signer unable to verify itself."""
    with pytest.raises(ValueError, match="is the active key"):
        _signer().retire("k1")


def test_an_unknown_key_cannot_be_retired() -> None:
    """Retiring a key id the signer does not hold is an error, not a no-op."""
    with pytest.raises(ValueError, match="no inactive key has id 'ghost'"):
        _signer().retire("ghost")


def test_a_retired_key_id_cannot_become_active_again() -> None:
    """Reusing a retired id would make its old passports look current."""
    signer = _signer()
    signer.rotate(new_active_key=b"j" * 32, new_active_key_id="k2")
    signer.retire("k1")

    with pytest.raises(ValueError, match="was retired and cannot be reused"):
        signer.rotate(new_active_key=b"m" * 32, new_active_key_id="k1")


def test_the_registry_blocks_a_passport_under_a_retired_key() -> None:
    """The registry retires through its signer and blocks the old passport."""
    registry = AgentPassportRegistry(signer=_signer())
    passport = registry.issue_passport(
        agent_id="tenant-a/worker/1",
        role="worker",
        tenant_id="tenant-a",
        capabilities=("tool:search",),
    )
    registry.rotate_signer(new_active_key=b"j" * 32, new_active_key_id="k2")
    registry.retire_signer_key("k1")

    verdict = registry.evaluate_action(
        passport=passport,
        required_capability="tool:search",
        risk_envelope=RiskEnvelope(
            action_category="tool",
            reversibility="reversible",
            domain="regulated",
            calibrated_threshold=0.5,
            no_go_threshold=0.85,
        ),
        event_ref="event://tool-call-1",
    )

    assert not verdict.accepted
    assert verdict.reason == "passport_invalid"
    assert "retired" in verdict.detail


def test_the_empty_tenant_is_documented_as_the_default_namespace() -> None:
    """An empty tenant is the default namespace, never cross-tenant authority."""
    doc = " ".join((AgentPassport.__doc__ or "").split())

    assert "cross-tenant" not in doc
    assert "Empty is the default namespace" in doc
