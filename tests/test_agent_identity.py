# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — agent identity + provenance tests

"""Tests of agent identity: passports, behaviour and the audit chain.

Covers AgentPassport validation; PassportSigner issue, verify, key rotation,
constant-time comparison and expiry handling; BehavioralFingerprint Welford
updates and z-score semantics; IdentityMonitor anomaly detection under drift
and steady state; AuditChain append and tamper detection across every mutable
field, plus concurrent-append correctness. Lifetimes, clock skew and key
retirement have their own witnesses in ``tests/test_passport_lifetime.py``.
"""

from __future__ import annotations

import dataclasses
import threading

import pytest

from director_ai.core.agent_identity import (
    AgentPassport,
    AuditChain,
    AuditEntry,
    BehavioralFingerprint,
    BehaviorObservation,
    IdentityMonitor,
    PassportSigner,
    PassportVerificationError,
)

# --- AgentPassport --------------------------------------------------


class TestAgentPassport:
    """Field validation and the canonical bytes of a passport."""

    def _mk(
        self,
        *,
        agent_id: str = "t/agent/1",
        role: str = "agent",
        tenant_id: str = "t",
        capabilities: tuple[str, ...] = ("read",),
        issued_at: float = 100.0,
        expires_at: float = 200.0,
        key_id: str = "k1",
    ) -> AgentPassport:
        return AgentPassport(
            agent_id=agent_id,
            role=role,
            tenant_id=tenant_id,
            capabilities=capabilities,
            issued_at=issued_at,
            expires_at=expires_at,
            key_id=key_id,
        )

    def test_valid_passport(self) -> None:
        """A valid passport starts unsigned."""
        p = self._mk()
        assert p.signature == ""

    def test_canonical_is_deterministic(self) -> None:
        """Equal passports give equal canonical bytes."""
        a = self._mk()
        b = self._mk()
        assert a.canonical() == b.canonical()

    def test_canonical_excludes_signature(self) -> None:
        """The signature is not part of the signed bytes."""
        base = self._mk()
        signed = dataclasses.replace(base, signature="abcd")
        assert base.canonical() == signed.canonical()

    def test_empty_agent_id_rejected(self) -> None:
        """An empty agent id is refused."""
        with pytest.raises(ValueError, match="agent_id"):
            self._mk(agent_id="")

    def test_empty_role_rejected(self) -> None:
        """An empty role is refused."""
        with pytest.raises(ValueError, match="role"):
            self._mk(role="")

    def test_empty_key_id_rejected(self) -> None:
        """An empty key id is refused."""
        with pytest.raises(ValueError, match="key_id"):
            self._mk(key_id="")

    def test_negative_issued_at_rejected(self) -> None:
        """A negative issue time is refused."""
        with pytest.raises(ValueError, match="issued_at"):
            self._mk(issued_at=-1.0)

    def test_negative_expires_at_rejected(self) -> None:
        """A negative expiry is refused."""
        with pytest.raises(ValueError, match="expires_at"):
            self._mk(expires_at=-1.0)

    def test_expiry_before_issue_rejected(self) -> None:
        """An expiry before the issue time is refused."""
        with pytest.raises(ValueError, match="expires_at"):
            self._mk(issued_at=200.0, expires_at=100.0)


# --- PassportSigner -----------------------------------------------


class _FakeClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class TestPassportSigner:
    """Issuing, verifying and rotating signed passports."""

    def _signer(self, clock: _FakeClock | None = None) -> PassportSigner:
        return PassportSigner(
            active_key=b"k" * 32,
            active_key_id="k1",
            default_ttl_seconds=3600.0,
            clock=clock or _FakeClock(),
        )

    def test_issue_and_verify(self) -> None:
        """A freshly issued passport verifies."""
        signer = self._signer()
        passport = signer.issue(agent_id="a1", role="agent", tenant_id="t")
        signer.verify(passport)

    def test_invalid_signature_rejected(self) -> None:
        """A field changed after signing breaks the signature."""
        signer = self._signer()
        passport = signer.issue(agent_id="a1", role="agent")
        tampered = dataclasses.replace(passport, role="admin")
        with pytest.raises(PassportVerificationError, match="signature"):
            signer.verify(tampered)

    def test_is_valid_wrapper(self) -> None:
        """``is_valid`` mirrors ``verify`` as a boolean."""
        signer = self._signer()
        passport = signer.issue(agent_id="a1", role="agent")
        assert signer.is_valid(passport)
        tampered = dataclasses.replace(passport, agent_id="a2")
        assert not signer.is_valid(tampered)

    def test_expired_passport(self) -> None:
        """A passport past its expiry is refused."""
        clock = _FakeClock(start=1_000.0)
        signer = self._signer(clock)
        passport = signer.issue(agent_id="a1", role="agent", ttl_seconds=10.0)
        clock.now = 2_000.0  # past expiry
        with pytest.raises(PassportVerificationError, match="expired"):
            signer.verify(passport)

    def test_no_expiry_when_ttl_zero_and_allowed(self) -> None:
        """With ``allow_non_expiring``, ``ttl_seconds=0`` never expires."""
        clock = _FakeClock(start=0.0)
        signer = PassportSigner(
            active_key=b"k" * 32,
            active_key_id="k1",
            default_ttl_seconds=3600.0,
            allow_non_expiring=True,
            clock=clock,
        )
        passport = signer.issue(agent_id="a1", role="agent", ttl_seconds=0.0)
        clock.now = 10**9
        signer.verify(passport)

    def test_short_key_rejected(self) -> None:
        """A signing key shorter than 32 bytes is refused."""
        with pytest.raises(ValueError, match="active_key"):
            PassportSigner(active_key=b"short", active_key_id="k1")

    def test_empty_key_id_rejected(self) -> None:
        """An empty key id is refused."""
        with pytest.raises(ValueError, match="active_key_id"):
            PassportSigner(active_key=b"k" * 32, active_key_id="")

    def test_negative_ttl_rejected(self) -> None:
        """A negative default lifetime is refused."""
        with pytest.raises(ValueError, match="default_ttl"):
            PassportSigner(
                active_key=b"k" * 32, active_key_id="k1", default_ttl_seconds=-1.0
            )

    def test_issue_ttl_validation(self) -> None:
        """A negative ``ttl_seconds`` is refused at issue."""
        signer = self._signer()
        with pytest.raises(ValueError, match="ttl_seconds"):
            signer.issue(agent_id="a1", role="agent", ttl_seconds=-1.0)

    def test_rotation_preserves_old_passports(self) -> None:
        """After rotation old passports verify and new ones use the new key."""
        clock = _FakeClock()
        signer = self._signer(clock)
        old_passport = signer.issue(agent_id="a1", role="agent")
        signer.rotate(new_active_key=b"j" * 32, new_active_key_id="k2")
        assert signer.active_key_id == "k2"
        # Old passport still verifies under the rotated-out key.
        signer.verify(old_passport)
        # New issues use the new key id.
        new_passport = signer.issue(agent_id="a2", role="agent")
        assert new_passport.key_id == "k2"

    def test_rotate_validates_new_key(self) -> None:
        """Rotation refuses a short key and an empty key id."""
        signer = self._signer()
        with pytest.raises(ValueError, match="new_active_key"):
            signer.rotate(new_active_key=b"short", new_active_key_id="k2")
        with pytest.raises(ValueError, match="new_active_key_id"):
            signer.rotate(new_active_key=b"j" * 32, new_active_key_id="")

    def test_unknown_key_id_rejected(self) -> None:
        """A passport under a key id the signer lacks is refused."""
        signer = self._signer()
        passport = signer.issue(agent_id="a1", role="agent")
        bogus = dataclasses.replace(passport, key_id="ghost")
        with pytest.raises(PassportVerificationError, match="unknown key"):
            signer.verify(bogus)

    def test_empty_signature_rejected(self) -> None:
        """An unsigned passport is refused."""
        signer = self._signer()
        passport = signer.issue(agent_id="a1", role="agent")
        stripped = dataclasses.replace(passport, signature="")
        with pytest.raises(PassportVerificationError, match="no signature"):
            signer.verify(stripped)

    def test_capabilities_sorted_for_canonical(self) -> None:
        """Capabilities are sorted so the canonical bytes are stable."""
        signer = self._signer()
        passport = signer.issue(
            agent_id="a1", role="agent", capabilities=("z", "a", "m")
        )
        assert passport.capabilities == ("a", "m", "z")


# --- BehavioralFingerprint -----------------------------------------


class TestBehavioralFingerprint:
    """Running statistics and z-scores of observed behaviour."""

    def test_update_accumulates_mean(self) -> None:
        """The mean tracks every observation."""
        fp = BehavioralFingerprint(min_samples=4)
        for value in [10.0, 20.0, 30.0, 40.0]:
            fp.update(BehaviorObservation(features={"len": value}))
        assert fp.mean("len") == pytest.approx(25.0)

    def test_variance_is_welford(self) -> None:
        """The standard deviation is the population one from Welford updates."""
        fp = BehavioralFingerprint(min_samples=2)
        for value in [1.0, 2.0, 3.0, 4.0, 5.0]:
            fp.update(BehaviorObservation(features={"x": value}))
        # Population variance of 1..5 = 2.0.
        assert fp.stddev("x") == pytest.approx(2.0**0.5)

    def test_z_score_waits_for_min_samples(self) -> None:
        """Below ``min_samples`` the z-score stays 0."""
        fp = BehavioralFingerprint(min_samples=5)
        fp.update(BehaviorObservation(features={"x": 1.0}))
        assert fp.z_score("x", 100.0) == 0.0

    def test_z_score_zero_variance(self) -> None:
        """A constant feature has a z-score of 0, not a division by zero."""
        fp = BehavioralFingerprint(min_samples=2)
        for _ in range(5):
            fp.update(BehaviorObservation(features={"x": 1.0}))
        assert fp.z_score("x", 1.0) == 0.0

    def test_z_score_under_drift(self) -> None:
        """A value far from the baseline has a large z-score."""
        fp = BehavioralFingerprint(min_samples=4)
        for value in [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]:
            fp.update(BehaviorObservation(features={"x": value}))
        # The mean ≈ 0.5, stddev small — a value at 10 is many sigma away.
        assert fp.z_score("x", 10.0) > 5.0

    def test_unknown_feature(self) -> None:
        """Statistics of an unseen feature raise ``KeyError``."""
        fp = BehavioralFingerprint()
        with pytest.raises(KeyError):
            fp.mean("nope")
        with pytest.raises(KeyError):
            fp.stddev("nope")

    def test_sample_count(self) -> None:
        """Sample counts are kept per feature and overall."""
        fp = BehavioralFingerprint()
        for _ in range(3):
            fp.update(BehaviorObservation(features={"x": 1.0, "y": 2.0}))
        assert fp.sample_count("x") == 3
        assert fp.sample_count() == 3

    def test_update_many_applies_each_observation_in_order(self) -> None:
        """``update_many`` equals one ``update`` per observation."""
        fp = BehavioralFingerprint(min_samples=4)
        fp.update_many(
            [BehaviorObservation(features={"len": value}) for value in (10.0, 30.0)]
        )
        assert fp.sample_count("len") == 2
        assert fp.mean("len") == pytest.approx(20.0)

    def test_bad_min_samples(self) -> None:
        """``min_samples`` below 1 is refused."""
        with pytest.raises(ValueError, match="min_samples"):
            BehavioralFingerprint(min_samples=0)

    def test_observation_validation(self) -> None:
        """An observation needs named, finite features."""
        with pytest.raises(ValueError, match="features"):
            BehaviorObservation(features={})
        with pytest.raises(ValueError, match="finite"):
            BehaviorObservation(features={"x": float("nan")})
        with pytest.raises(ValueError, match="non-empty"):
            BehaviorObservation(features={"": 1.0})


# --- IdentityMonitor -----------------------------------------------


class TestIdentityMonitor:
    """Anomaly detection against a warmed behavioural baseline."""

    def _warm_monitor(self) -> IdentityMonitor:
        fp = BehavioralFingerprint(min_samples=8)
        monitor = IdentityMonitor(fingerprint=fp, z_threshold=3.0)
        for value in [10.0, 11.0, 9.0, 10.5, 9.5, 10.2, 9.8, 10.0, 10.3, 9.7]:
            monitor.evaluate(BehaviorObservation(features={"prompt_len": value}))
        return monitor

    def test_steady_signal_is_safe(self) -> None:
        """A value inside the baseline raises no anomaly."""
        monitor = self._warm_monitor()
        result = monitor.evaluate(
            BehaviorObservation(features={"prompt_len": 10.0}, source="steady")
        )
        assert result is None

    def test_outlier_is_flagged(self) -> None:
        """An outlier is reported with its feature, source and z-score."""
        monitor = self._warm_monitor()
        anomaly = monitor.evaluate(
            BehaviorObservation(features={"prompt_len": 10_000.0}, source="attacker")
        )
        assert anomaly is not None
        assert anomaly.feature == "prompt_len"
        assert anomaly.source == "attacker"
        assert abs(anomaly.z_score) > 3.0
        assert "prompt_len" in anomaly.reason

    def test_anomaly_does_not_pollute_fingerprint_by_default(self) -> None:
        """By default an anomaly is not folded into the baseline."""
        monitor = self._warm_monitor()
        before_mean = monitor.fingerprint.mean("prompt_len")
        monitor.evaluate(BehaviorObservation(features={"prompt_len": 10_000.0}))
        after_mean = monitor.fingerprint.mean("prompt_len")
        assert before_mean == after_mean

    def test_update_on_anomaly_flag(self) -> None:
        """``update_on_anomaly`` folds the observation in."""
        fp = BehavioralFingerprint(min_samples=4)
        for value in [10.0, 10.0, 10.0, 10.0]:
            fp.update(BehaviorObservation(features={"x": value}))
        monitor = IdentityMonitor(
            fingerprint=fp, z_threshold=2.0, update_on_anomaly=True
        )
        monitor.evaluate(BehaviorObservation(features={"x": 1000.0}))
        assert fp.sample_count("x") == 5

    def test_update_on_anomaly_folds_real_outlier_into_baseline(self) -> None:
        """A flagged outlier is still folded in with ``update_on_anomaly``."""
        # A warmed baseline with real variance flags the outlier as an anomaly;
        # with update_on_anomaly the flagged observation is still folded in.
        fp = BehavioralFingerprint(min_samples=8)
        monitor = IdentityMonitor(
            fingerprint=fp, z_threshold=3.0, update_on_anomaly=True
        )
        for value in [10.0, 11.0, 9.0, 10.5, 9.5, 10.2, 9.8, 10.0, 10.3, 9.7]:
            monitor.evaluate(BehaviorObservation(features={"prompt_len": value}))
        before = fp.sample_count("prompt_len")
        anomaly = monitor.evaluate(
            BehaviorObservation(features={"prompt_len": 10_000.0})
        )
        assert anomaly is not None
        assert fp.sample_count("prompt_len") == before + 1

    def test_bad_threshold(self) -> None:
        """A non-positive z threshold is refused."""
        with pytest.raises(ValueError, match="z_threshold"):
            IdentityMonitor(fingerprint=BehavioralFingerprint(), z_threshold=0.0)


# --- AuditChain ----------------------------------------------------


class TestAuditChain:
    """The HMAC-chained audit log and its tamper detection."""

    def _chain(self) -> AuditChain:
        return AuditChain(secret=b"s" * 32, clock=_FakeClock())

    def test_append_and_length(self) -> None:
        """Appends are counted."""
        chain = self._chain()
        chain.append({"kind": "start"})
        chain.append({"kind": "score", "value": 0.5})
        assert len(chain) == 2

    def test_entries_chain(self) -> None:
        """Each entry links to the hash of the one before it."""
        chain = self._chain()
        a = chain.append({"kind": "a"})
        b = chain.append({"kind": "b"})
        assert isinstance(a, AuditEntry)
        assert b.parent_hash == a.event_hash
        assert a.parent_hash == "0" * 64

    def test_canonical_event_sorts_keys_and_compacts(self) -> None:
        """The canonical event has sorted keys and no whitespace."""
        # The canonical form must be deterministic (sorted keys, no
        # whitespace) so the event_hash is stable across dict orderings.
        entry = AuditEntry(
            index=0,
            timestamp=1.0,
            event={"b": 2, "a": 1},
            event_hash="h",
            parent_hash="p",
            tag="t",
        )
        assert entry.canonical_event() == b'{"a":1,"b":2}'

    def test_verify_on_clean_chain(self) -> None:
        """An untouched chain verifies."""
        chain = self._chain()
        chain.append({"kind": "a"})
        chain.append({"kind": "b"})
        ok, idx = chain.verify()
        assert ok and idx is None

    def test_tamper_event_detected(self) -> None:
        """An edited event is found at its index."""
        chain = self._chain()
        chain.append({"kind": "a"})
        chain.append({"kind": "b"})
        # Tamper with the first entry's event payload. This mutates the
        # private attribute on purpose: the public API never lets a caller
        # forge an entry, which is why the test has to.
        chain._entries[0] = dataclasses.replace(
            chain._entries[0], event={"kind": "evil"}
        )
        ok, idx = chain.verify()
        assert not ok and idx == 0

    def test_tamper_tag_detected(self) -> None:
        """An edited tag is found at its index."""
        chain = self._chain()
        chain.append({"kind": "a"})
        chain._entries[0] = dataclasses.replace(chain._entries[0], tag="0" * 64)
        ok, idx = chain.verify()
        assert not ok and idx == 0

    def test_tamper_parent_hash_detected(self) -> None:
        """An edited parent hash is found at its index."""
        chain = self._chain()
        chain.append({"kind": "a"})
        chain.append({"kind": "b"})
        chain._entries[1] = dataclasses.replace(chain._entries[1], parent_hash="0" * 64)
        ok, idx = chain.verify()
        assert not ok and idx == 1

    def test_short_secret_rejected(self) -> None:
        """A chain secret shorter than 32 bytes is refused."""
        with pytest.raises(ValueError, match="secret"):
            AuditChain(secret=b"short")

    def test_snapshot_is_tuple(self) -> None:
        """A snapshot is an immutable tuple."""
        chain = self._chain()
        chain.append({"kind": "a"})
        snap = chain.snapshot()
        assert isinstance(snap, tuple) and len(snap) == 1

    def test_concurrent_appends_are_atomic(self) -> None:
        """Concurrent appends from eight threads keep the chain valid."""
        chain = AuditChain(secret=b"s" * 32)

        def writer(tag: str) -> None:
            for i in range(50):
                chain.append({"kind": tag, "i": i})

        threads = [threading.Thread(target=writer, args=(f"t{i}",)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(chain) == 8 * 50
        ok, _ = chain.verify()
        assert ok
