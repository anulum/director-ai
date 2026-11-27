# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — commitment backend random-source contract tests
"""The commitment backend refuses a random source that would weaken its blinds.

Each committed sample is hidden by a 16-byte blind drawn from ``rng``. A draw
that is empty, short, long or not ``bytes`` would leave a leaf's HMAC blind
weak or absent, so every draw is checked, and a source without a callable
``token_bytes`` is refused when the backend is built, as the Schnorr backend
refuses one without ``randbelow``.
"""

from __future__ import annotations

import pytest

from director_ai.core.zk_attestation import (
    CommitmentBackend,
    MaximumHaltRate,
    commit_samples,
)

_KEY = b"K" * 32
_SAMPLES = [{"coherence": 0.9, "i": i} for i in range(4)]


class _FixedSource:
    """A source whose every draw is ``value``, whatever length was asked for."""

    def __init__(self, value: object) -> None:
        """Remember the value every draw returns."""
        self.value = value

    def token_bytes(self, n: int) -> object:
        """Return the fixed value."""
        return self.value


class _CountingSource:
    """A well-behaved source that records each requested length."""

    def __init__(self) -> None:
        """Start with no draws."""
        self.lengths: list[int] = []

    def token_bytes(self, n: int) -> bytes:
        """Return ``n`` bytes and record ``n``."""
        self.lengths.append(n)
        return bytes(range(n))


class _NotCallable:
    """A source whose ``token_bytes`` attribute is not callable."""

    token_bytes = 16


@pytest.mark.parametrize(
    "value",
    [b"", b"\x00" * 15, b"\x00" * 17, "0123456789abcdef", bytearray(16), None],
    ids=["empty", "short", "long", "text", "bytearray", "none"],
)
def test_a_draw_that_is_not_sixteen_bytes_is_refused(value: object) -> None:
    """A blind of the wrong type or length is refused, never committed."""
    with pytest.raises(ValueError, match="must return exactly 16 bytes"):
        commit_samples(_SAMPLES, key=_KEY, rng=_FixedSource(value))


def test_a_good_source_gives_one_sixteen_byte_blind_per_sample() -> None:
    """A conforming source is asked for 16 bytes per sample, and each is used."""
    source = _CountingSource()

    _, leaves, blinds = commit_samples(_SAMPLES, key=_KEY, rng=source)

    assert source.lengths == [16] * len(_SAMPLES)
    assert [len(blind) for blind in blinds] == [16] * len(_SAMPLES)
    assert len(leaves) == len(_SAMPLES)


def test_the_default_source_gives_sixteen_byte_blinds() -> None:
    """Without an injected source, the blinds come from secrets, 16 bytes each."""
    _, _, blinds = commit_samples(_SAMPLES, key=_KEY)

    assert [len(blind) for blind in blinds] == [16] * len(_SAMPLES)
    assert len(set(blinds)) == len(_SAMPLES)


@pytest.mark.parametrize(
    "rng", ["not-an-rng", _NotCallable(), object()], ids=["text", "attribute", "bare"]
)
def test_the_backend_refuses_a_source_without_token_bytes_when_built(
    rng: object,
) -> None:
    """Construction refuses the source, not the first proof."""
    with pytest.raises(ValueError, match="callable `token_bytes"):
        CommitmentBackend(key=_KEY, rng=rng)


def test_commit_samples_refuses_a_non_callable_token_bytes() -> None:
    """A ``token_bytes`` attribute that cannot be called is refused."""
    with pytest.raises(ValueError, match="callable `token_bytes"):
        commit_samples(_SAMPLES, key=_KEY, rng=_NotCallable())


def test_the_backend_accepts_a_conforming_source() -> None:
    """A source with a callable ``token_bytes`` builds a backend."""
    backend = CommitmentBackend(key=_KEY, rng=_CountingSource())

    assert backend.kind == "commitment"


def test_the_backend_refuses_a_short_draw_when_proving() -> None:
    """A source that passes the build check but draws short is refused on use."""
    backend = CommitmentBackend(
        key=_KEY, challenge_size=4, rng=_FixedSource(b"\x00" * 8)
    )
    samples = [{"halted": False} for _ in range(16)]
    statement = MaximumHaltRate(name="c", max_rate=0.5, samples_min=10)

    with pytest.raises(ValueError, match="must return exactly 16 bytes"):
        backend.prove(statement, samples)
