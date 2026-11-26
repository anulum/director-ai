# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Schnorr attestation backend: the injected random source
"""The Schnorr backend's contract for an injected ``rng``.

A blind is ``rng.randbelow(q - 1) + 1``. The backend refuses a source without
a callable ``randbelow`` when it is built, and refuses any draw that is not an
int in ``[0, n)`` instead of coercing it, since a blind outside the group's
range would weaken the commitment that hides a sample's value.
"""

from __future__ import annotations

import random

import pytest

from director_ai.core.zk_attestation.schnorr import SchnorrAttestationBackend
from director_ai.core.zk_attestation.statements import MinimumCoherence

_STATEMENT = MinimumCoherence(name="coh", threshold=0.8, samples_min=3)
_SAMPLES = [{"coherence": 0.9} for _ in range(4)]


class _SeededSource:
    """A deterministic source that draws uniformly with :mod:`random`."""

    def __init__(self, seed: int) -> None:
        self._random = random.Random(seed)

    def randbelow(self, n: int) -> int:
        """Return a uniform int in ``[0, n)``."""
        return self._random.randrange(n)


class _FixedSource:
    """A source that returns the same value for every draw."""

    def __init__(self, value: object) -> None:
        self.value = value
        self.bounds: list[int] = []

    def randbelow(self, n: int) -> object:
        """Record the bound and return the fixed value."""
        self.bounds.append(n)
        return self.value


class _NoCallableDraw:
    """An object whose ``randbelow`` is data, not a method."""

    randbelow = 7


@pytest.mark.parametrize(
    "rng",
    [object(), "not-an-rng", _NoCallableDraw()],
    ids=["plain-object", "string", "non-callable-randbelow"],
)
def test_a_source_without_a_callable_randbelow_is_refused_when_built(
    rng: object,
) -> None:
    """Construction refuses the source before any proof is attempted."""
    with pytest.raises(ValueError, match="callable `randbelow"):
        SchnorrAttestationBackend(rng=rng)


def test_a_seeded_source_proves_and_verifies() -> None:
    """A valid injected source gives a proof the backend verifies."""
    backend = SchnorrAttestationBackend(rng=_SeededSource(5))

    proof = backend.prove(_STATEMENT, _SAMPLES)

    assert backend.verify(_STATEMENT, proof) == (True, "")


@pytest.mark.parametrize("draw", ["zero", "top"])
def test_the_bounds_of_the_range_are_accepted(draw: str) -> None:
    """The draws 0 and n - 1 are in range, and each bound asked for is q - 1."""
    q = SchnorrAttestationBackend().parameters.q
    source = _FixedSource(0 if draw == "zero" else q - 2)
    backend = SchnorrAttestationBackend(rng=source)

    proof = backend.prove(_STATEMENT, _SAMPLES)

    assert backend.verify(_STATEMENT, proof) == (True, "")
    assert source.bounds == [q - 1] * len(_SAMPLES)


@pytest.mark.parametrize(
    ("value", "kind"),
    [(1.0, "float"), (True, "bool"), ("3", "str"), (None, "NoneType")],
)
def test_a_draw_that_is_not_an_int_is_refused(value: object, kind: str) -> None:
    """A draw of another type is refused by its type, never coerced with int()."""
    backend = SchnorrAttestationBackend(rng=_FixedSource(value))

    with pytest.raises(TypeError, match=f"must return an int, got {kind}"):
        backend.prove(_STATEMENT, _SAMPLES)


@pytest.mark.parametrize("offset", [0, 1], ids=["n", "n-plus-one"])
def test_a_draw_at_or_above_the_bound_is_refused(offset: int) -> None:
    """A draw of n or more is outside the range."""
    q = SchnorrAttestationBackend().parameters.q
    backend = SchnorrAttestationBackend(rng=_FixedSource(q - 1 + offset))

    with pytest.raises(ValueError, match=r"outside \[0, "):
        backend.prove(_STATEMENT, _SAMPLES)


def test_a_negative_draw_is_refused() -> None:
    """A draw below zero is outside the range."""
    backend = SchnorrAttestationBackend(rng=_FixedSource(-1))

    with pytest.raises(ValueError, match="returned -1, outside"):
        backend.prove(_STATEMENT, _SAMPLES)


def test_a_source_replaced_after_construction_is_checked_at_the_draw() -> None:
    """The backend is mutable, so the draw checks the source again."""
    backend = SchnorrAttestationBackend(rng=_SeededSource(1))
    backend.rng = object()

    with pytest.raises(ValueError, match="callable `randbelow"):
        backend.prove(_STATEMENT, _SAMPLES)
