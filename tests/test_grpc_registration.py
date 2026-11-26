# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — checked registration of generated gRPC servicers
"""A generated registration function is checked before a server calls it."""

from __future__ import annotations

import types
from collections.abc import Callable, Iterator
from concurrent import futures

import grpc
import pytest

from director_ai import director_pb2_grpc as legacy_rpc
from director_ai import grpc_scoring
from director_ai._grpc_registration import (
    GrpcRegistrationError,
    ServicerRegistration,
    servicer_registration,
)
from director_ai.core.config import DirectorConfig
from director_ai.grpc_server import create_grpc_server
from director_ai.proto.director.v1 import director_pb2_grpc as v1_rpc

_GENERATED: list[tuple[object, str, type[object]]] = [
    (legacy_rpc, "add_DirectorServiceServicer_to_server", object),
    (v1_rpc, "add_CoherenceScoringServicer_to_server", v1_rpc.CoherenceScoringServicer),
    (v1_rpc, "add_ChatGatewayServicer_to_server", v1_rpc.ChatGatewayServicer),
]


@pytest.mark.parametrize(
    ("module", "name", "servicer_type"),
    _GENERATED,
    ids=["legacy-director", "v1-coherence-scoring", "v1-chat-gateway"],
)
def test_the_generated_registration_functions_pass(
    module: object, name: str, servicer_type: type[object]
) -> None:
    """Every registration function the generator wrote has the checked form."""
    registration = servicer_registration(module, name, servicer_type)

    assert isinstance(registration, ServicerRegistration)


def _wrong_name(servicer: object, target: object) -> None:
    """Take the server under another name."""


def _extra(servicer: object, server: object, extra: object) -> None:
    """Take a third parameter."""


def _default(servicer: object, server: object = None) -> None:
    """Give the server a default."""


def _star_args(*args: object) -> None:
    """Take any positional arguments."""


def _star_kwargs(servicer: object, server: object, **options: object) -> None:
    """Take any keyword arguments as well."""


def _keyword_only(servicer: object, *, server: object) -> None:
    """Take the server by keyword only."""


def _positional_only(servicer: object, server: object, /) -> None:
    """Take both by position only."""


class _Unreadable:
    """A callable whose ``__signature__`` text cannot be parsed."""

    __signature__ = "not a signature"

    def __call__(self, servicer: object, server: object) -> None:
        """Accept the call."""


class _NoSignatureObject:
    """A callable whose ``__signature__`` is no signature at all."""

    __signature__ = 1

    def __call__(self, servicer: object, server: object) -> None:
        """Accept the call."""


_NAME = "add_ExampleServicer_to_server"


@pytest.mark.parametrize(
    ("module", "message"),
    [
        (types.SimpleNamespace(), "has no add_ExampleServicer_to_server"),
        (types.SimpleNamespace(**{_NAME: 1}), "is not callable"),
        (types.SimpleNamespace(**{_NAME: _wrong_name}), "must take exactly"),
        (types.SimpleNamespace(**{_NAME: _extra}), "must take exactly"),
        (types.SimpleNamespace(**{_NAME: _default}), "must take exactly"),
        (types.SimpleNamespace(**{_NAME: _star_args}), "must take exactly"),
        (types.SimpleNamespace(**{_NAME: _star_kwargs}), "must take exactly"),
        (types.SimpleNamespace(**{_NAME: _keyword_only}), "must take exactly"),
        (types.SimpleNamespace(**{_NAME: _positional_only}), "must take exactly"),
        (types.SimpleNamespace(**{_NAME: _Unreadable()}), "no readable signature"),
        (
            types.SimpleNamespace(**{_NAME: _NoSignatureObject()}),
            "no readable signature",
        ),
    ],
    ids=[
        "missing",
        "not-callable",
        "wrong-name",
        "extra-parameter",
        "default",
        "star-args",
        "star-kwargs",
        "keyword-only",
        "positional-only",
        "unreadable",
        "no-signature-object",
    ],
)
def test_a_registration_of_another_form_is_refused(
    module: object, message: str
) -> None:
    """Each departure from ``(servicer, server)`` is refused by name."""
    with pytest.raises(GrpcRegistrationError, match=message):
        servicer_registration(module, _NAME, object)


class _Servicer:
    """A servicer class for the checked call."""


@pytest.fixture
def server() -> Iterator[grpc.Server]:
    """Yield a gRPC server that is never started."""
    executor = futures.ThreadPoolExecutor(max_workers=1)
    try:
        yield grpc.server(executor)
    finally:
        executor.shutdown(wait=False)


def test_the_checked_call_passes_servicer_and_server_through(
    server: grpc.Server,
) -> None:
    """The wrapper calls the generated function with both arguments."""
    calls: list[tuple[object, object]] = []

    def register(servicer: object, server: object) -> None:
        """Record the call."""
        calls.append((servicer, server))

    registration = servicer_registration(
        types.SimpleNamespace(**{_NAME: register}), _NAME, _Servicer
    )
    servicer = _Servicer()

    registration(servicer, server)

    assert calls == [(servicer, server)]


def _register_nothing(servicer: object, server: object) -> None:
    """Accept any registration."""


def test_a_servicer_of_another_class_is_refused_at_the_call(
    server: grpc.Server,
) -> None:
    """The wrapper refuses a servicer that is not of the registered class."""
    checked = servicer_registration(
        types.SimpleNamespace(**{_NAME: _register_nothing}), _NAME, _Servicer
    )
    call: Callable[..., None] = checked

    with pytest.raises(TypeError, match="needs a _Servicer, got str"):
        call("not a servicer", server)


def test_the_scoring_server_refuses_a_broken_module_when_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal comes where the server is built, not at import.

    ``grpc_scoring`` reads the generated module it imported, so patching that
    module breaks the registration of the already imported server.
    """
    monkeypatch.setattr(v1_rpc, "add_CoherenceScoringServicer_to_server", _wrong_name)

    with pytest.raises(GrpcRegistrationError, match="must take exactly"):
        grpc_scoring.serve(listen_addr="[::]:0")


def test_the_director_server_refuses_a_broken_module_when_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The legacy server checks its registration function when it is built."""
    monkeypatch.setattr(legacy_rpc, "add_DirectorServiceServicer_to_server", _star_args)

    with pytest.raises(GrpcRegistrationError, match="must take exactly"):
        create_grpc_server(DirectorConfig(), max_workers=1, port=0)
