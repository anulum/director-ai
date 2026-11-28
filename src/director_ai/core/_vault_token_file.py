# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Vault Agent token-file reader
"""Read an operator-owned Vault Agent plaintext token sink."""

from __future__ import annotations

import os
import stat
from contextlib import suppress

_MAX_TOKEN_BYTES = 8192


def _read_sink(path: str | os.PathLike[str]) -> bytes:
    """Read bounded bytes from the same owner-validated regular descriptor."""
    nofollow = getattr(os, "O_NOFOLLOW", None)
    nonblock = getattr(os, "O_NONBLOCK", None)
    get_uid = getattr(os, "geteuid", None)
    if nofollow is None or nonblock is None or get_uid is None:
        raise OSError("Secure file access unavailable")
    flags = os.O_RDONLY | nofollow | nonblock | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != get_uid()
            or info.st_mode & 0o077
            or info.st_size > _MAX_TOKEN_BYTES
        ):
            raise OSError("Unsafe token sink")
        with os.fdopen(fd, "rb", closefd=False) as sink:
            return sink.read(_MAX_TOKEN_BYTES + 1)
    finally:
        os.close(fd)


def read_vault_token_file(path: str | os.PathLike[str]) -> str:
    """Return a checked, nonempty plaintext credential without echoing its input.

    Parameters
    ----------
    path : str or os.PathLike
        Operator-configured path to the private Vault Agent sink.

    Returns
    -------
    str
        An opaque token with at most one final line ending removed.

    Raises
    ------
    ValueError
        If the sink cannot be read safely or does not contain a valid token.
    """
    token: str | None = None
    with suppress(OSError, ValueError):
        data = _read_sink(path)
        if len(data) <= _MAX_TOKEN_BYTES:
            decoded = data.decode("utf-8")
            token = (
                decoded[:-2] if decoded.endswith("\r\n") else decoded.removesuffix("\n")
            )
    if (
        not token
        or token.startswith(("[", "{", '"'))
        or any(char.isspace() or not char.isprintable() for char in token)
    ):
        raise ValueError("Invalid or inaccessible Vault token file") from None
    return token
