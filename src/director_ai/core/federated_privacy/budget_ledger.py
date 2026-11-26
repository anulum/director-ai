# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — JSON Lines privacy-budget ledger

"""A local, HMAC-chained JSON Lines ledger for privacy budgets.

:class:`JsonlBudgetLedgerStore` keeps one file per tenant per protected
corpus, ``<directory>/<corpus_id>/<tenant_id>.jsonl``; the default
namespace, ``tenant_id=""``, is ``_default.jsonl``. The first line is
the header that :meth:`JsonlBudgetLedgerStore.create` writes: the ledger
id, the corpus, the tenant, the composition mode and the ceilings. Each
later line is one charge. ``ε``, ``δ`` and the sensitivity are stored as
``repr`` strings and read back exactly. A value that is not finite and
non-negative, or not the exact ``repr`` of a float, is refused.

**A missing ledger is not an empty one.** Only ``create`` makes a ledger,
and ``create`` refuses to overwrite one. ``open`` refuses a file that does
not exist, so deleting a ledger stops the budget's use instead of
resetting it.

**Every charge holds the exclusive lock.** Under the lock it re-reads and
verifies the whole file, asks the accountant to admit the charge, then
appends it and fsyncs. The mechanism's result is released only after
that. A failed append refuses the charge. A crash after the append and
before the release over-counts, which is the safe side. A charge costs
one read of the file, so the cost grows with the number of charges.

**What the HMAC chain detects, and what it does not.** Each line's tag
covers the line and the previous tag, starting from the header. The chain
detects:

- an edited, inserted, deleted or reordered line;
- an edited header;
- a file copied under another tenant's or corpus's name, because the
  header names its own corpus and tenant;
- a torn last line, which is refused and never skipped.

The chain does not detect a cut tail, where whole lines are removed from
the end, or the restore of an older copy of the file. Either one returns
spent budget. Defending against that needs a monotonic anchor kept outside
this host, which this adapter does not provide.

**The secret comes from the caller**, as it does for
:class:`~director_ai.core.provenance.KnowledgeProvenanceLedger`. It is
never read from a file beside the ledger. Locking uses POSIX
``fcntl.flock``. The module imports ``fcntl`` lazily, so it imports on
every platform, but the store refuses to start on a platform without
``fcntl``.
"""

from __future__ import annotations

import hashlib
import hmac
import importlib.util
import json
import math
import os
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

from director_ai.core.tenant_ids import TENANT_ID_RULE, is_valid_tenant_id

from .accountant import (
    COMPOSITION_MODES,
    AccountantEntry,
    BudgetLedgerError,
    BudgetLedgerHeader,
)

__all__ = ["MIN_SECRET_BYTES", "JsonlBudgetLedger", "JsonlBudgetLedgerStore"]

MIN_SECRET_BYTES = 32
"""The shortest HMAC secret a store accepts, in bytes."""

_FORMAT = 1
_GENESIS_TAG = "0" * 64
_DEFAULT_TENANT_FILE = "_default.jsonl"


def _require_posix_locks() -> None:
    """Refuse on a platform without ``fcntl``, without importing it."""
    if importlib.util.find_spec("fcntl") is None:
        raise BudgetLedgerError(
            "the JSON Lines budget ledger needs POSIX file locks (fcntl), "
            "which this platform does not provide"
        )


def _check_id(name: str, value: str, *, allow_empty: bool) -> None:
    """Refuse an id that could not name a file safely.

    Corpus ids follow the tenant id rule. Only a tenant may be empty: that is
    the default namespace.
    """
    if allow_empty and value == "":
        return
    if not is_valid_tenant_id(value):
        raise ValueError(f"{name} must be {TENANT_ID_RULE}; got {value!r}")


def _number_text(name: str, value: float) -> str:
    """Return the exact ``repr`` of a finite, non-negative number."""
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise BudgetLedgerError(f"{name} {value!r} is not finite and non-negative")
    return repr(number)


def _parse_number(name: str, raw: object, where: str) -> float:
    """Read back a number written by :func:`_number_text`, exactly."""
    if not isinstance(raw, str):
        raise BudgetLedgerError(f"{where}: {name} is not a stored number")
    try:
        number = float(raw)
    except ValueError:
        raise BudgetLedgerError(f"{where}: {name} {raw!r} is not a number") from None
    if not math.isfinite(number) or number < 0 or repr(number) != raw:
        raise BudgetLedgerError(
            f"{where}: {name} {raw!r} is not the exact repr of a finite, "
            "non-negative float"
        )
    return number


def _canonical(body: dict[str, object]) -> str:
    """Return the deterministic JSON text a tag covers."""
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _tag(secret: bytes, previous: str, body: dict[str, object]) -> str:
    """Return the HMAC-SHA-256 tag over the previous tag and ``body``."""
    payload = f"{previous}\n{_canonical(body)}".encode("ascii")
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def _line(secret: bytes, previous: str, body: dict[str, object]) -> tuple[str, str]:
    """Return one tagged JSON line and its tag."""
    tag = _tag(secret, previous, body)
    return _canonical({**body, "tag": tag}), tag


def _header_body(header: BudgetLedgerHeader) -> dict[str, object]:
    """Return the stored form of a header."""
    return {
        "kind": "header",
        "format": _FORMAT,
        "ledger_id": header.ledger_id,
        "corpus_id": header.corpus_id,
        "tenant_id": header.tenant_id,
        "mode": header.mode,
        "max_epsilon": _number_text("max_epsilon", header.max_epsilon),
        "max_delta": (
            None
            if header.max_delta is None
            else _number_text("max_delta", header.max_delta)
        ),
    }


def _entry_body(entry: AccountantEntry, index: int) -> dict[str, object]:
    """Return the stored form of one charge."""
    return {
        "kind": "entry",
        "index": index,
        "label": entry.label,
        "epsilon": _number_text("epsilon", entry.epsilon),
        "delta": _number_text("delta", entry.delta),
        "sensitivity": _number_text("sensitivity", entry.sensitivity),
        "metadata": dict(entry.metadata),
    }


def _header_from(record: dict[str, object], where: str) -> BudgetLedgerHeader:
    """Rebuild a header from its verified stored form."""
    if record.get("kind") != "header" or record.get("format") != _FORMAT:
        raise BudgetLedgerError(f"{where}: the first line is not a ledger header")
    ids = [record.get(key) for key in ("ledger_id", "corpus_id", "tenant_id", "mode")]
    ledger_id, corpus_id, tenant_id, mode = ids
    if not (
        isinstance(ledger_id, str)
        and isinstance(corpus_id, str)
        and isinstance(tenant_id, str)
        and isinstance(mode, str)
        and mode in COMPOSITION_MODES
    ):
        raise BudgetLedgerError(f"{where}: the header fields are malformed")
    raw_delta = record.get("max_delta")
    max_epsilon = _parse_number("max_epsilon", record.get("max_epsilon"), where)
    max_delta = (
        None if raw_delta is None else _parse_number("max_delta", raw_delta, where)
    )
    return BudgetLedgerHeader(
        ledger_id=ledger_id,
        corpus_id=corpus_id,
        tenant_id=tenant_id,
        mode=mode,
        max_epsilon=max_epsilon,
        max_delta=max_delta,
    )


def _entry_from(record: dict[str, object], index: int, where: str) -> AccountantEntry:
    """Rebuild one charge from its verified stored form."""
    label = record.get("label")
    metadata = record.get("metadata")
    if (
        record.get("kind") != "entry"
        or record.get("index") != index
        or not isinstance(label, str)
        or not isinstance(metadata, dict)
        or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()
        )
    ):
        raise BudgetLedgerError(f"{where}: charge {index} is malformed")
    return AccountantEntry(
        label=label,
        epsilon=_parse_number("epsilon", record.get("epsilon"), where),
        delta=_parse_number("delta", record.get("delta"), where),
        sensitivity=_parse_number("sensitivity", record.get("sensitivity"), where),
        metadata={str(k): str(v) for k, v in metadata.items()},
    )


def _verified_record(
    line: str, previous: str, secret: bytes, where: str
) -> tuple[dict[str, object], str]:
    """Parse one line and check its tag against the previous one."""
    try:
        record = json.loads(line)
    except json.JSONDecodeError:
        raise BudgetLedgerError(f"{where} is not JSON") from None
    if not isinstance(record, dict):
        raise BudgetLedgerError(f"{where} is not a JSON object")
    tag = record.pop("tag", None)
    if not isinstance(tag, str) or not hmac.compare_digest(
        tag, _tag(secret, previous, record)
    ):
        raise BudgetLedgerError(f"{where} fails the ledger's integrity check")
    return record, tag


def _read(
    handle: IO[str], secret: bytes, path: Path
) -> tuple[BudgetLedgerHeader, list[AccountantEntry], str]:
    """Read and verify a whole ledger; return its header, charges and last tag."""
    handle.seek(0)
    data = handle.read()
    if not data:
        raise BudgetLedgerError(f"ledger {path} is empty")
    if not data.endswith("\n"):
        raise BudgetLedgerError(
            f"ledger {path} ends in a torn line; restore it from a verified copy"
        )
    first, *rest = data[:-1].split("\n")
    where = f"ledger {path} line 1"
    record, previous = _verified_record(first, _GENESIS_TAG, secret, where)
    header = _header_from(record, where)
    entries: list[AccountantEntry] = []
    for number, line in enumerate(rest, start=2):
        where = f"ledger {path} line {number}"
        record, previous = _verified_record(line, previous, secret, where)
        entries.append(_entry_from(record, len(entries), where))
    return header, entries, previous


@contextmanager
def _locked(path: Path, *, exclusive: bool) -> Iterator[IO[str]]:
    """Open an existing ledger under a shared or an exclusive lock."""
    import fcntl

    flags = os.O_RDWR | os.O_APPEND if exclusive else os.O_RDONLY
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise BudgetLedgerError(
            f"no budget ledger at {path}; a ledger is made only by "
            "JsonlBudgetLedgerStore.create"
        ) from None
    with os.fdopen(
        fd, "r+" if exclusive else "r", encoding="utf-8", newline=""
    ) as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield handle
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _fsync_directory(directory: Path) -> None:
    """Make a new directory entry durable."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class JsonlBudgetLedger:
    """One tenant's budget over one corpus, in one JSON Lines file.

    Get one from :meth:`JsonlBudgetLedgerStore.create` or
    :meth:`JsonlBudgetLedgerStore.open`. Every read verifies the whole file,
    and refuses a file whose header is no longer the one this ledger opened.
    """

    def __init__(self, path: Path, secret: bytes, header: BudgetLedgerHeader) -> None:
        """Bind a verified ledger file; the store is the only caller."""
        self._path = path
        self._secret = secret
        self._header = header

    @property
    def header(self) -> BudgetLedgerHeader:
        """Return what the ledger was created for."""
        return self._header

    @property
    def path(self) -> Path:
        """Return the ledger's file."""
        return self._path

    def entries(self) -> tuple[AccountantEntry, ...]:
        """Return every recorded charge, verified, under a shared lock."""
        with _locked(self._path, exclusive=False) as handle:
            header, entries, _ = _read(handle, self._secret, self._path)
        self._check_header(header)
        return tuple(entries)

    def append_checked(
        self,
        entry: AccountantEntry,
        admit: Callable[[tuple[AccountantEntry, ...]], None],
    ) -> tuple[AccountantEntry, ...]:
        """Admit and record one charge under the exclusive lock.

        Re-reads and verifies every charge, calls ``admit`` with them plus
        ``entry`` (it raises to refuse), then appends ``entry`` and fsyncs
        before returning. A failed write raises :class:`BudgetLedgerError`,
        so the charge is refused.
        """
        with _locked(self._path, exclusive=True) as handle:
            header, entries, previous = _read(handle, self._secret, self._path)
            self._check_header(header)
            candidate = (*entries, entry)
            admit(candidate)
            line, _ = _line(self._secret, previous, _entry_body(entry, len(entries)))
            try:
                handle.seek(0, os.SEEK_END)
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            except OSError as exc:
                raise BudgetLedgerError(
                    f"could not record the charge in {self._path}: {exc}"
                ) from exc
        return candidate

    def _check_header(self, header: BudgetLedgerHeader) -> None:
        """Refuse a file that another ledger has replaced."""
        if header != self._header:
            raise BudgetLedgerError(
                f"ledger {self._path} no longer holds ledger {self._header.ledger_id}"
            )


class JsonlBudgetLedgerStore:
    """Creates and opens JSON Lines budget ledgers under one directory.

    Parameters
    ----------
    directory :
        Root of the ledgers, ``<directory>/<corpus_id>/<tenant_id>.jsonl``.
    secret :
        HMAC key, at least :data:`MIN_SECRET_BYTES` bytes, supplied by the
        caller and never stored beside the ledgers.
    """

    def __init__(self, directory: str | os.PathLike[str], *, secret: bytes) -> None:
        """Bind the directory and the secret; refuse without POSIX locks."""
        _require_posix_locks()
        if len(secret) < MIN_SECRET_BYTES:
            raise ValueError(
                f"secret must be at least {MIN_SECRET_BYTES} bytes; got {len(secret)}"
            )
        self._directory = Path(directory)
        self._secret = bytes(secret)

    def path_for(self, *, corpus_id: str, tenant_id: str) -> Path:
        """Return the file of one tenant's budget over one corpus."""
        _check_id("corpus_id", corpus_id, allow_empty=False)
        _check_id("tenant_id", tenant_id, allow_empty=True)
        name = f"{tenant_id}.jsonl" if tenant_id else _DEFAULT_TENANT_FILE
        return self._directory / corpus_id / name

    def create(
        self,
        *,
        corpus_id: str,
        tenant_id: str,
        max_epsilon: float,
        max_delta: float | None = None,
        mode: str = "basic",
    ) -> JsonlBudgetLedger:
        """Create a new, empty ledger; refuse when one already exists.

        The ceilings must be finite and positive: a ledgered budget is always
        bounded. The header fixes the mode and the ceilings for good.
        """
        if mode not in COMPOSITION_MODES:
            raise ValueError("mode must be 'basic' or 'advanced'")
        if not (math.isfinite(max_epsilon) and max_epsilon > 0):
            raise ValueError("a ledgered max_epsilon must be finite and positive")
        if max_delta is not None and not (math.isfinite(max_delta) and max_delta > 0):
            raise ValueError("a ledgered max_delta must be finite and positive")
        path = self.path_for(corpus_id=corpus_id, tenant_id=tenant_id)
        header = BudgetLedgerHeader(
            ledger_id=uuid.uuid4().hex,
            corpus_id=corpus_id,
            tenant_id=tenant_id,
            mode=mode,
            max_epsilon=float(max_epsilon),
            max_delta=None if max_delta is None else float(max_delta),
        )
        line, _ = _line(self._secret, _GENESIS_TAG, _header_body(header))
        new_directory = not path.parent.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise BudgetLedgerError(
                f"a budget ledger already exists at {path}"
            ) from None
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_directory(path.parent)
        if new_directory:
            _fsync_directory(path.parent.parent)
        return JsonlBudgetLedger(path, self._secret, header)

    def open(self, *, corpus_id: str, tenant_id: str) -> JsonlBudgetLedger:
        """Open an existing ledger, verified; refuse a missing or foreign one."""
        path = self.path_for(corpus_id=corpus_id, tenant_id=tenant_id)
        with _locked(path, exclusive=False) as handle:
            header, _, _ = _read(handle, self._secret, path)
        if (header.corpus_id, header.tenant_id) != (corpus_id, tenant_id):
            raise BudgetLedgerError(
                f"ledger {path} belongs to corpus {header.corpus_id!r} and tenant "
                f"{header.tenant_id!r}, not to corpus {corpus_id!r} and tenant "
                f"{tenant_id!r}"
            )
        return JsonlBudgetLedger(path, self._secret, header)
