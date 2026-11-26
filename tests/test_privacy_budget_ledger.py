# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — durable privacy budget tests
"""Witnesses that a privacy budget is a real, durable guarantee.

Before, every accountant kept its charges in memory: a restart or a second
replica started again at zero, the pipeline and the retrieval over one corpus
spent separate budgets, advanced composition never charged the ``δ`` its bound
costs, and a ``NaN`` charge disabled every later check. These tests pin the
ledger port, the JSON Lines adapter, the accountant over it, and the guard's
production refusals, including the limits the HMAC chain states honestly.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path

import pytest

import director_ai
import director_ai.core.federated_privacy.budget_ledger as ledger_module
from director_ai.core.config import DirectorConfig
from director_ai.core.dp_rag import (
    DifferentiallyPrivateRetrieval,
    DPBudgetExceededError,
    DPRagPipeline,
    ScoredItem,
)
from director_ai.core.federated_privacy import (
    AccountantEntry,
    BudgetLedgerError,
    BudgetLedgerHeader,
    DifferentialPrivacyScoreReleaser,
    JsonlBudgetLedger,
    JsonlBudgetLedgerStore,
    PrivacyAccountant,
)
from director_ai.guard import ProductionGuard

SECRET = b"s" * 32
CORPUS = "kb-main"
TENANT = "tenant-a"
ITEMS = [ScoredItem(item_id="d1", score=0.9), ScoredItem(item_id="d2", score=0.4)]


def _store(root: Path) -> JsonlBudgetLedgerStore:
    """Return a store over ``root`` with the test secret."""
    return JsonlBudgetLedgerStore(root, secret=SECRET)


def _created(root: Path, *, max_epsilon: float = 3.0) -> JsonlBudgetLedger:
    """Create the test tenant's ledger, basic mode, no δ cap."""
    return _store(root).create(
        corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=max_epsilon
    )


def _entry(epsilon: float = 0.5, delta: float = 0.0) -> AccountantEntry:
    """Return one charge."""
    return AccountantEntry(label="q", epsilon=epsilon, delta=delta)


def _accountant(
    ledger: JsonlBudgetLedger, max_epsilon: float = 3.0
) -> PrivacyAccountant:
    """Return a basic-mode accountant over ``ledger``."""
    return PrivacyAccountant(max_epsilon=max_epsilon, ledger=ledger)


def _lines(ledger: JsonlBudgetLedger) -> list[str]:
    """Return the ledger file's lines."""
    return ledger.path.read_text(encoding="utf-8").splitlines()


def _child_env() -> dict[str, str]:
    """Return an environment whose imports resolve to this checkout first.

    The child must import the same ``director_ai`` as this process. Under a
    coverage runner the inherited ``sys.path`` can list an installed copy
    before the checkout, so the checkout's root goes first.
    """
    root = str(Path(director_ai.__file__).resolve().parent.parent)
    return {**os.environ, "PYTHONPATH": os.pathsep.join([root, *sys.path])}


def _production_config() -> DirectorConfig:
    """Return a configuration that passes production validation."""
    return DirectorConfig(
        production_mode=True,
        api_keys=["test-key"],
        llm_api_url="http://127.0.0.1:1/v1",
        knowledge_write_hmac_keys='{"kid-1":"signing-secret-at-least-32-chars-xx"}',
    )


# --- persistence and sharing ----------------------------------------


def test_a_charge_survives_a_new_accountant(tmp_path: Path) -> None:
    """A restart replays the ledger, so the ceiling holds across it."""
    ledger = _created(tmp_path)
    first = _accountant(ledger)
    for _ in range(5):
        first.charge(_entry())

    second = _accountant(_store(tmp_path).open(corpus_id=CORPUS, tenant_id=TENANT))

    assert second.cumulative_epsilon() == 2.5
    assert second.persistent
    second.charge(_entry())
    with pytest.raises(ValueError, match="would push epsilon"):
        second.charge(_entry())


def test_two_accountants_over_one_ledger_share_the_ceiling(tmp_path: Path) -> None:
    """Each charge re-reads the ledger, so neither accountant over-spends."""
    ledger = _created(tmp_path)
    left, right = _accountant(ledger), _accountant(ledger)

    for _ in range(3):
        left.charge(_entry())
        right.charge(_entry())

    with pytest.raises(ValueError, match="would push epsilon"):
        left.charge(_entry())
    with pytest.raises(ValueError, match="would push epsilon"):
        right.charge(_entry())
    assert len(ledger.entries()) == 6


def test_concurrent_processes_cannot_exceed_the_ceiling(tmp_path: Path) -> None:
    """Four processes race on one ledger; the lock admits exactly the budget."""
    _created(tmp_path)
    worker = textwrap.dedent(
        f"""
        import sys
        from pathlib import Path
        from director_ai.core.federated_privacy import (
            AccountantEntry, JsonlBudgetLedgerStore, PrivacyAccountant,
        )
        store = JsonlBudgetLedgerStore(Path(sys.argv[1]), secret={SECRET!r})
        ledger = store.open(corpus_id={CORPUS!r}, tenant_id={TENANT!r})
        accountant = PrivacyAccountant(max_epsilon=3.0, ledger=ledger)
        admitted = 0
        for _ in range(10):
            try:
                accountant.charge(AccountantEntry(label="q", epsilon=0.5, delta=0.0))
                admitted += 1
            except ValueError:
                pass
        print(admitted)
        """
    )
    env = _child_env()
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", worker, str(tmp_path)],
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        for _ in range(4)
    ]
    admitted = sum(int(proc.communicate(timeout=120)[0]) for proc in workers)

    assert [proc.returncode for proc in workers] == [0, 0, 0, 0]
    assert admitted == 6
    ledger = _store(tmp_path).open(corpus_id=CORPUS, tenant_id=TENANT)
    assert len(ledger.entries()) == 6


def test_the_pipeline_and_the_retrieval_share_one_budget(tmp_path: Path) -> None:
    """Both stages over one corpus and store spend the same ledger."""
    store = _store(tmp_path)
    store.create(corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=10.0)
    retrieval = DifferentiallyPrivateRetrieval(
        10.0, seed=1, ledgers=store, corpus_id=CORPUS
    )
    pipeline = DPRagPipeline(10.0, seed=2, ledgers=store, corpus_id=CORPUS)

    retrieval.rank(ITEMS, tenant_id=TENANT, epsilon=6.0)

    assert pipeline.spent(TENANT) == 6.0
    with pytest.raises(DPBudgetExceededError):
        pipeline.rank(ITEMS, tenant_id=TENANT, epsilon=5.0)
    pipeline.release_score(0.5, tenant_id=TENANT, epsilon=4.0)
    assert retrieval.remaining(TENANT) == 0.0
    assert retrieval.persistent and pipeline.persistent


class _RacingLedger:
    """A ledger whose other writer spends the budget between check and charge."""

    def __init__(self, ledger: JsonlBudgetLedger) -> None:
        """Wrap a real ledger."""
        self._ledger = ledger

    @property
    def header(self) -> BudgetLedgerHeader:
        """Return the wrapped header."""
        return self._ledger.header

    def entries(self) -> tuple[AccountantEntry, ...]:
        """Return the wrapped entries; the pre-check sees an unspent budget."""
        return self._ledger.entries()

    def append_checked(
        self,
        entry: AccountantEntry,
        admit: Callable[[tuple[AccountantEntry, ...]], None],
    ) -> tuple[AccountantEntry, ...]:
        """Admit against a budget another process has just spent."""
        rival = AccountantEntry(label="rival", epsilon=10.0, delta=0.0)
        admit((rival, entry))
        return (rival, entry)


class _RacingStore:
    """Opens racing ledgers over a real store."""

    def __init__(self, store: JsonlBudgetLedgerStore) -> None:
        """Wrap a real store."""
        self._store = store

    def open(self, *, corpus_id: str, tenant_id: str) -> _RacingLedger:
        """Open the real ledger, wrapped."""
        return _RacingLedger(self._store.open(corpus_id=corpus_id, tenant_id=tenant_id))


def test_a_budget_spent_by_another_process_discards_the_result(tmp_path: Path) -> None:
    """The authoritative check runs under the lock; losing the race refuses."""
    store = _store(tmp_path)
    store.create(corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=10.0)
    racing = _RacingStore(store)
    retrieval = DifferentiallyPrivateRetrieval(
        10.0, seed=1, ledgers=racing, corpus_id=CORPUS
    )
    pipeline = DPRagPipeline(10.0, seed=2, ledgers=racing, corpus_id=CORPUS)

    with pytest.raises(DPBudgetExceededError, match="would push epsilon"):
        retrieval.rank(ITEMS, tenant_id=TENANT, epsilon=1.0)
    with pytest.raises(DPBudgetExceededError, match="would push epsilon"):
        pipeline.decode([0.1, 0.9], tenant_id=TENANT, epsilon=1.0)
    assert pipeline.stage_log(TENANT) == ()


# --- a missing ledger is not an empty one ---------------------------


def test_a_missing_ledger_refuses_construction(tmp_path: Path) -> None:
    """Only ``create`` makes a ledger; a pipeline over a missing one refuses."""
    store = _store(tmp_path)
    with pytest.raises(BudgetLedgerError, match="no budget ledger"):
        store.open(corpus_id=CORPUS, tenant_id=TENANT)
    retrieval = DifferentiallyPrivateRetrieval(10.0, ledgers=store, corpus_id=CORPUS)
    with pytest.raises(BudgetLedgerError, match="no budget ledger"):
        retrieval.rank(ITEMS, tenant_id=TENANT, epsilon=1.0)


def test_deleting_a_ledger_stops_its_use_instead_of_resetting_it(
    tmp_path: Path,
) -> None:
    """A deleted ledger refuses; it never reads as a fresh budget."""
    ledger = _created(tmp_path)
    accountant = _accountant(ledger)
    accountant.charge(_entry())
    ledger.path.unlink()

    with pytest.raises(BudgetLedgerError, match="no budget ledger"):
        accountant.charge(_entry())
    with pytest.raises(BudgetLedgerError, match="no budget ledger"):
        accountant.cumulative_epsilon()


def test_create_refuses_to_overwrite(tmp_path: Path) -> None:
    """A second ``create`` cannot reset a budget."""
    _created(tmp_path)
    with pytest.raises(BudgetLedgerError, match="already exists"):
        _created(tmp_path)


def test_the_default_namespace_has_its_own_ledger(tmp_path: Path) -> None:
    """``tenant_id=""`` is the default namespace, never a wildcard."""
    store = _store(tmp_path)
    ledger = store.create(corpus_id=CORPUS, tenant_id="", max_epsilon=1.0)

    assert ledger.path.name == "_default.jsonl"
    with pytest.raises(BudgetLedgerError, match="no budget ledger"):
        store.open(corpus_id=CORPUS, tenant_id=TENANT)
    store.create(corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=1.0)
    assert store.open(corpus_id=CORPUS, tenant_id="").header.tenant_id == ""


# --- the mode and the ceilings are fixed ----------------------------


def test_a_mode_switch_with_a_ledger_is_refused(tmp_path: Path) -> None:
    """The header fixes the composition mode."""
    accountant = _accountant(_created(tmp_path))

    accountant.use_basic()
    with pytest.raises(BudgetLedgerError, match="fixes the composition mode"):
        accountant.use_advanced()
    assert accountant.mode == "basic"


def test_an_accountant_with_other_ceilings_is_refused(tmp_path: Path) -> None:
    """An accountant must ask for exactly what the header fixes."""
    ledger = _created(tmp_path)
    with pytest.raises(BudgetLedgerError, match="was created with"):
        PrivacyAccountant(max_epsilon=5.0, ledger=ledger)
    with pytest.raises(BudgetLedgerError, match="was created with"):
        PrivacyAccountant(max_epsilon=3.0, mode="advanced", ledger=ledger)


def test_advanced_mode_charges_the_delta_its_bound_costs() -> None:
    """``k`` charges of ``(ε_0, δ_0)`` compose to ``k · δ_0 + δ_add``."""
    accountant = PrivacyAccountant(max_epsilon=10.0, max_delta=1e-4, mode="advanced")
    accountant.charge(_entry(epsilon=0.01, delta=1e-6))
    accountant.charge(_entry(epsilon=0.01, delta=1e-6))

    assert accountant.cumulative_delta() == pytest.approx(2e-6 + 5e-5)
    accountant.use_basic()
    assert accountant.cumulative_delta() == pytest.approx(2e-6)


def test_the_delta_add_counts_against_the_delta_cap() -> None:
    """With ``δ_add = max_delta / 2``, the charges may spend only the other half."""
    accountant = PrivacyAccountant(max_epsilon=10.0, max_delta=1e-4, mode="advanced")
    accountant.charge(_entry(epsilon=0.01, delta=4e-5))

    with pytest.raises(ValueError, match="would push delta"):
        accountant.charge(_entry(epsilon=0.01, delta=2e-5))


def test_a_zero_epsilon_spends_no_delta_add() -> None:
    """A zero ``ε_0`` composes to zero without the advanced bound."""
    accountant = PrivacyAccountant(max_epsilon=1.0, max_delta=1e-4, mode="advanced")
    accountant.charge(_entry(epsilon=0.0, delta=0.0))

    assert accountant.cumulative_delta() == 0.0


def test_an_advanced_ledger_charges_the_delta_add(tmp_path: Path) -> None:
    """A ledger created in advanced mode replays with the same ``δ_add``."""
    store = _store(tmp_path)
    ledger = store.create(
        corpus_id=CORPUS,
        tenant_id=TENANT,
        max_epsilon=10.0,
        max_delta=1e-4,
        mode="advanced",
    )
    PrivacyAccountant(
        max_epsilon=10.0, max_delta=1e-4, mode="advanced", ledger=ledger
    ).charge(_entry(epsilon=0.01, delta=1e-6))

    replayed = PrivacyAccountant(
        max_epsilon=10.0,
        max_delta=1e-4,
        mode="advanced",
        ledger=store.open(corpus_id=CORPUS, tenant_id=TENANT),
    )
    assert replayed.cumulative_delta() == pytest.approx(1e-6 + 5e-5)


# --- exact numbers --------------------------------------------------


def test_epsilon_and_delta_survive_a_round_trip_exactly(tmp_path: Path) -> None:
    """Values are stored as ``repr`` strings and read back bit for bit."""
    ledger = _created(tmp_path, max_epsilon=10.0)
    values = [(1 / 3, 1e-7), (0.1, 2.5e-9), (math.pi / 10, 0.0)]
    accountant = PrivacyAccountant(max_epsilon=10.0, ledger=ledger)
    for epsilon, delta in values:
        accountant.charge(_entry(epsilon=epsilon, delta=delta))

    replayed = _store(tmp_path).open(corpus_id=CORPUS, tenant_id=TENANT).entries()

    assert [(e.epsilon, e.delta) for e in replayed] == values
    assert json.loads(_lines(ledger)[1])["epsilon"] == repr(1 / 3)


@pytest.mark.parametrize(
    "entry",
    [
        AccountantEntry(label="q", epsilon=math.nan, delta=0.0),
        AccountantEntry(label="q", epsilon=0.1, delta=math.nan),
        AccountantEntry(label="q", epsilon=math.inf, delta=0.0),
    ],
    ids=["NaN epsilon", "NaN delta", "infinite epsilon"],
)
def test_a_non_finite_charge_is_refused(entry: AccountantEntry) -> None:
    """A ``NaN`` charge would let every later charge through."""
    accountant = PrivacyAccountant(max_epsilon=1.0)
    with pytest.raises(ValueError, match="must be finite"):
        accountant.charge(entry)
    accountant.charge(_entry(epsilon=1.0))
    with pytest.raises(ValueError, match="would push epsilon"):
        accountant.charge(_entry(epsilon=0.1))


def test_a_nan_ceiling_is_refused() -> None:
    """``max_epsilon=NaN`` and ``max_delta=NaN`` would bound nothing."""
    with pytest.raises(ValueError, match="max_epsilon"):
        PrivacyAccountant(max_epsilon=math.nan)
    with pytest.raises(ValueError, match="max_delta"):
        PrivacyAccountant(max_epsilon=1.0, max_delta=math.nan)


@pytest.mark.parametrize("epsilon", [math.nan, math.inf, 0.0], ids=["NaN", "inf", "0"])
def test_the_dp_stages_refuse_a_non_finite_epsilon(epsilon: float) -> None:
    """Every stage needs a positive, finite ``ε``."""
    retrieval = DifferentiallyPrivateRetrieval(10.0, seed=1)
    pipeline = DPRagPipeline(10.0, seed=2)
    with pytest.raises(ValueError, match="positive and finite"):
        retrieval.rank(ITEMS, epsilon=epsilon)
    with pytest.raises(ValueError, match="positive and finite"):
        pipeline.release_score(0.5, epsilon=epsilon)


def test_the_ledger_refuses_to_store_a_non_finite_number(tmp_path: Path) -> None:
    """The adapter checks numbers itself, whoever calls it."""
    ledger = _created(tmp_path)

    def admit_all(_candidate: tuple[AccountantEntry, ...]) -> None:
        """Admit every candidate."""

    with pytest.raises(BudgetLedgerError, match="not finite and non-negative"):
        ledger.append_checked(_entry(epsilon=math.nan), admit_all)
    assert ledger.entries() == ()


# --- what the chain detects -----------------------------------------


def _rewrite(ledger: JsonlBudgetLedger, lines: list[str]) -> None:
    """Replace the ledger file's lines."""
    ledger.path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def _forged(previous_tag: str, body: dict[str, object]) -> str:
    """Return a line correctly tagged under the test secret."""
    line, _ = ledger_module._line(SECRET, previous_tag, body)
    return line


def test_a_tampered_line_refuses_the_replay(tmp_path: Path) -> None:
    """Lowering a recorded ε breaks the chain."""
    ledger = _created(tmp_path)
    _accountant(ledger).charge(_entry())
    lines = _lines(ledger)
    record = json.loads(lines[1])
    record["epsilon"] = repr(0.0)
    _rewrite(ledger, [lines[0], json.dumps(record)])

    with pytest.raises(BudgetLedgerError, match="line 2 fails the ledger's integrity"):
        _accountant(ledger)


def test_a_deleted_middle_line_is_detected(tmp_path: Path) -> None:
    """Every tag covers the one before it."""
    ledger = _created(tmp_path)
    accountant = _accountant(ledger)
    for _ in range(3):
        accountant.charge(_entry())
    lines = _lines(ledger)
    _rewrite(ledger, [lines[0], lines[1], lines[3]])

    with pytest.raises(BudgetLedgerError, match="integrity"):
        ledger.entries()


def test_a_cut_tail_is_not_detected(tmp_path: Path) -> None:
    """The documented limit: removing whole lines from the end still verifies."""
    ledger = _created(tmp_path)
    accountant = _accountant(ledger)
    for _ in range(3):
        accountant.charge(_entry())
    _rewrite(ledger, _lines(ledger)[:2])

    assert len(ledger.entries()) == 1


def test_a_torn_last_line_is_refused(tmp_path: Path) -> None:
    """A crash mid-write leaves a torn line, which is never skipped."""
    ledger = _created(tmp_path)
    _accountant(ledger).charge(_entry())
    text = ledger.path.read_text(encoding="utf-8")
    ledger.path.write_text(text + '{"kind":"entry"', encoding="utf-8")

    with pytest.raises(BudgetLedgerError, match="torn line"):
        ledger.entries()


def test_an_empty_file_is_refused(tmp_path: Path) -> None:
    """An emptied ledger is not an empty budget."""
    ledger = _created(tmp_path)
    ledger.path.write_text("", encoding="utf-8")

    with pytest.raises(BudgetLedgerError, match="is empty"):
        ledger.entries()


def test_a_ledger_copied_to_another_tenant_is_refused(tmp_path: Path) -> None:
    """The header names its own corpus and tenant."""
    store = _store(tmp_path)
    ledger = _created(tmp_path)
    target = store.path_for(corpus_id=CORPUS, tenant_id="tenant-b")
    target.write_bytes(ledger.path.read_bytes())

    with pytest.raises(BudgetLedgerError, match="belongs to corpus"):
        store.open(corpus_id=CORPUS, tenant_id="tenant-b")


def test_a_ledger_copied_to_another_corpus_is_refused(tmp_path: Path) -> None:
    """The header's corpus is checked, not only its tenant."""
    store = _store(tmp_path)
    ledger = _created(tmp_path)
    target = store.path_for(corpus_id="corpus-b", tenant_id=TENANT)
    target.parent.mkdir(parents=True)
    target.write_bytes(ledger.path.read_bytes())
    named = re.escape(
        f"belongs to corpus {CORPUS!r} and tenant {TENANT!r}, "
        f"not to corpus 'corpus-b' and tenant {TENANT!r}"
    )

    with pytest.raises(BudgetLedgerError, match=named):
        store.open(corpus_id="corpus-b", tenant_id=TENANT)


def test_a_replaced_ledger_is_refused(tmp_path: Path) -> None:
    """A ledger refuses a file that now holds another ledger."""
    store = _store(tmp_path)
    ledger = _created(tmp_path)
    ledger.path.unlink()
    store.create(corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=3.0)

    with pytest.raises(BudgetLedgerError, match="no longer holds ledger"):
        ledger.entries()


def test_a_ledger_replaced_under_a_live_accountant_refuses_the_next_charge(
    tmp_path: Path,
) -> None:
    """Deleting and recreating a ledger cannot reset a live accountant's budget."""
    store = _store(tmp_path)
    ledger = _created(tmp_path)
    accountant = _accountant(ledger)
    accountant.charge(_entry())
    ledger.path.unlink()
    fresh = store.create(corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=3.0)

    with pytest.raises(BudgetLedgerError, match="no longer holds ledger"):
        accountant.charge(_entry())
    assert fresh.entries() == ()
    assert len(_lines(fresh)) == 1


def test_another_secret_cannot_read_the_ledger(tmp_path: Path) -> None:
    """The tags are keyed by the caller's secret."""
    _created(tmp_path)
    other = JsonlBudgetLedgerStore(tmp_path, secret=b"o" * 32)

    with pytest.raises(BudgetLedgerError, match="line 1 fails"):
        other.open(corpus_id=CORPUS, tenant_id=TENANT)


@pytest.mark.parametrize(
    ("line_two", "message"),
    [
        ("not json", "line 2 is not JSON"),
        ("[1, 2]", "line 2 is not a JSON object"),
    ],
    ids=["not JSON", "not an object"],
)
def test_a_line_that_is_not_a_record_is_refused(
    tmp_path: Path, line_two: str, message: str
) -> None:
    """Only tagged JSON objects are ledger lines."""
    ledger = _created(tmp_path)
    _rewrite(ledger, [_lines(ledger)[0], line_two])

    with pytest.raises(BudgetLedgerError, match=message):
        ledger.entries()


def _entry_record(**changes: object) -> dict[str, object]:
    """Return a stored charge with some fields changed."""
    record: dict[str, object] = {
        "kind": "entry",
        "index": 0,
        "label": "q",
        "epsilon": "0.5",
        "delta": "0.0",
        "sensitivity": "0.0",
        "metadata": {},
    }
    record.update(changes)
    return record


@pytest.mark.parametrize(
    ("record", "message"),
    [
        (_entry_record(epsilon="0.50"), "not the exact repr"),
        (_entry_record(epsilon="-0.5"), "not the exact repr"),
        (_entry_record(epsilon="nan"), "not the exact repr"),
        (_entry_record(epsilon="half"), "is not a number"),
        (_entry_record(epsilon=0.5), "is not a stored number"),
        (_entry_record(index=7), "charge 0 is malformed"),
        (_entry_record(metadata={"k": 1}), "charge 0 is malformed"),
        (_entry_record(kind="header"), "charge 0 is malformed"),
    ],
    ids=[
        "padded",
        "negative",
        "NaN",
        "word",
        "bare float",
        "wrong index",
        "metadata value",
        "wrong kind",
    ],
)
def test_a_correctly_tagged_but_malformed_charge_is_refused(
    tmp_path: Path, record: dict[str, object], message: str
) -> None:
    """Even a key holder cannot store an inexact or malformed charge."""
    ledger = _created(tmp_path)
    header_tag = json.loads(_lines(ledger)[0])["tag"]
    _rewrite(ledger, [_lines(ledger)[0], _forged(header_tag, record)])

    with pytest.raises(BudgetLedgerError, match=message):
        ledger.entries()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kind": "entry"}, "is not a ledger header"),
        ({"format": 2}, "is not a ledger header"),
        ({"mode": "weird"}, "header fields are malformed"),
        ({"corpus_id": 7}, "header fields are malformed"),
        ({"max_delta": "-1.0"}, "not the exact repr"),
    ],
    ids=["entry first", "unknown format", "unknown mode", "corpus not text", "bad cap"],
)
def test_a_correctly_tagged_but_malformed_header_is_refused(
    tmp_path: Path, changes: dict[str, object], message: str
) -> None:
    """The first line must be a well-formed header."""
    ledger = _created(tmp_path)
    header = json.loads(_lines(ledger)[0])
    del header["tag"]
    header.update(changes)
    _rewrite(ledger, [_forged("0" * 64, header)])

    with pytest.raises(BudgetLedgerError, match=message):
        _store(tmp_path).open(corpus_id=CORPUS, tenant_id=TENANT)


# --- failure handling and the platform ------------------------------


def test_a_failed_append_refuses_the_charge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the append cannot be made durable, the charge is refused."""
    accountant = _accountant(_created(tmp_path))

    def failing_fsync(_fd: int) -> None:
        """Fail like a full disk."""
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", failing_fsync)

    with pytest.raises(BudgetLedgerError, match="could not record the charge"):
        accountant.charge(_entry())


def test_the_store_refuses_a_platform_without_posix_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without ``fcntl`` the store refuses instead of writing unlocked."""
    monkeypatch.setitem(sys.modules, "fcntl", None)

    with pytest.raises(BudgetLedgerError, match="POSIX file locks"):
        _store(tmp_path)


def test_the_module_imports_without_fcntl() -> None:
    """Nothing on the import path needs ``fcntl``."""
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import director_ai.core.federated_privacy.budget_ledger as m; "
        "print(m.MIN_SECRET_BYTES)"
    )
    env = _child_env()
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "32"


@pytest.mark.parametrize(
    ("build", "error", "message"),
    [
        (
            lambda root: JsonlBudgetLedgerStore(root, secret=b"short"),
            ValueError,
            "32 bytes",
        ),
        (
            lambda root: _store(root).create(
                corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=math.inf
            ),
            ValueError,
            "finite and positive",
        ),
        (
            lambda root: _store(root).create(
                corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=1.0, max_delta=0.0
            ),
            ValueError,
            "max_delta must be finite",
        ),
        (
            lambda root: _store(root).create(
                corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=1.0, mode="weird"
            ),
            ValueError,
            "mode",
        ),
        (
            lambda root: _store(root).create(
                corpus_id="../escape", tenant_id=TENANT, max_epsilon=1.0
            ),
            ValueError,
            "corpus_id must be",
        ),
        (
            lambda root: _store(root).path_for(corpus_id=CORPUS, tenant_id="a/b"),
            ValueError,
            "tenant_id must be",
        ),
        (
            lambda root: DifferentiallyPrivateRetrieval(
                1.0, ledgers=_store(root), corpus_id=""
            ),
            ValueError,
            "names its corpus",
        ),
        (
            lambda root: DPRagPipeline(1.0, ledgers=_store(root), corpus_id=""),
            ValueError,
            "names its corpus",
        ),
    ],
    ids=[
        "short secret",
        "unbounded ledger",
        "zero delta cap",
        "unknown mode",
        "path escape",
        "slash in tenant",
        "retrieval without corpus",
        "pipeline without corpus",
    ],
)
def test_bad_ledger_settings_are_refused(
    tmp_path: Path,
    build: Callable[[Path], object],
    error: type[Exception],
    message: str,
) -> None:
    """Ledger ids, secrets and ceilings are checked before anything is written."""
    with pytest.raises(error, match=message):
        build(tmp_path)


def test_a_second_tenant_in_an_existing_corpus_directory(tmp_path: Path) -> None:
    """Creating beside an existing ledger reuses the corpus directory."""
    store = _store(tmp_path)
    store.create(corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=1.0)
    second = store.create(corpus_id=CORPUS, tenant_id="tenant-b", max_epsilon=1.0)

    assert (
        second.path.parent == store.path_for(corpus_id=CORPUS, tenant_id=TENANT).parent
    )


# --- reporting ------------------------------------------------------


def test_the_default_score_releaser_reports_an_unbounded_memory_budget() -> None:
    """Nothing builds the releaser from configuration, so it says what it is."""
    releaser = DifferentialPrivacyScoreReleaser(epsilon=0.5)
    bounded = DifferentialPrivacyScoreReleaser(
        epsilon=0.5, accountant=PrivacyAccountant(max_epsilon=2.0)
    )

    assert (releaser.bounded, releaser.persistent) == (False, False)
    assert (bounded.bounded, bounded.persistent) == (True, False)


def test_an_in_memory_accountant_reports_itself() -> None:
    """``persistent`` is False without a ledger."""
    accountant = PrivacyAccountant(max_epsilon=1.0)

    assert not accountant.persistent
    assert accountant.bounded


# --- the guard ------------------------------------------------------


def test_production_refuses_dp_components_without_ledgers() -> None:
    """A production budget that resets on restart is no guarantee."""
    guard = ProductionGuard(config=_production_config())

    with pytest.raises(BudgetLedgerError, match="set_dp_budget_ledgers"):
        _ = guard.dp_retrieval
    with pytest.raises(BudgetLedgerError, match="set_dp_budget_ledgers"):
        guard.dp_rag_pipeline()


def test_production_refuses_an_unbounded_pipeline(tmp_path: Path) -> None:
    """Even with ledgers, ``max_epsilon=inf`` guarantees nothing."""
    guard = ProductionGuard(config=_production_config())
    guard.set_dp_budget_ledgers(_store(tmp_path), corpus_id=CORPUS)

    with pytest.raises(ValueError, match="unbounded privacy budget"):
        guard.dp_rag_pipeline(max_epsilon=math.inf)


def test_the_guard_shares_one_ledgered_budget(tmp_path: Path) -> None:
    """With ledgers set, the guard's retrieval and pipeline spend one budget."""
    store = _store(tmp_path)
    store.create(corpus_id=CORPUS, tenant_id=TENANT, max_epsilon=10.0)
    guard = ProductionGuard(config=_production_config())
    guard.set_dp_budget_ledgers(store, corpus_id=CORPUS)

    guard.dp_retrieval.rank(ITEMS, tenant_id=TENANT, epsilon=7.0)
    pipeline = guard.dp_rag_pipeline(max_epsilon=10.0, seed=3)

    assert guard.dp_retrieval.persistent
    assert pipeline.remaining(TENANT) == 3.0
    with pytest.raises(DPBudgetExceededError):
        pipeline.rank(ITEMS, tenant_id=TENANT, epsilon=4.0)


def test_setting_ledgers_replaces_an_in_memory_retrieval(tmp_path: Path) -> None:
    """A retrieval built before the ledgers is not kept."""
    guard = ProductionGuard()
    before = guard.dp_retrieval
    guard.set_dp_budget_ledgers(_store(tmp_path), corpus_id=CORPUS)

    assert not before.persistent
    assert guard.dp_retrieval is not before
    assert guard.dp_retrieval.persistent


def test_the_guard_refuses_a_bad_corpus_id(tmp_path: Path) -> None:
    """The corpus id names a directory, so it follows the tenant id rule."""
    with pytest.raises(ValueError, match="corpus_id must be"):
        ProductionGuard().set_dp_budget_ledgers(_store(tmp_path), corpus_id="a/b")


def test_without_production_mode_the_guard_still_runs_in_memory() -> None:
    """Library and development use keeps working, and says so."""
    guard = ProductionGuard()

    assert not guard.dp_retrieval.persistent
    assert not guard.dp_rag_pipeline(max_epsilon=math.inf).persistent
