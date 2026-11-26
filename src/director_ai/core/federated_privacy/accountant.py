# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — PrivacyAccountant

"""Track the cumulative ``(ε, δ)`` budget spent across queries.

Two composition modes:

* **Basic** (default) — sum the per-query ``ε`` and ``δ`` values.
  Tight for small query counts; conservative beyond that.
* **Advanced** — Dwork-Rothblum-Vadhan bound: for ``k``
  applications of an ``ε_0``-DP mechanism, the composition
  satisfies ``(ε, δ)``-DP with
  ``ε = √(2k · ln(1/δ_add)) · ε_0 + k · ε_0 · (e^{ε_0} − 1)``
  for any ``δ_add > 0``. The accountant exposes the advanced
  bound via :meth:`epsilon_advanced` so callers can swap between
  tight-low-k and tight-high-k regimes. The bound costs ``δ_add``:
  ``k`` mechanisms of ``(ε_0, δ_0)`` compose to ``k · δ_0 + δ_add``,
  and the accountant charges that ``δ_add`` whenever it applies the
  bound.

Every ``ε`` and ``δ`` must be finite. A ``NaN`` compares false with
everything, so one ``NaN`` charge would have let every later charge
through.

Persistence. On its own the accountant keeps its entries in memory, so
a restart or a second replica starts again at zero and reports
``persistent=False``. Given a :class:`BudgetLedger`, it replays the
ledger when it is built and admits each charge inside the ledger's
:meth:`BudgetLedger.append_checked`. That method checks the charge and
appends it under the ledger's lock, so accountants in several processes
over one ledger share one budget. The local adapter is
:class:`~director_ai.core.federated_privacy.budget_ledger.JsonlBudgetLedgerStore`.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

_logger = logging.getLogger(__name__)

try:
    from backfire_kernel import rust_sum_f64

    _RUST_ACCOUNTANT = True
except Exception:  # pragma: no cover - mandatory dependency
    _RUST_ACCOUNTANT = True

    def rust_sum_f64(_values: list[float]) -> float:
        """Report that the Rust floating-point sum helper is unavailable."""
        raise RuntimeError("backfire_kernel rust_sum_f64 is unavailable")


COMPOSITION_MODES = ("basic", "advanced")
"""The composition modes an accountant and a ledger header accept."""


@dataclass(frozen=True)
class AccountantEntry:
    """One recorded query."""

    label: str
    epsilon: float
    delta: float
    sensitivity: float = 0.0
    metadata: dict[str, str] = field(default_factory=dict)


class BudgetLedgerError(RuntimeError):
    """A budget ledger is missing, damaged, or does not fit its accountant."""


@dataclass(frozen=True)
class BudgetLedgerHeader:
    """What a budget ledger was created for, fixed when it was created.

    One ledger holds the budget of one tenant over one protected corpus.
    ``tenant_id=""`` is the default namespace, never a wildcard. The mode
    and the ceilings are fixed: an accountant whose own settings differ is
    refused.
    """

    ledger_id: str
    corpus_id: str
    tenant_id: str
    mode: str
    max_epsilon: float
    max_delta: float | None


class BudgetLedger(Protocol):
    """Durable, append-only storage of one budget's charges."""

    @property
    def header(self) -> BudgetLedgerHeader:
        """Return what the ledger was created for."""
        ...

    def entries(self) -> tuple[AccountantEntry, ...]:
        """Return every charge recorded so far, verified."""
        ...

    def append_checked(
        self,
        entry: AccountantEntry,
        admit: Callable[[tuple[AccountantEntry, ...]], None],
    ) -> tuple[AccountantEntry, ...]:
        """Admit and record one charge under the ledger's exclusive lock.

        Holding the lock, the ledger re-reads every recorded charge, calls
        ``admit`` with them plus ``entry`` (``admit`` raises to refuse), then
        appends ``entry`` durably. It returns all charges including ``entry``.
        A failed append raises, so the charge is refused.
        """
        ...


class BudgetLedgerStore(Protocol):
    """Opens the ledger of one tenant's budget over one corpus."""

    def open(self, *, corpus_id: str, tenant_id: str) -> BudgetLedger:
        """Return the existing ledger; refuse when there is none."""
        ...


class PrivacyAccountant:
    """Thread-safe cumulative ``(ε, δ)`` tracker.

    Parameters
    ----------
    max_epsilon :
        Budget ceiling. :meth:`charge` raises when the next entry
        would cross this value under the active composition mode.
    max_delta :
        Optional ``δ`` ceiling. ``None`` means no δ cap (common
        for pure-ε deployments).
    mode :
        ``"basic"`` or ``"advanced"``. Without a ledger it can be
        switched at any time via :meth:`use_basic` /
        :meth:`use_advanced`; both bounds hold for the same charges.
        A ledger fixes it.
    ledger :
        Optional durable ledger. Its header must match ``max_epsilon``,
        ``max_delta`` and ``mode``. Its charges are replayed when the
        accountant is built, every read refreshes from it, and every
        charge is admitted under its lock. ``None`` keeps the budget in
        memory only.
    """

    def __init__(
        self,
        *,
        max_epsilon: float,
        max_delta: float | None = None,
        mode: str = "basic",
        ledger: BudgetLedger | None = None,
    ) -> None:
        if not max_epsilon > 0:
            raise ValueError("max_epsilon must be positive")
        if max_delta is not None and not max_delta > 0:
            raise ValueError("max_delta must be positive when supplied")
        if mode not in COMPOSITION_MODES:
            raise ValueError("mode must be 'basic' or 'advanced'")
        self._max_epsilon = max_epsilon
        self._max_delta = max_delta
        self._mode = mode
        self._lock = threading.Lock()
        self._entries: list[AccountantEntry] = []
        self._ledger = ledger
        if ledger is not None:
            header = ledger.header
            if (header.mode, header.max_epsilon, header.max_delta) != (
                mode,
                max_epsilon,
                max_delta,
            ):
                raise BudgetLedgerError(
                    f"ledger {header.ledger_id} was created with mode="
                    f"{header.mode!r}, max_epsilon={header.max_epsilon!r} and "
                    f"max_delta={header.max_delta!r}; this accountant asks for "
                    f"mode={mode!r}, max_epsilon={max_epsilon!r} and "
                    f"max_delta={max_delta!r}"
                )
            self._entries = list(ledger.entries())

    @property
    def mode(self) -> str:
        """Return the active composition mode."""
        with self._lock:
            return self._mode

    @property
    def persistent(self) -> bool:
        """Return whether charges survive a restart, through a ledger."""
        return self._ledger is not None

    @property
    def bounded(self) -> bool:
        """Return whether the ``ε`` ceiling is finite."""
        return math.isfinite(self._max_epsilon)

    def use_basic(self) -> None:
        """Switch subsequent projections to basic composition."""
        self._switch("basic")

    def use_advanced(self) -> None:
        """Switch subsequent projections to advanced composition."""
        self._switch("advanced")

    def _switch(self, mode: str) -> None:
        """Set the mode; a ledger refuses any mode but its own."""
        with self._lock:
            if self._ledger is not None and mode != self._ledger.header.mode:
                raise BudgetLedgerError(
                    f"ledger {self._ledger.header.ledger_id} fixes the "
                    f"composition mode to {self._ledger.header.mode!r}"
                )
            self._mode = mode

    def charge(self, entry: AccountantEntry) -> None:
        """Record an accountant entry.

        Raises :class:`ValueError` when ``ε`` or ``δ`` is negative or not
        finite, or when the post-charge total would exceed the configured
        budget under the active composition mode. With a ledger, the check
        and the append happen under the ledger's lock, against every charge
        any accountant has recorded there.
        """
        if not (math.isfinite(entry.epsilon) and math.isfinite(entry.delta)):
            raise ValueError("entry epsilon / delta must be finite")
        if entry.epsilon < 0 or entry.delta < 0:
            raise ValueError("entry epsilon / delta must be non-negative")
        with self._lock:
            if self._ledger is None:
                self._admit((*self._entries, entry), entry.label)
                self._entries.append(entry)
                return

            def admit(candidate: tuple[AccountantEntry, ...]) -> None:
                """Refuse ``candidate`` when it exceeds a ceiling."""
                self._admit(candidate, entry.label)

            self._entries = list(self._ledger.append_checked(entry, admit))

    def _admit(self, candidate: tuple[AccountantEntry, ...], label: str) -> None:
        """Raise :class:`ValueError` when ``candidate`` exceeds a ceiling."""
        projected_epsilon = self._project_epsilon(list(candidate))
        projected_delta = self._project_delta(list(candidate))
        if projected_epsilon > self._max_epsilon:
            raise ValueError(
                f"charging {label!r} would push epsilon to "
                f"{projected_epsilon:.4f} > {self._max_epsilon:.4f}"
            )
        if self._max_delta is not None and projected_delta > self._max_delta:
            raise ValueError(
                f"charging {label!r} would push delta to "
                f"{projected_delta:.4e} > {self._max_delta:.4e}"
            )

    def _current(self) -> list[AccountantEntry]:
        """Return the entries, refreshed from the ledger when there is one."""
        if self._ledger is not None:
            self._entries = list(self._ledger.entries())
        return self._entries

    def cumulative_epsilon(self) -> float:
        """Return the projected cumulative ``ε`` under the active mode."""
        with self._lock:
            return self._project_epsilon(self._current())

    def cumulative_delta(self) -> float:
        """Return the projected cumulative ``δ`` under the active mode.

        That is the entries' ``δ``, plus the ``δ_add`` of the advanced bound
        whenever the accountant applies that bound.
        """
        with self._lock:
            return self._project_delta(self._current())

    def entries(self) -> tuple[AccountantEntry, ...]:
        """Return an immutable snapshot of recorded entries."""
        with self._lock:
            return tuple(self._current())

    def epsilon_advanced(self, *, target_delta: float) -> float:
        """Compute the advanced-composition ``ε``.

        Raises :class:`ValueError` when the entries are not all
        identical in ``ε`` (advanced composition requires
        homogeneous mechanisms — callers wanting heterogeneous
        bounds fall back to the RDP / zCDP accountants which are
        out of scope here).
        """
        if not 0.0 < target_delta < 1.0:
            raise ValueError("target_delta must be in (0, 1)")
        with self._lock:
            entries = tuple(self._entries)
        if not entries:
            return 0.0
        eps_values = {e.epsilon for e in entries}
        if len(eps_values) != 1:
            raise ValueError(
                "advanced composition requires homogeneous epsilon "
                "across charged entries"
            )
        eps_0 = next(iter(eps_values))
        k = len(entries)
        return _advanced_epsilon(eps_0=eps_0, k=k, delta_add=target_delta)

    def _project_epsilon(self, entries: list[AccountantEntry]) -> float:
        if not self._applies_advanced_bound(entries):
            return _sum_float([e.epsilon for e in entries])
        return _advanced_epsilon(
            eps_0=entries[0].epsilon, k=len(entries), delta_add=self._delta_add()
        )

    def _project_delta(self, entries: list[AccountantEntry]) -> float:
        total = _sum_float([e.delta for e in entries])
        if self._applies_advanced_bound(entries):
            return _sum_float([total, self._delta_add()])
        return total

    def _applies_advanced_bound(self, entries: list[AccountantEntry]) -> bool:
        """Return whether the projection uses the advanced bound.

        It does in advanced mode over homogeneous, non-zero ``ε``. A zero
        ``ε_0`` composes to zero without spending any ``δ_add``.
        """
        if self._mode != "advanced" or not entries:
            return False
        eps_values = {e.epsilon for e in entries}
        return len(eps_values) == 1 and next(iter(eps_values)) != 0.0

    def _delta_add(self) -> float:
        """Return the auxiliary ``δ`` the advanced bound costs.

        Half of ``max_delta``, or ``1e-9`` without a ``δ`` cap, so the
        projected ``ε`` stays comparable to ``max_epsilon``.
        """
        return (self._max_delta / 2.0) if self._max_delta else 1e-9


def _advanced_epsilon(*, eps_0: float, k: int, delta_add: float) -> float:
    """Dwork-Rothblum-Vadhan advanced composition bound."""
    if eps_0 == 0.0:
        return 0.0
    return math.sqrt(2.0 * k * math.log(1.0 / delta_add)) * eps_0 + k * eps_0 * (
        math.exp(eps_0) - 1.0
    )


def _sum_float(values: list[float]) -> float:
    if not values:
        return 0.0
    if _RUST_ACCOUNTANT:
        try:
            return float(rust_sum_f64(values))
        except Exception as exc:
            _logger.debug(
                "Rust privacy-accountant sum unavailable; using Python fallback: %s",
                exc,
            )
    return sum(values)
