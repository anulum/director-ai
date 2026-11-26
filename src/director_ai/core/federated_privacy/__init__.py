# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — federated privacy-preserving sharing

"""Expose differential privacy and secret-sharing helpers.

Three layers:

* :class:`LaplaceMechanism` — adds calibrated Laplace noise to a
  numeric query so the released value obeys an ``ε``-differential
  privacy guarantee against the caller's declared
  ``sensitivity``. Also ships a :class:`GaussianMechanism` for
  ``(ε, δ)``-DP.
* :class:`SecretShare` + :class:`SecureAggregator` — additive
  secret sharing over a prime modulus. Each party splits its
  value into ``n`` random shares that sum (modulo ``p``) back
  to the original; the aggregator sums the per-party shares
  componentwise and the reconstruction gives the multi-party
  total without any single party seeing another's contribution.
* :class:`PrivacyAccountant` — tracks the cumulative ``(ε, δ)``
  budget across queries. Simple composition is the default; an
  ``advanced=True`` mode applies the Dwork-Rothblum-Vadhan bound
  for a tighter budget at larger query counts.
* :class:`BudgetLedger` and :class:`BudgetLedgerStore` — the port
  through which an accountant keeps its budget across restarts and
  replicas, one ledger per tenant per corpus;
  :class:`JsonlBudgetLedgerStore` is the local, HMAC-chained adapter.
* :class:`RenyiAccountant` — Rényi-DP accounting for tight
  composition of the Gaussian mechanism (DP decoding / DP score
  release), tracking RDP at a grid of orders and converting to
  ``(ε, δ)``-DP via the Mironov (2017) bound.

High-level helpers:

* :class:`FederatedCounter` — DP-noised count aggregation across
  tenants with a per-tenant ε draw.
* :class:`FederatedHistogram` — DP-noised histogram over a fixed
  category set, composing counts via the Laplace mechanism and
  the accountant.
"""

from .accountant import (
    AccountantEntry,
    BudgetLedger,
    BudgetLedgerError,
    BudgetLedgerHeader,
    BudgetLedgerStore,
    PrivacyAccountant,
)
from .aggregator import FederatedCounter, FederatedHistogram
from .budget_ledger import JsonlBudgetLedger, JsonlBudgetLedgerStore
from .mechanisms import GaussianMechanism, LaplaceMechanism
from .rdp_accountant import DPGuarantee, RenyiAccountant, gaussian_rdp
from .score_release import DifferentialPrivacyScoreReleaser, PrivacyScoreRelease
from .secret_sharing import SecretShare, SecureAggregator, ShareError
from .shamir import (
    ShamirShare,
    shamir_reconstruct,
    shamir_split,
    shamir_sum_shares,
)
from .signal_sharing import (
    DEFAULT_SIGNAL_CATEGORIES,
    FederatedSafetySignalAggregator,
    FederatedSafetySignalRelease,
)

__all__ = [
    "AccountantEntry",
    "BudgetLedger",
    "BudgetLedgerError",
    "BudgetLedgerHeader",
    "BudgetLedgerStore",
    "DEFAULT_SIGNAL_CATEGORIES",
    "DPGuarantee",
    "DifferentialPrivacyScoreReleaser",
    "FederatedCounter",
    "FederatedHistogram",
    "FederatedSafetySignalAggregator",
    "FederatedSafetySignalRelease",
    "GaussianMechanism",
    "JsonlBudgetLedger",
    "JsonlBudgetLedgerStore",
    "LaplaceMechanism",
    "PrivacyAccountant",
    "PrivacyScoreRelease",
    "RenyiAccountant",
    "gaussian_rdp",
    "SecretShare",
    "SecureAggregator",
    "ShamirShare",
    "ShareError",
    "shamir_reconstruct",
    "shamir_split",
    "shamir_sum_shares",
]
