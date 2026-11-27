# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — ClimateFEVER claim labels for the Forge demo
"""Map a ClimateFEVER claim label to the Forge demo's binary label.

ClimateFEVER stores ``claim_label`` as an index into its class names. This
module holds the mapping on its own, with no machine-learning dependency, so
that it can be imported and tested where the demo's training stack is absent.
"""

from __future__ import annotations

from collections.abc import Sequence

SUPPORTED_LABEL = "SUPPORTS"
"""The ClimateFEVER class that counts as supported; every other class is not."""


def binary_claim_label(claim_label: object, names: Sequence[str]) -> int:
    """Return 1 for a supported ClimateFEVER claim and 0 for any other class.

    The dataset stores ``claim_label`` as an index into its class ``names``
    (``SUPPORTS``, ``REFUTES``, ``NOT_ENOUGH_INFO``, ``DISPUTED``); a label
    given by its name is accepted too.

    Raises
    ------
    TypeError
        If the label is neither an index nor a name.
    ValueError
        If the index is outside the classes or the name is not one of them.
    """
    if isinstance(claim_label, bool) or not isinstance(claim_label, int | str):
        raise TypeError(f"ClimateFEVER label {claim_label!r} is not an index or a name")
    if isinstance(claim_label, int):
        if not 0 <= claim_label < len(names):
            raise ValueError(
                f"ClimateFEVER label {claim_label} is outside its {len(names)} classes"
            )
        name = names[claim_label]
    elif claim_label in names:
        name = claim_label
    else:
        raise ValueError(
            f"ClimateFEVER label {claim_label!r} is not one of {list(names)}"
        )
    return 1 if name == SUPPORTED_LABEL else 0
