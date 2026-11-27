# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the Forge demo's ClimateFEVER labels
"""The Forge A/B demo turns ClimateFEVER's class indices into binary labels.

ClimateFEVER stores ``claim_label`` as a class index. The demo looked the value
up in a map keyed by class names, so every index missed and every claim was
labelled 0: the demo trained on one class. It now maps the index through the
dataset's class names, and supported claims are labelled 1. The mapping lives in
``tools.climate_fever_labels``, which needs no training dependency.
"""

from __future__ import annotations

import pytest

from tools.climate_fever_labels import binary_claim_label

NAMES = ["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO", "DISPUTED"]


def test_class_indices_give_both_labels() -> None:
    """Index 0 (supported) gives 1; the other three classes give 0."""
    assert [binary_claim_label(index, NAMES) for index in range(4)] == [1, 0, 0, 0]


def test_class_names_are_accepted() -> None:
    """A label given by its name maps the same way."""
    assert [binary_claim_label(name, NAMES) for name in NAMES] == [1, 0, 0, 0]


def test_the_supported_class_is_found_by_name_not_position() -> None:
    """Another class order still labels only the supported class 1."""
    names = ["REFUTES", "SUPPORTS"]
    assert [binary_claim_label(index, names) for index in range(2)] == [0, 1]


@pytest.mark.parametrize("label", [-1, 4])
def test_an_index_outside_the_classes_is_refused(label: int) -> None:
    """An index that names no class is refused."""
    with pytest.raises(ValueError, match="outside its 4 classes"):
        binary_claim_label(label, NAMES)


def test_an_unknown_name_is_refused() -> None:
    """A name that is not a class is refused."""
    with pytest.raises(ValueError, match="not one of"):
        binary_claim_label("TRUE", NAMES)


@pytest.mark.parametrize("label", [None, True, 0.0, b"SUPPORTS"])
def test_a_label_of_another_type_is_refused(label: object) -> None:
    """Only an integer index or a text name is a label."""
    with pytest.raises(TypeError, match="not an index or a name"):
        binary_claim_label(label, NAMES)
