# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — distillation dataset protocol tests
"""The distillation dataset keeps the map-style protocol without torch's base.

``DataLoader`` treats any object that is not an iterable dataset as map-style and
needs only ``__len__`` and ``__getitem__``. The trainer's dataset no longer
subclasses torch's ``Dataset``, so these tests pin that protocol, and they run
without torch: the script imports without the heavy stack, and the two torch
calls ``__getitem__`` makes are served by a stand-in.
"""

from __future__ import annotations

import importlib
from types import ModuleType, SimpleNamespace
from typing import Protocol

import pytest


def _load_script() -> ModuleType:
    """Import the trainer from the ``training`` package, with or without torch."""
    return importlib.import_module("training.train_distillation")


class _Squeezable:
    """A tokenizer output that records the axis it was squeezed on."""

    def __init__(self, name: str) -> None:
        """Remember which field this stands for."""
        self.name = name

    def squeeze(self, axis: int) -> tuple[str, int]:
        """Return the field name and the squeezed axis."""
        return (self.name, axis)


class _Tokenizer:
    """A stand-in tokenizer whose every output names its model."""

    def __init__(self, model: str) -> None:
        """Remember the model, ``teacher`` or ``student``, this tokenizer serves."""
        self.model = model

    def __call__(
        self,
        premise: str,
        hypothesis: str,
        **_options: object,
    ) -> dict[str, _Squeezable]:
        """Encode a pair as two squeezable fields prefixed with the model."""
        return {
            "input_ids": _Squeezable(f"{self.model}:ids:{premise}|{hypothesis}"),
            "attention_mask": _Squeezable(f"{self.model}:mask"),
        }


_ROWS = [
    {"premise": "p0", "hypothesis": "h0", "label": 1},
    {"premise": "p1", "hypothesis": "h1", "label": 0},
]


class _MapStyle(Protocol):
    """The map-style protocol ``DataLoader`` relies on."""

    def __len__(self) -> int:
        """Return the number of items."""
        ...

    def __getitem__(self, idx: int) -> dict[str, object]:
        """Return the item at ``idx``."""
        ...


def _dataset(module: ModuleType) -> _MapStyle:
    """Build the dataset over two rows with distinct teacher and student tokenizers."""
    dataset: _MapStyle = module.DistillationDataset(
        _ROWS, _Tokenizer("teacher"), _Tokenizer("student"), 16
    )
    return dataset


def test_the_dataset_does_not_subclass_torch_dataset() -> None:
    """The class stands alone; the protocol, not a base class, is the contract."""
    module = _load_script()

    assert module.DistillationDataset.__bases__ == (object,)


def test_len_counts_the_rows() -> None:
    """``len()`` is the number of rows."""
    dataset = _dataset(_load_script())

    assert len(dataset) == 2


def test_getitem_returns_both_encodings_and_the_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each encoding comes from its own model's tokenizer, never the other's.

    The two stand-ins differ in every output, so a crossed teacher and student
    encoding fails here.
    """
    module = _load_script()
    monkeypatch.setitem(
        module.__dict__,
        "torch",
        SimpleNamespace(
            tensor=lambda value, dtype: ("tensor", value, dtype), long="long"
        ),
    )
    dataset = _dataset(module)

    item = dataset[1]

    assert item == {
        "t_input_ids": ("teacher:ids:p1|h1", 0),
        "t_attention_mask": ("teacher:mask", 0),
        "s_input_ids": ("student:ids:p1|h1", 0),
        "s_attention_mask": ("student:mask", 0),
        "label": ("tensor", 0, "long"),
    }


def test_getitem_past_the_end_raises_index_error() -> None:
    """Indexing past the last row raises ``IndexError``, as a sequence does."""
    dataset = _dataset(_load_script())

    with pytest.raises(IndexError):
        dataset[2]
