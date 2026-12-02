# SPDX-License-Identifier: Apache-2.0
# Commercial licence available
# Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI - Distillation data selection
"""Select training examples and premise-disjoint checkpoint examples."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol, Self

NLI_LABEL_ORDER = ("entailment", "neutral", "contradiction")
SUMM_SOURCES = {
    "halueval_summarization",
    "aggrefact_AggreFact-CNN",
    "aggrefact_AggreFact-XSum",
    "aggrefact_TofuEval-MediaS",
    "aggrefact_TofuEval-MeetB",
}
GENERAL_SOURCES = {
    "halueval_qa",
    "halueval_dialogue",
    "fever",
    "anli_r3",
    "vitaminc",
}


class SelectableDataset(Protocol):
    """The column and indexed-selection operations used by the trainer."""

    def __getitem__(self, column: str) -> Iterable[object]:
        """Return values in dataset order."""

    def __len__(self) -> int:
        """Return the number of rows in the dataset."""

    def select(self, indices: list[int]) -> Self:
        """Return the rows in the supplied order."""

    def with_format(
        self, type: str | None = None, columns: list[str] | None = None
    ) -> Self:
        """Return an independent view using the requested Arrow value format."""

    def iter(self, batch_size: int) -> Iterable[Mapping[str, Iterable[object]]]:
        """Yield consecutive batches of column values in selection order."""


@dataclass(frozen=True)
class CheckpointSelection:
    """Record how the saved evaluation split supplied checkpoint examples."""

    skipped_training_premise_rows: int
    ordered_indices_sha256: str
    ordered_rows_sha256: str


def require_nli_label_order(dataset: object) -> None:
    """Require the canonical ID order when the source declares class names.

    A plain integer column uses the positional contract. Arrow ClassLabel's
    default numeric names preserve that same interpretation.

    Parameters
    ----------
    dataset : object
        A row source that may expose Arrow column metadata in `features`.

    Raises
    ------
    ValueError
        If the declared names disagree with the established NLI class order.
    """
    features = getattr(dataset, "features", None)
    if not isinstance(features, Mapping):
        return
    names = getattr(features.get("label"), "names", None)
    if names is not None and tuple(str(name).casefold() for name in names) not in (
        NLI_LABEL_ORDER,
        ("0", "1", "2"),
    ):
        raise ValueError(
            "NLI label schema must assign 0, 1 and 2 to entailment, neutral and contradiction"
        )


def selected_rows_sha256(dataset: SelectableDataset) -> str:
    """Validate and hash ordered NLI rows as newline-terminated JSON arrays.

    The array fields are premise, hypothesis, label and source. Read plain
    dataset values so the digest does not depend on a tensor format.

    Raises
    ------
    ValueError
        If the declared labels are out of order or a selected label is not
        an integer class ID 0, 1, or 2.
    """
    require_nli_label_order(dataset)
    fields = ("premise", "hypothesis", "label", "source")
    plain = dataset.with_format(None, columns=list(fields))
    digest = hashlib.sha256()
    for batch in plain.iter(batch_size=512):
        for premise, hypothesis, label, source in zip(
            *(batch[field] for field in fields), strict=True
        ):
            if type(label) is not int or not 0 <= label <= 2:
                raise ValueError(
                    "selected NLI labels must be integer class IDs 0, 1, or 2"
                )
            encoded = json.dumps(
                (premise, hypothesis, label, source),
                ensure_ascii=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            digest.update(encoded.encode("ascii"))
            digest.update(b"\n")
    return digest.hexdigest()


def build_subset(
    dataset: SelectableDataset,
    summ_target: int,
    general_target: int,
    seed: int = 42,
) -> SelectableDataset:
    """Build the seeded summarisation-heavy plus general training subset."""
    import numpy as np

    rng = np.random.default_rng(seed)
    sources = np.array(list(dataset["source"]))

    summ_mask = np.isin(sources, list(SUMM_SOURCES))
    summ_idx = np.where(summ_mask)[0]
    if len(summ_idx) == 0:
        raise ValueError("training split must contain a summarisation example")
    if len(summ_idx) < summ_target:
        repeats = summ_target // len(summ_idx) + 1
        summ_idx = np.tile(summ_idx, repeats)[:summ_target]
        rng.shuffle(summ_idx)
    else:
        summ_idx = rng.choice(summ_idx, size=summ_target, replace=False)

    gen_mask = np.isin(sources, list(GENERAL_SOURCES))
    gen_idx = np.where(gen_mask)[0]
    if len(gen_idx) > general_target:
        gen_idx = rng.choice(gen_idx, size=general_target, replace=False)

    all_idx = np.concatenate([summ_idx, gen_idx])
    rng.shuffle(all_idx)
    return dataset.select(all_idx.tolist())


def _premise_key(value: object) -> str:
    """Return the NFKC, case-folded, whitespace-collapsed premise."""
    key = (
        " ".join(unicodedata.normalize("NFKC", value).casefold().split())
        if isinstance(value, str)
        else ""
    )
    if not key:
        raise ValueError("training and checkpoint premises must be nonempty text")
    return key


def select_checkpoint_rows(
    train: SelectableDataset,
    evaluation: SelectableDataset,
    limit: int,
) -> tuple[SelectableDataset, CheckpointSelection]:
    """Select up to the requested number of non-overlapping evaluation rows.

    Match premises across all sources against the actual sampled training
    rows. Preserve saved evaluation order and continue past the original
    prefix as needed. Refuse an empty eligible set before training.
    """
    training_premises = {_premise_key(value) for value in train["premise"]}
    indices: list[int] = []
    skipped = 0
    for index, premise in enumerate(evaluation["premise"]):
        if _premise_key(premise) in training_premises:
            skipped += 1
            continue
        indices.append(index)
        if len(indices) == limit:
            break
    if not indices:
        raise ValueError("no checkpoint rows have premises disjoint from training")

    digest = hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode())
    selected = evaluation.select(indices)
    return selected, CheckpointSelection(
        skipped, digest.hexdigest(), selected_rows_sha256(selected)
    )
