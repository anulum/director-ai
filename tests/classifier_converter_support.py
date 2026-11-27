# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — picklable stand-ins for the classifier converter tests
"""Picklable stand-ins for a fitted scaler and logistic regression.

The converter reads a pickle bundle of a fitted ``StandardScaler`` and
``LogisticRegression``. These classes carry the same fitted attributes and
methods, so a test can write a real bundle without scikit-learn. They live in
an importable module so that ``pickle`` can find them by name when it loads.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
"""A NumPy array of 64-bit floats."""


class Scaler:
    """A fitted scaler: per-feature mean and scale, and its transform.

    Parameters
    ----------
    mean : list[float]
        The per-feature mean.
    scale : list[float]
        The per-feature scale.
    """

    def __init__(self, mean: list[float], scale: list[float]) -> None:
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.scale_ = np.asarray(scale, dtype=np.float64)

    def transform(self, x: FloatArray) -> FloatArray:
        """Standardise each feature column.

        Parameters
        ----------
        x : FloatArray
            One row of raw features per sample.

        Returns
        -------
        FloatArray
            The standardised rows.
        """
        scaled: FloatArray = (x - self.mean_) / self.scale_
        return scaled


class Classifier:
    """A fitted logistic regression: classes, coefficients and probabilities.

    One coefficient row is the binary model: the probability of the second
    class is the logistic function of the score. Several rows form the
    multinomial model, a softmax over the rows.

    Parameters
    ----------
    classes : list[int]
        The class labels.
    coef : list[list[float]]
        One coefficient row per class, or one row for a binary model.
    intercept : list[float]
        One intercept per coefficient row.
    offset : float
        Added to every probability, so a test can break parity on purpose.
    """

    def __init__(
        self,
        classes: list[int],
        coef: list[list[float]],
        intercept: list[float],
        offset: float = 0.0,
    ) -> None:
        self.classes_ = np.asarray(classes)
        self.coef_ = np.asarray(coef, dtype=np.float64)
        self.intercept_ = np.asarray(intercept, dtype=np.float64)
        self.offset = offset

    def predict_proba(self, x: FloatArray) -> FloatArray:
        """Return the class probabilities of standardised rows.

        Parameters
        ----------
        x : FloatArray
            One row of standardised features per sample.

        Returns
        -------
        FloatArray
            One row of class probabilities per sample, in class order.
        """
        scores: FloatArray = x @ self.coef_.T + self.intercept_
        if self.coef_.shape[0] == 1:
            second = [[1.0 / (1.0 + float(np.exp(-row[0])))] for row in scores]
            first = [[1.0 - row[0]] for row in second]
            binary: FloatArray = np.asarray(
                [a + b for a, b in zip(first, second, strict=True)], dtype=np.float64
            )
            return binary + self.offset
        rows: list[list[float]] = []
        for row in scores:
            weights = [float(np.exp(value - max(row))) for value in row]
            rows.append([weight / sum(weights) for weight in weights])
        multinomial: FloatArray = np.asarray(rows, dtype=np.float64)
        return multinomial + self.offset


class LoadWitness:
    """An object whose unpickling creates a directory.

    A refused bundle that holds one leaves no directory behind, which shows
    that nothing was deserialised.

    Parameters
    ----------
    marker : Path
        The directory that loading creates.
    """

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[str]]:
        """Tell pickle to call ``os.mkdir(marker)`` when it loads this object.

        Returns
        -------
        tuple[object, tuple[str]]
            The callable and its arguments.
        """
        return (os.mkdir, (str(self.marker),))
