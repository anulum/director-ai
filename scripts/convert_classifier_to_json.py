# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — dataset-type classifier pickle→JSON converter
"""Convert a pinned dataset-type classifier bundle from pickle to safe JSON.

The shipped classifier is a multinomial ``LogisticRegression`` over a
``StandardScaler``, and both reduce to a handful of float arrays. This script
reads a legacy ``.pkl`` bundle, extracts those arrays and writes a pickle-free
JSON artefact. Before writing, it checks that the pure-NumPy reproduction used
at runtime matches scikit-learn's ``predict_proba`` within a tight tolerance on
random inputs. Only the conversion needs scikit-learn; the runtime loader never
imports it.

Unpickling runs code that the file itself names, so the caller pins the input.
The second argument is the SHA-256 of the exact ``.pkl`` bytes. A malformed or
different digest is refused before anything is deserialised.

Usage::

    python -m scripts.convert_classifier_to_json INPUT.pkl SHA256 OUTPUT.json
"""

from __future__ import annotations

import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
"""A NumPy array of 64-bit floats."""

SHA256_HEX = re.compile(r"[0-9a-f]{64}")
"""The only accepted form of a pinned digest: 64 lowercase hexadecimal digits."""

PARITY_TOLERANCE = 1e-9
"""The largest probability difference allowed between scikit-learn and NumPy."""


def _softmax(scores: FloatArray) -> FloatArray:
    """Return the row-wise softmax of a score matrix.

    Parameters
    ----------
    scores : FloatArray
        One row of class scores per sample.

    Returns
    -------
    FloatArray
        Probabilities of the same shape; each row sums to one.
    """
    shifted: FloatArray = scores - np.max(scores, axis=1, keepdims=True)
    exp: FloatArray = np.exp(shifted)
    probabilities: FloatArray = exp / np.sum(exp, axis=1, keepdims=True)
    return probabilities


def _numpy_proba(payload: dict[str, object], x: FloatArray) -> FloatArray:
    """Reproduce scikit-learn's ``predict_proba`` from the JSON payload in NumPy.

    Parameters
    ----------
    payload : dict[str, object]
        The JSON payload, with the scaler and classifier arrays.
    x : FloatArray
        One row of raw features per sample.

    Returns
    -------
    FloatArray
        One row of class probabilities per sample.
    """
    mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
    scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
    coef = np.asarray(payload["coef"], dtype=np.float64)
    intercept = np.asarray(payload["intercept"], dtype=np.float64)
    scaled: FloatArray = (x - mean) / scale
    scores: FloatArray = scaled @ coef.T + intercept
    if coef.shape[0] == 1:
        positive: FloatArray = 1.0 / (1.0 + np.exp(-scores))
        binary: FloatArray = np.hstack([1.0 - positive, positive])
        return binary
    return _softmax(scores)


def _pinned_bytes(pkl_path: Path, expected_sha256: str) -> bytes:
    """Read the bundle and return its bytes only when they have the pinned digest.

    Parameters
    ----------
    pkl_path : Path
        The legacy pickle bundle.
    expected_sha256 : str
        The SHA-256 the caller pins for the exact file bytes.

    Returns
    -------
    bytes
        The file's bytes, whose digest equals ``expected_sha256``.

    Raises
    ------
    SystemExit
        If the pinned digest is malformed or the bytes have another digest.
        Nothing has been deserialised at that point.
    """
    if SHA256_HEX.fullmatch(expected_sha256) is None:
        raise SystemExit(
            "the pinned sha256 must be 64 lowercase hexadecimal digits, "
            f"not {expected_sha256!r}"
        )
    raw = pkl_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise SystemExit(
            f"refused {pkl_path}: its sha256 {actual} is not the pinned "
            f"{expected_sha256}; nothing was deserialised"
        )
    return raw


def convert(pkl_path: Path, expected_sha256: str, json_path: Path) -> dict[str, object]:
    """Convert one pinned pickle bundle into the runtime's JSON artefact.

    Parameters
    ----------
    pkl_path : Path
        The legacy bundle holding ``classifier``, ``scaler`` and
        ``feature_cols``, with optional ``mode``, ``label_names``,
        ``dataset_thresholds`` and ``confidence_gate``.
    expected_sha256 : str
        The SHA-256 of the exact bundle bytes.
    json_path : Path
        Where the JSON artefact is written, only after the parity check.

    Returns
    -------
    dict[str, object]
        The payload written to ``json_path``.

    Raises
    ------
    SystemExit
        If the digest is refused, or the NumPy reproduction differs from
        scikit-learn by more than ``PARITY_TOLERANCE``.
    """
    bundle = pickle.loads(_pinned_bytes(pkl_path, expected_sha256))
    classifier = bundle["classifier"]
    scaler = bundle["scaler"]
    feature_cols = [str(column) for column in bundle["feature_cols"]]
    payload: dict[str, object] = {
        "format": "director.dataset_type_classifier.v1",
        "model": "multinomial_logistic_regression",
        "mode": bundle.get("mode", "binary"),
        "feature_cols": feature_cols,
        "classes": [int(label) for label in classifier.classes_],
        "coef": classifier.coef_.tolist(),
        "intercept": classifier.intercept_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "label_names": bundle.get("label_names"),
        "dataset_thresholds": bundle.get("dataset_thresholds"),
        "confidence_gate": float(bundle.get("confidence_gate", 0.5)),
    }

    samples = np.random.default_rng(0).normal(size=(256, len(feature_cols)))
    expected = np.asarray(
        classifier.predict_proba(scaler.transform(samples)), dtype=np.float64
    )
    max_err = float(np.max(np.abs(expected - _numpy_proba(payload, samples))))
    if max_err > PARITY_TOLERANCE:
        raise SystemExit(f"parity check failed: max |Δproba| = {max_err:.2e}")
    print(f"parity OK: max |Δproba| = {max_err:.2e} over {len(samples)} samples")

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {json_path} ({json_path.stat().st_size} bytes)")
    return payload


def main(argv: list[str]) -> None:
    """Convert the bundle the arguments name and pin.

    Parameters
    ----------
    argv : list[str]
        The input ``.pkl`` path, its SHA-256 and the output JSON path.

    Raises
    ------
    SystemExit
        On another number of arguments, a refused digest or a failed parity
        check.
    """
    if len(argv) != 3:
        raise SystemExit(
            "usage: python -m scripts.convert_classifier_to_json "
            "<input.pkl> <sha256> <output.json>"
        )
    convert(Path(argv[0]), argv[1], Path(argv[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
