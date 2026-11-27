# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — the classifier converter deserialises only a pinned bundle
"""The classifier converter unpickles only the bytes whose digest the caller pins.

``scripts/convert_classifier_to_json.py`` used to unpickle whatever path it was
given, and unpickling runs code that the file names. It now takes the SHA-256
of the exact bundle bytes and refuses a malformed or different digest before
deserialising. A refused bundle that holds a load witness leaves no directory
behind. The same bytes, pinned, load and create it. A pinned bundle of a
binary or a multinomial model converts with NumPy parity, and the runtime
loader gives the same probabilities. A bundle whose probabilities differ is refused before
anything is written.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from director_ai.core.scoring.meta_classifier import DatasetTypeClassifier
from scripts.convert_classifier_to_json import convert, main
from tests.classifier_converter_support import Classifier, LoadWitness, Scaler

FEATURES = ["length", "overlap", "negation"]
OTHER_DIGEST = "0" * 64
SCALER = Scaler([0.5, -1.0, 2.0], [1.5, 0.5, 3.0])


def _write(path: Path, value: object) -> str:
    """Pickle ``value`` to ``path`` and return the SHA-256 of the bytes.

    Parameters
    ----------
    path : Path
        The bundle file to write.
    value : object
        The object to pickle.

    Returns
    -------
    str
        The lowercase hexadecimal digest of the written bytes.
    """
    data = pickle.dumps(value)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _bundle(classifier: Classifier) -> dict[str, object]:
    """Return a converter bundle around ``classifier``.

    Parameters
    ----------
    classifier : Classifier
        The fitted stand-in model.

    Returns
    -------
    dict[str, object]
        The bundle, with a scaler, the feature columns and the optional keys.
    """
    return {
        "classifier": classifier,
        "scaler": SCALER,
        "feature_cols": FEATURES,
        "mode": "dataset_type" if classifier.coef_.shape[0] > 1 else "binary",
        "label_names": ["summarization", "qa", "dialogue"],
        "dataset_thresholds": {"qa": 0.4},
        "confidence_gate": 0.6,
    }


MULTINOMIAL = Classifier(
    [0, 1, 2],
    [[0.2, -0.4, 1.1], [-0.7, 0.3, 0.05], [0.9, 0.1, -0.6]],
    [0.1, -0.2, 0.05],
)
BINARY = Classifier([0, 1], [[1.2, -0.8, 0.3]], [-0.25])


def test_another_digest_is_refused_before_anything_is_loaded(tmp_path: Path) -> None:
    """A well-formed but different digest refuses the bundle unread."""
    marker = tmp_path / "loaded"
    source = tmp_path / "bundle.pkl"
    output = tmp_path / "out.json"
    _write(source, LoadWitness(marker))
    with pytest.raises(SystemExit, match="is not the pinned"):
        convert(source, OTHER_DIGEST, output)
    assert not marker.exists()
    assert not output.exists()


def test_the_pinned_digest_is_what_lets_the_bytes_load(tmp_path: Path) -> None:
    """The same witness bytes, pinned, are unpickled and create the directory."""
    marker = tmp_path / "loaded"
    source = tmp_path / "bundle.pkl"
    digest = _write(source, LoadWitness(marker))
    with pytest.raises(TypeError):
        convert(source, digest, tmp_path / "out.json")
    assert marker.is_dir()


@pytest.mark.parametrize(
    "pinned",
    ["", "0" * 63, "0" * 65, "A" * 64, " " + "0" * 64, "0" * 64 + "\n", "g" * 64],
)
def test_a_malformed_digest_is_refused_before_the_file_is_read(
    tmp_path: Path, pinned: str
) -> None:
    """Only 64 lowercase hexadecimal digits are a digest."""
    marker = tmp_path / "loaded"
    source = tmp_path / "bundle.pkl"
    _write(source, LoadWitness(marker))
    with pytest.raises(SystemExit, match="64 lowercase hexadecimal digits"):
        convert(source, pinned, tmp_path / "out.json")
    assert not marker.exists()


@pytest.mark.parametrize(
    "classifier", [MULTINOMIAL, BINARY], ids=["multinomial", "binary"]
)
def test_a_pinned_bundle_converts_and_the_runtime_reads_it(
    tmp_path: Path, classifier: Classifier
) -> None:
    """The JSON carries every array and option, and the runtime loader reproduces it."""
    source = tmp_path / "bundle.pkl"
    output = tmp_path / "classifier.json"
    digest = _write(source, _bundle(classifier))
    payload = convert(source, digest, output)
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert payload["format"] == "director.dataset_type_classifier.v1"
    assert payload["feature_cols"] == FEATURES
    assert payload["classes"] == [int(label) for label in classifier.classes_]
    assert payload["coef"] == classifier.coef_.tolist()
    assert payload["intercept"] == classifier.intercept_.tolist()
    assert payload["scaler_mean"] == [0.5, -1.0, 2.0]
    assert payload["scaler_scale"] == [1.5, 0.5, 3.0]
    assert payload["dataset_thresholds"] == {"qa": 0.4}
    assert payload["confidence_gate"] == 0.6
    loaded = DatasetTypeClassifier(str(output))
    row = {"length": 1.0, "overlap": -0.5, "negation": 2.5}
    raw = np.asarray([[1.0, -0.5, 2.5]], dtype=np.float64)
    expected = classifier.predict_proba(SCALER.transform(raw))[0]
    assert np.allclose(loaded._predict_proba(row), expected, rtol=0.0, atol=1e-12)


def test_a_bundle_without_parity_is_refused_before_writing(tmp_path: Path) -> None:
    """Probabilities that differ from the NumPy reproduction stop the conversion."""
    source = tmp_path / "bundle.pkl"
    output = tmp_path / "classifier.json"
    shifted = Classifier([0, 1], [[1.2, -0.8, 0.3]], [-0.25], offset=1e-6)
    digest = _write(source, _bundle(shifted))
    with pytest.raises(SystemExit, match="parity check failed"):
        convert(source, digest, output)
    assert not output.exists()


def test_the_command_line_takes_the_input_its_digest_and_the_output(
    tmp_path: Path,
) -> None:
    """Three arguments convert; any other number is a usage error."""
    source = tmp_path / "bundle.pkl"
    output = tmp_path / "classifier.json"
    digest = _write(source, _bundle(MULTINOMIAL))
    main([str(source), digest, str(output)])
    assert output.is_file()
    with pytest.raises(SystemExit, match="usage"):
        main([str(source), str(output)])
