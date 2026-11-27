# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — a pickled meta-classifier loads only with its digest
"""The meta-classifier trainer's bundles load only at their recorded SHA-256.

Unpickling runs code that the file names. ``MetaClassifier`` used to unpickle
whatever file it was given; it now takes the digest that ``save_bundle``
returns and checks it on the bytes read, before anything is unpickled.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import pytest

from tools.train_meta_classifier import MetaClassifier, save_bundle

BUNDLE = {"classifier": "c", "scaler": "s", "feature_cols": ["nli_score"]}


class _Touch:
    """A pickle payload that creates a file when it is unpickled."""

    def __init__(self, marker: Path) -> None:
        """Remember the file to create."""
        self.marker = marker

    def __reduce__(self) -> tuple[object, tuple[Path]]:
        """Unpickle as a call that creates the marker file."""
        return (Path.touch, (self.marker,))


def test_a_saved_bundle_loads_with_its_digest(tmp_path: Path) -> None:
    """The digest returned on save is the file's, and it loads the bundle."""
    path = tmp_path / "models" / "meta.pkl"
    digest = save_bundle(BUNDLE, str(path))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    model = MetaClassifier(str(path), digest)
    assert model._feature_cols == ["nli_score"]
    assert model._mode == "binary"


def test_a_file_with_another_digest_is_not_unpickled(tmp_path: Path) -> None:
    """A replaced file is refused before its code can run."""
    path = tmp_path / "meta.pkl"
    recorded = save_bundle(BUNDLE, str(path))
    marker = tmp_path / "ran"
    path.write_bytes(pickle.dumps(_Touch(marker)))
    with pytest.raises(ValueError, match="refusing to unpickle"):
        MetaClassifier(str(path), recorded)
    assert not marker.exists()


def test_the_payload_would_run_if_it_were_unpickled(tmp_path: Path) -> None:
    """The payload above really runs code on unpickling, so the refusal matters."""
    marker = tmp_path / "ran"
    pickle.loads(pickle.dumps(_Touch(marker)))
    assert marker.exists()


@pytest.mark.parametrize("digest", ["", "abc", "A" * 64, "g" * 64, "0" * 63])
def test_a_malformed_digest_is_refused(tmp_path: Path, digest: str) -> None:
    """Only a full lowercase hexadecimal SHA-256 is accepted."""
    path = tmp_path / "meta.pkl"
    save_bundle(BUNDLE, str(path))
    with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
        MetaClassifier(str(path), digest)
