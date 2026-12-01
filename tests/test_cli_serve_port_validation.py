# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — That the serve command rejects an invalid port
"""Verify that the serve command rejects an invalid port."""

from __future__ import annotations

import pytest


class TestInvalidServePort:
    """Reject a non-numeric port before binding the server."""

    def test_cli_serve_with_invalid_port(self) -> None:
        """Report the invalid port before starting the server."""
        from director_ai.cli import _cmd_serve

        with pytest.raises((ValueError, SystemExit)):
            _cmd_serve(["--port", "not_a_number"])
