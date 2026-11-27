# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — Hypothesis profile for reproducible CI test runs
"""Register a pytest profile that retains CI settings and accepts the run seed."""

from hypothesis import settings

settings.register_profile(
    "ci-seeded",
    parent=settings.get_profile("ci"),
    derandomize=False,
)
