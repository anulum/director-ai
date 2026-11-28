# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — legacy JarvisLabs interface
"""Describe the untyped JLClient operations used by the benchmark runner."""

from collections.abc import Sequence
from typing import Protocol


class ListedInstance(Protocol):
    """Identify an instance in the provider's live account listing."""

    @property
    def machine_id(self) -> object:
        """Return the provider's machine identifier."""


class DestroyableInstance(ListedInstance, Protocol):
    """Represent an instance the runner can release."""

    def destroy(self) -> object:
        """Request teardown and return the provider's response."""


class StartingInstance(DestroyableInstance, Protocol):
    """Represent an instance before its SSH connection is available."""

    def _refresh(self) -> None:
        """Refresh the instance state from the provider."""


class RunningInstance(DestroyableInstance, Protocol):
    """Represent an instance with a usable SSH command."""

    @property
    def ssh_str(self) -> str:
        """Return the command the provider reported for the running instance."""


class _InstanceAPI(Protocol):
    """Create an instance through the legacy SDK factory."""

    def create(
        self,
        instance_type: str,
        *,
        gpu_type: str,
        template: str,
        num_gpus: int,
        storage: int,
        name: str,
        is_reserved: bool,
        duration: str,
        region: str,
    ) -> StartingInstance | dict[str, object]:
        """Return a new instance or the provider's error response."""


class _UserAPI(Protocol):
    """List account instances through the legacy SDK."""

    def get_instances(self) -> Sequence[ListedInstance]:
        """Return instances currently visible to the configured account."""


class LegacyJarvisClient(Protocol):
    """Expose the portion of the legacy module consumed by the runner."""

    token: str | None
    Instance: _InstanceAPI
    User: _UserAPI
