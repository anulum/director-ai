# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-AI — pytest lane collection verification
"""Check the actual pytest collection against the Git inventory of its lane."""

from pathlib import Path
from subprocess import check_output

import pytest

from tools.ci_test_inventory import LANE_ROOTS as LANE_ROOTS
from tools.ci_test_inventory import tracked_test_modules

COLLECTION_BEFORE_PARTITION = pytest.StashKey[tuple[Path, ...]]()


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register the test lane's collection check.

    Parameters
    ----------
    parser : pytest.Parser
        Active pytest command-line parser.
    """
    parser.addoption("--collection-lane", choices=tuple(LANE_ROOTS))


def pytest_configure(config: pytest.Config) -> None:
    """Bind the collection check to the actual pytest session.

    Parameters
    ----------
    config : pytest.Config
        Active pytest configuration and plugin registry.
    """
    lane: object = config.getoption("collection_lane")
    if isinstance(lane, str):
        config.pluginmanager.register(_LaneCollection(lane))


def skipped_test_module(report: pytest.CollectReport) -> str | None:
    """Return the file identity of an explicit module-level collection skip."""
    if report.skipped and "::" not in report.nodeid and report.nodeid.endswith(".py"):
        return report.nodeid
    return None


class _LaneCollection:
    """Record module skips and compare the final file inventory of one lane."""

    def __init__(self, lane: str) -> None:
        self.lane = lane
        self.skipped_modules: set[str] = set()

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        """Record files that report an explicit module-level skip.

        Parameters
        ----------
        report : pytest.CollectReport
            Pytest's result for one collector.
        """
        module = skipped_test_module(report)
        if module is not None:
            self.skipped_modules.add(module)

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Refuse a lane that silently omits or adds test files.

        Parameters
        ----------
        session : pytest.Session
            Pytest session containing the final selected items and configuration.

        Raises
        ------
        pytest.UsageError
            If collected files and explicit module skips differ from Git, or
            if the selected lane does not own any tracked test files.
        """
        if session.testsfailed:
            return
        rootpath = session.config.rootpath
        root = Path(
            check_output(
                ["git", "rev-parse", "--show-toplevel"], cwd=rootpath, text=True
            ).removesuffix("\n")
        )
        roots = LANE_ROOTS[self.lane]
        expected = tracked_test_modules(root, self.lane)
        items = session.config.stash.get(
            COLLECTION_BEFORE_PARTITION, tuple(item.path for item in session.items)
        )
        paths = (*items, *(rootpath / name for name in self.skipped_modules))
        observed = {path.relative_to(root).as_posix() for path in paths}

        # The extras job also runs tests that the main Python lane owns.
        if self.lane == "training":
            observed = {path for path in observed if path.startswith(roots)}
        missing, unexpected = expected - observed, observed - expected
        if not expected or missing or unexpected:
            raise pytest.UsageError(
                f"Test file inventory differs for {self.lane}: "
                f"expected={len(expected)}, missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )
