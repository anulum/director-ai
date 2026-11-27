# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — the cost analyser labels its prices in their own currency
"""The default price table is the vendors' USD list prices, and is labelled so.

The analyser labelled its reports CHF by default, while the default table
holds the vendors' published USD prices per 1K tokens, so every default
report carried the wrong currency. These tests pin the defaults to USD, show
that another currency starts with no prices until the caller supplies its own,
and run the module's usage example, which read a report key that never existed.
"""

from __future__ import annotations

import re

import pytest

from director_ai.compliance import cost_analyser
from director_ai.compliance.cost_analyser import CostAnalyser
from director_ai.compliance.report_templates import render_cost_html


def test_the_default_report_is_labelled_usd() -> None:
    """The default analyser prices gpt-4o at its USD list price and says USD."""
    analyser = CostAnalyser()
    analyser.record("gpt-4o", input_tokens=1000, output_tokens=1000)

    report = analyser.report()

    assert report["currency"] == "USD"
    assert report["total_cost"] == pytest.approx(0.0025 + 0.01)


@pytest.mark.parametrize("currency", ["CHF", "EUR"])
def test_another_currency_starts_without_the_usd_prices(currency: str) -> None:
    """USD figures never reach a report in another currency."""
    analyser = CostAnalyser(currency=currency)

    assert analyser.estimate_cost("gpt-4o", 1000, 1000) == 0.0

    analyser.add_pricing("gpt-4o", input_per_1k=0.0022, output_per_1k=0.0088)
    analyser.record("gpt-4o", input_tokens=1000, output_tokens=1000)
    report = analyser.report()
    assert report["currency"] == currency
    assert report["total_cost"] == pytest.approx(0.0022 + 0.0088)


def test_the_default_table_is_declared_in_usd() -> None:
    """The table's currency is a named constant the analyser compares against."""
    assert cost_analyser.DEFAULT_PRICING_CURRENCY == "USD"
    assert CostAnalyser(currency="USD").estimate_cost("gpt-4o-mini", 1000, 0) == (
        pytest.approx(0.00015)
    )


def test_the_usage_example_runs() -> None:
    """The module docstring's example runs as written."""
    doc = cost_analyser.__doc__ or ""
    match = re.search(r"Usage::\n\n((?:    .*\n|\n)+)", doc)
    assert match is not None
    example = "\n".join(line[4:] for line in match.group(1).splitlines())
    namespace: dict[str, object] = {}
    exec(compile(example, "cost_analyser usage", "exec"), namespace)

    report = namespace["report"]
    assert isinstance(report, dict)
    assert report["currency"] == "USD"


def test_a_report_without_a_currency_renders_in_usd() -> None:
    """The HTML report labels a report that names no currency USD, the default prices'."""
    html = render_cost_html(
        {
            "total_cost": 0.5,
            "total_tokens": 10,
            "models": {
                "gpt-4o": {"call_count": 1, "total_tokens": 10, "estimated_cost": 0.5}
            },
        }
    )

    assert html.count("USD 0.5000") == 2
    assert "CHF" not in html
