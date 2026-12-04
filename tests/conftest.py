"""Shared test setup.

Tests marked `needs_data` use the fight data (data/processed and data/raw), which is
not in the repository (see "Data" in the README), so a fresh checkout doesn't have it.
With CI=true (set by GitHub Actions) they are skipped; locally, with CI unset, they run
as before.
"""

import os

import pytest


def in_ci() -> bool:
    return os.environ.get("CI", "").strip().lower() == "true"


def pytest_collection_modifyitems(config, items):
    if not in_ci():
        return
    skip = pytest.mark.skip(reason="needs_data: uses the fight data (data/processed, data/raw), not in the repository; skipped in CI")
    for item in items:
        if "needs_data" in item.keywords:
            item.add_marker(skip)
