"""Skip the tests marked "data" on a machine without the data folder (data_dir in config.yaml).

Those tests read the real files. Each one also skips itself when its own file is missing, but some
stop with an error earlier when the whole folder is absent (a clone of the repository, the CI).
"""
from pathlib import Path

import pytest

from src.ingest.utils import load_config


def pytest_collection_modifyitems(items):
    """Called by pytest once the tests are collected, before any of them runs."""
    data_dir = Path(load_config()["data_dir"])
    if data_dir.is_dir():
        return
    skip = pytest.mark.skip(reason=f"no data folder on this machine: {data_dir}")
    for item in items:
        if item.get_closest_marker("data"):
            item.add_marker(skip)
