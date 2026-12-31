"""What every test shares: no internet, and no real data on a machine that does not have it.

The tests marked "data" read the real files. Each one also skips itself when its own file is
missing, but some stop with an error earlier when the whole data folder (data_dir in config.yaml) is
absent: a clone of the repository, the CI. Here they are all skipped.
"""
import socket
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


@pytest.fixture(scope="session", autouse=True)
def no_internet():
    """No test reaches the internet, or sees the key of the author's computer. For the whole
    session: a fixture shared by several tests starts before those of a single test."""
    def refuse(host, *_args, **_kwargs):
        pytest.fail(f"a test looked for {host} on the internet")

    with pytest.MonkeyPatch.context() as patch:
        for name in ("GROQ_API_KEY", "GROQ_MODEL"):
            patch.delenv(name, raising=False)
        patch.setattr(socket, "getaddrinfo", refuse)
        yield
