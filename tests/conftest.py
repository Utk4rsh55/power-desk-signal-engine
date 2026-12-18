"""Isolate every test's local forecast history from real dashboard runs."""
from pathlib import Path
import tempfile

import pytest


@pytest.fixture(autouse=True)
def isolated_ledger(monkeypatch):
    from src import verification
    with tempfile.TemporaryDirectory() as folder:
        monkeypatch.setattr(verification, "DB", Path(folder)/"runs.sqlite3")
        yield
