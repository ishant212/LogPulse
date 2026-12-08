from types import SimpleNamespace

import pytest

from core import agent_trace


@pytest.fixture(autouse=True)
def _keep_traces_out_of_real_data(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_trace, "cfg", SimpleNamespace(PROCESSED_DIR=tmp_path))
