from types import SimpleNamespace

import pytest

from core import agent_trace, llm_usage


@pytest.fixture(autouse=True)
def _keep_traces_out_of_real_data(monkeypatch, tmp_path):
    monkeypatch.setattr(agent_trace, "cfg", SimpleNamespace(PROCESSED_DIR=tmp_path))
    monkeypatch.setattr(llm_usage, "LLM_USAGE_LOG_PATH", tmp_path / "llm_usage.jsonl")
