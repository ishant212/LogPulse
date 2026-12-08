"""Tests for the project-aware advisor agent. No language model is needed."""
from __future__ import annotations

import pytest

from agents.advisor_agent import classify, next_actions, project_status, retrieve, stream_answer


@pytest.mark.parametrize(
    "question,intent",
    [
        ("What should I implement next?", "next_steps"),
        ("Which requirements are still pending?", "next_steps"),
        ("Explain the current project architecture.", "project"),
        ("Why is CPU high?", "incidents"),
        ("What should I do?", "incidents"),
        ("What's with my logs?", "incidents"),
    ],
)
def test_routing(question, intent):
    assert classify(question) == intent


def test_follow_up_keeps_the_previous_topic():
    history = [{"role": "user", "content": "Why is kernel failing?"}, {"role": "assistant", "content": "..."}]
    assert classify("Tell me more", history) == "incidents"


def test_status_reflects_files_on_disk(tmp_path):
    empty = project_status(root=tmp_path)
    assert {i["status"] for i in empty} == {"missing"}
    actual = {i["id"]: i for i in project_status()}
    assert actual["advisor"]["status"] == "code_present"


def test_teammate_work_is_never_recommended():
    assert all(i["owner"] == "us" for i in next_actions(project_status(), limit=20))


def test_retrieval_finds_the_relevant_module():
    names = [name for name, _ in retrieve("correlation dependency graph root service")]
    assert any(name.startswith("agents/correlation_agent.py") for name in names)


def test_incident_evidence_is_cited_and_secrets_redacted():
    anomaly = {
        "incident_id": "INC-0007",
        "service": "kernel",
        "severity_tag": "HIGH",
        "timestamp": "2005-06-14T09:55:00Z",
        "trigger_reason": "error spike",
        "evidence_logs": [{"line_id": 42, "level": "FATAL", "raw_msg": "boom password=hunter2"}],
    }
    events = list(stream_answer("Why is kernel failing?", anomalies=[anomaly], use_llm=False))
    assert "INC-0007" in events[0]["sources"]
    text = events[1]["text"]
    assert "L#42" in text and "hunter2" not in text
    assert events[-1]["source"] == "rules_fallback"


def test_unreachable_model_falls_back():
    class Broken:
        def stream(self, _messages):
            raise ConnectionError("offline")

    events = list(stream_answer("What should I implement next?", llm=Broken()))
    assert events[-1]["source"] == "rules_fallback"
    assert "offline" in events[-1]["error"]
