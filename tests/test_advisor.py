"""Tests for the log-file advisor agent. No language model is needed."""
from __future__ import annotations

import pandas as pd
import pytest

from agents.advisor_agent import advice_for, classify, stream_answer, summarize_logs


def _logs():
    rows = [
        (1, "kernel", "n1", "FATAL", "data TLB error interrupt"),
        (2, "kernel", "n2", "FATAL", "data TLB error interrupt"),
        (3, "app", "n1", "ERROR", "login failed password=hunter2"),
        (4, "app", "n1", "INFO", "started"),
    ]
    frame = pd.DataFrame(rows, columns=["line_id", "service", "host", "level", "template"])
    return frame.assign(
        raw_msg=frame["template"], timestamp="2005-06-14T09:00:00Z", source_file="demo.log", dataset_id="BGL"
    )


def _text(question, **kwargs):
    events = list(stream_answer(question, dataset=summarize_logs(_logs()), use_llm=False, **kwargs))
    return "".join(e["text"] for e in events if e["type"] == "token")


def test_report_describes_only_the_ingested_file():
    text = _text("What is wrong in my logs?")
    assert "demo.log" in text and "4 lines" in text
    assert "L#1, L#2" in text and "memory access fault" in text
    assert "hunter2" not in text


def test_question_about_one_service_is_filtered():
    text = _text("Why is app failing?")
    assert "login" in text and "TLB" not in text


@pytest.mark.parametrize("question", ["Which requirements are pending?", "Explain the project architecture", "tell me a joke"])
def test_questions_not_about_the_logs_are_declined(question):
    assert classify(question) == "out_of_scope"
    assert "only answer questions about the log file" in _text(question)


@pytest.mark.parametrize(
    "question",
    ["How can I improve the existing system?", "What should I fix first?", 'Why is app failing with "module missing"?'],
)
def test_advice_questions_are_answered_from_the_logs(question):
    assert classify(question) == "logs"


def test_cpu_question_never_reaches_the_model():
    events = list(stream_answer("Why is CPU high?", dataset=summarize_logs(_logs()), llm=object()))
    assert "no CPU" in events[1]["text"]
    assert events[-1] == {"type": "done", "source": "log_report"}


def test_report_survives_an_unreachable_model():
    class Broken:
        def stream(self, _messages):
            raise ConnectionError("offline")

    events = list(stream_answer("What is wrong?", dataset=summarize_logs(_logs()), llm=Broken()))
    assert "demo.log" in events[1]["text"]
    assert events[-1]["source"] == "log_report" and "offline" in events[-1]["error"]


def test_nothing_ingested():
    events = list(stream_answer("What is wrong in my logs?", llm=object()))
    assert "No log file" in events[1]["text"]


def test_unrecognised_message_gets_honest_advice():
    assert "no rule" in advice_for("zzz qqq")[0]


def test_priority_is_the_most_frequent_error_and_weak_predictions_are_flagged():
    prediction = {"dataset_id": "BGL", "service": "app", "risk_level": "HIGH", "risk_score": 0.9, "confidence": 0.3}
    text = _text("What should I fix first?", predictions=[prediction])
    assert "**Start here:** problem 1 (kernel)" in text
    assert "little data behind it" in text


def _chat(question, progress, history):
    events = list(
        stream_answer(question, history, dataset=summarize_logs(_logs()), progress=progress, use_llm=False)
    )
    return "".join(e["text"] for e in events if e["type"] == "token"), events[0]["progress"]


def test_conversation_moves_forward_instead_of_repeating():
    history = [{"role": "user", "content": "What should I fix first?"}, {"role": "assistant", "content": "..."}]
    first, progress = _chat("What should I fix first?", {}, [])
    assert progress["current"].startswith("kernel|")

    second, progress = _chat("okay i did that what to do next ?", progress, history)
    assert "Marked as done" in second and "Next problem" in second and "login failed" in second
    assert "Your log file" not in second
    assert progress["current"].startswith("app|") and len(progress["done"]) == 1

    last, progress = _chat("done", progress, history)
    assert "last repeated error" in last and progress["current"] is None


def test_still_failing_gives_a_new_step_each_time_and_how_gives_steps():
    history = [{"role": "user", "content": "x"}]
    _, progress = _chat("What should I fix first?", {}, [])
    how, progress = _chat("how do I do that?", progress, history)
    assert "How to do it" in how
    one, progress = _chat("it is still failing", progress, history)
    two, progress = _chat("still the same error", progress, history)
    assert one != two and progress["current"].startswith("kernel|") and progress["done"] == []
