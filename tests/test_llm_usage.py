from core import llm_usage


def test_new_session_resets_counter_but_keeps_daily_and_weekly(tmp_path):
    log = tmp_path / "llm_usage.jsonl"
    llm_usage.record_llm_usage("triage", "m", input_tokens=10, output_tokens=5, log_path=log)
    assert llm_usage.get_usage_summary(log_path=log)["total_tokens"] == 15

    llm_usage.start_new_session(log_path=log)
    after = llm_usage.get_usage_summary(log_path=log)
    assert after["total_tokens"] == 0
    assert after["today"] == after["week"] == {"calls": 1, "total_tokens": 15}
