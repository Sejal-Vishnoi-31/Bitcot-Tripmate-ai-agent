"""Unit tests for structured JSONL logging helpers."""

import json

from tripmate.utils.logger import (
    log_agent_decision,
    log_tool_error,
    log_tool_result,
    sanitize_for_logging,
    setup_logger,
)


def test_setup_logger_creates_directory_and_writes_jsonl(tmp_path):
    log_file = tmp_path / "nested_logs" / "tripmate.jsonl"
    logger = setup_logger(log_file=log_file, logger_name="tripmate_test_jsonl")

    log_agent_decision(
        logger,
        decision="call_tool",
        tool_name="get_weather_forecast",
        arguments={"city": "Tokyo", "date_or_month": "April"},
    )
    log_tool_result(
        logger,
        tool_name="get_weather_forecast",
        arguments={"city": "Tokyo", "date_or_month": "April"},
        result={"avg_temp_c": 15},
    )
    log_tool_error(
        logger,
        tool_name="search_destination_guide",
        error=ValueError("Missing destination data"),
        arguments={"query": "Mars"},
    )

    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3

    records = [json.loads(line) for line in lines]
    assert records[0]["event_type"] == "agent_decision"
    assert records[0]["decision"] == "call_tool"
    assert records[0]["tool_name"] == "get_weather_forecast"

    assert records[1]["event_type"] == "tool_result"
    assert records[1]["result"] == {"avg_temp_c": 15}

    assert records[2]["event_type"] == "tool_error"
    assert "Missing destination data" in records[2]["error"]

    # Clean up file handles so Windows temp directory cleanup succeeds.
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def test_sanitize_for_logging_redacts_secrets(tmp_path):
    log_file = tmp_path / "secrets.jsonl"
    logger = setup_logger(log_file=log_file, logger_name="tripmate_test_secrets")

    secret_key = "sk-test1234567890abcdef"
    log_tool_error(
        logger,
        tool_name="agent",
        error=f"Auth failed with key {secret_key}",
        arguments={"openai_api_key": secret_key, "city": "Bangkok"},
    )

    content = log_file.read_text(encoding="utf-8")
    assert secret_key not in content
    assert "[REDACTED]" in content

    record = json.loads(content.strip())
    assert record["arguments"]["openai_api_key"] == "[REDACTED]"
    assert record["arguments"]["city"] == "Bangkok"

    sanitized = sanitize_for_logging({"token": "abc", "nested": [{"password": "123"}]})
    assert sanitized["token"] == "[REDACTED]"
    assert sanitized["nested"][0]["password"] == "[REDACTED]"

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
