"""Structured JSONL logging helpers for TripMate.

Uses Python's built-in logging module to write one JSON object per line (JSONL),
recording agent decisions, tool calls, results, and errors while redacting secrets.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any

# Field names that must never appear in plain text in logs.
SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "token",
    "authorization",
)

# Pattern to catch common API key formats if they accidentally appear in strings.
API_KEY_PATTERN = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{10,}|AIza[0-9A-Za-z_\-]{20,})\b")


def sanitize_for_logging(value: Any) -> Any:
    """Recursively redact sensitive keys and API key patterns before logging."""
    if isinstance(value, dict):
        cleaned_dict = {}
        for key, item in value.items():
            key_lower = str(key).lower()
            if any(part in key_lower for part in SENSITIVE_KEY_PARTS):
                cleaned_dict[key] = "[REDACTED]"
            else:
                cleaned_dict[key] = sanitize_for_logging(item)
        return cleaned_dict

    if isinstance(value, (list, tuple)):
        return [sanitize_for_logging(item) for item in value]

    if isinstance(value, str):
        return API_KEY_PATTERN.sub("[REDACTED]", value)

    return value


def setup_logger(
    log_file: str | Path = "logs/tripmate.jsonl",
    level: str = "INFO",
    logger_name: str = "tripmate",
) -> logging.Logger:
    """Configure and return a logger that writes structured JSONL records.

    Creates the parent log directory automatically if it does not exist.
    """
    log_path = Path(log_file)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(f"Could not create log directory '{log_path.parent}': {exc}") from exc

    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Close and remove old handlers so re-configuring in tests or scripts stays clean.
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)

    try:
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
    except OSError as exc:
        raise OSError(f"Could not open log file '{log_path}': {exc}") from exc

    # Write only the JSON string on each line so the file remains valid JSONL.
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)

    return logger


def log_event(
    logger: logging.Logger,
    event_type: str,
    decision: str | None = None,
    tool_name: str | None = None,
    arguments: dict[str, Any] | None = None,
    result: Any = None,
    error: str | None = None,
    level: str = "INFO",
) -> dict[str, Any]:
    """Build, sanitize, and write a single structured JSONL log record."""
    record: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
    }

    if decision is not None:
        record["decision"] = sanitize_for_logging(decision)
    if tool_name is not None:
        record["tool_name"] = tool_name
    if arguments is not None:
        record["arguments"] = sanitize_for_logging(arguments)
    if result is not None:
        record["result"] = sanitize_for_logging(result)
    if error is not None:
        record["error"] = sanitize_for_logging(error)

    try:
        line = json.dumps(record, default=str, ensure_ascii=False)
    except TypeError:
        line = json.dumps(
            {
                "timestamp": record["timestamp"],
                "event_type": event_type,
                "error": "Failed to serialize log record.",
            }
        )

    if level.upper() == "ERROR":
        logger.error(line)
    else:
        logger.info(line)

    return record


def log_agent_decision(
    logger: logging.Logger,
    decision: str,
    tool_name: str | None = None,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Log an LLM agent decision (such as calling a tool or rejecting a request)."""
    return log_event(
        logger=logger,
        event_type="agent_decision",
        decision=decision,
        tool_name=tool_name,
        arguments=arguments,
    )


def log_tool_result(
    logger: logging.Logger,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    result: Any = None,
) -> dict[str, Any]:
    """Log the successful execution and output of a tool call."""
    return log_event(
        logger=logger,
        event_type="tool_result",
        tool_name=tool_name,
        arguments=arguments,
        result=result,
    )


def log_tool_error(
    logger: logging.Logger,
    tool_name: str | None,
    error: Exception | str,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Log a tool or agent error at ERROR level."""
    error_message = str(error)
    return log_event(
        logger=logger,
        event_type="tool_error",
        tool_name=tool_name,
        arguments=arguments,
        error=error_message,
        level="ERROR",
    )
