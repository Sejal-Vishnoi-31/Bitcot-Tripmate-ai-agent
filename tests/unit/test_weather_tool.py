"""Unit tests for the mock weather forecast tool."""

import json

import pytest

from tripmate.tools.weather_tool import get_weather_forecast
from tripmate.utils.exceptions import (
    InvalidInputError,
    MissingDestinationDataError,
    ToolExecutionError,
)
from tripmate.utils.logger import setup_logger


def _close_handlers(logger) -> None:
    """Close file handlers so Windows temp directory cleanup succeeds."""
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


@pytest.mark.parametrize(
    ("city", "month_input", "expected_city", "expected_month"),
    [
        ("Tokyo", "April", "Tokyo", "April"),
        ("tokyo", "jul", "Tokyo", "July"),
        ("Bangkok", "September", "Bangkok", "September"),
        ("bangkok", "Dec", "Bangkok", "December"),
        ("Barcelona", "May", "Barcelona", "May"),
        ("Barcelona", "aug", "Barcelona", "August"),
        ("Reykjavik", "January", "Reykjavik", "January"),
        ("reykjavik", "2026-11-12", "Reykjavik", "November"),
    ],
)
def test_get_weather_forecast_all_cities_and_formats(
    tmp_path, city, month_input, expected_city, expected_month
):
    log_file = tmp_path / "weather.jsonl"
    logger = setup_logger(log_file=log_file, logger_name="test_weather_valid")

    result = get_weather_forecast(city, month_input, logger=logger)

    assert set(result.keys()) == {
        "city",
        "month",
        "conditions",
        "temp_range_c",
        "is_mock_data",
    }
    assert result["city"] == expected_city
    assert result["month"] == expected_month
    assert isinstance(result["conditions"], str) and result["conditions"]
    assert isinstance(result["temp_range_c"], dict)
    assert result["temp_range_c"]["min"] < result["temp_range_c"]["max"]
    assert result["is_mock_data"] is True

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["event_type"] == "tool_call"
    assert json.loads(lines[1])["event_type"] == "tool_result"

    _close_handlers(logger)


def test_get_weather_forecast_unsupported_city(tmp_path):
    logger = setup_logger(log_file=tmp_path / "unsupported.jsonl", logger_name="test_weather_city")

    with pytest.raises(MissingDestinationDataError, match="Supported cities"):
        get_weather_forecast("Paris", "May", logger=logger)

    _close_handlers(logger)


@pytest.mark.parametrize(
    ("city", "date_or_month"),
    [
        ("", "July"),
        ("Tokyo", ""),
        ("   ", "   "),
        ("Tokyo123", "July"),
        ("Tokyo", "NotAMonth"),
        ("Tokyo", "2026-02-30"),
        ("Tokyo", "13"),
    ],
)
def test_get_weather_forecast_invalid_or_empty_inputs(tmp_path, city, date_or_month):
    logger = setup_logger(log_file=tmp_path / "invalid.jsonl", logger_name="test_weather_invalid")

    with pytest.raises(InvalidInputError):
        get_weather_forecast(city, date_or_month, logger=logger)

    _close_handlers(logger)


def test_get_weather_forecast_missing_dataset_file(tmp_path):
    missing_file = tmp_path / "does_not_exist.json"
    logger = setup_logger(log_file=tmp_path / "missing.jsonl", logger_name="test_weather_missing")

    with pytest.raises(MissingDestinationDataError, match="missing"):
        get_weather_forecast("Tokyo", "April", weather_file=missing_file, logger=logger)

    _close_handlers(logger)


def test_get_weather_forecast_missing_month_entry(tmp_path):
    partial_file = tmp_path / "partial_weather.json"
    partial_file.write_text(
        json.dumps(
            {
                "cities": {
                    "Tokyo": {
                        "January": {
                            "conditions": "Cool",
                            "temp_range_c": {"min": 2, "max": 10},
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    logger = setup_logger(log_file=tmp_path / "partial.jsonl", logger_name="test_weather_partial")

    with pytest.raises(MissingDestinationDataError, match="July"):
        get_weather_forecast("Tokyo", "July", weather_file=partial_file, logger=logger)

    _close_handlers(logger)


def test_get_weather_forecast_malformed_json(tmp_path):
    bad_file = tmp_path / "bad_weather.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    logger = setup_logger(log_file=tmp_path / "bad.jsonl", logger_name="test_weather_bad")

    with pytest.raises(ToolExecutionError, match="invalid JSON"):
        get_weather_forecast("Tokyo", "April", weather_file=bad_file, logger=logger)

    _close_handlers(logger)


def test_mock_weather_dataset_has_all_four_cities_and_twelve_months(tmp_path):
    all_months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    logger = setup_logger(log_file=tmp_path / "all_months.jsonl", logger_name="test_weather_all")

    for city in ("Tokyo", "Bangkok", "Barcelona", "Reykjavik"):
        for month in all_months:
            result = get_weather_forecast(city, month, logger=logger)
            assert result["city"] == city
            assert result["month"] == month

    _close_handlers(logger)
