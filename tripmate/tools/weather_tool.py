"""Mock weather forecast tool for TripMate.

Reads seasonal weather estimates from data/weather/mock_weather.json,
validates inputs, logs tool activity, and raises clear domain exceptions.
"""

import json
import logging
from pathlib import Path
from typing import Any

from tripmate.config import load_settings
from tripmate.utils.exceptions import (
    InvalidInputError,
    MissingDestinationDataError,
    ToolExecutionError,
)
from tripmate.utils.logger import log_event, log_tool_error, log_tool_result, setup_logger
from tripmate.utils.validators import (
    MONTH_NUMBERS,
    validate_city_name,
    validate_date_or_month,
)


def load_weather_dataset(weather_file: Path) -> dict[str, Any]:
    """Read and validate the mock weather JSON dataset from disk."""
    if not weather_file.exists() or not weather_file.is_file():
        raise MissingDestinationDataError(
            f"Weather dataset file is missing: '{weather_file}'."
        )

    try:
        raw_text = weather_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise MissingDestinationDataError(
            f"Could not read weather dataset '{weather_file}': {exc}"
        ) from exc

    if not raw_text.strip():
        raise MissingDestinationDataError(
            f"Weather dataset file is empty: '{weather_file}'."
        )

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ToolExecutionError(
            f"Weather dataset '{weather_file}' contains invalid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict) or not isinstance(data.get("cities"), dict):
        raise ToolExecutionError(
            "Weather dataset format is invalid: expected a 'cities' object."
        )

    return data


def resolve_month_name(validated_date_or_month: str) -> str:
    """Convert a validated month name or ISO date (YYYY-MM / YYYY-MM-DD) to a month name."""
    # ISO dates start with 4-digit year followed by '-' and 2-digit month.
    if "-" in validated_date_or_month:
        parts = validated_date_or_month.split("-")
        month_num = int(parts[1])
        return MONTH_NUMBERS[month_num]

    return validated_date_or_month


def find_city_key(cities_data: dict[str, Any], city_name: str) -> str | None:
    """Find the matching city key in the dataset using a case-insensitive check."""
    target = city_name.lower()
    for key in cities_data:
        if key.lower() == target:
            return key
    return None


def get_weather_forecast(
    city: str,
    date_or_month: str,
    weather_file: Path | str | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Look up mock monthly weather conditions and temperature range for a city.

    Args:
        city: Destination city name (e.g., 'Tokyo', 'Bangkok').
        date_or_month: Month name, abbreviation, or ISO date (e.g., 'April', 'apr', '2026-04-10').
        weather_file: Optional path to a custom weather JSON file (useful for testing).
        logger: Optional structured logger instance.

    Returns:
        A dictionary containing `city`, `month`, `conditions`, `temp_range_c`, and `is_mock_data`.

    Raises:
        InvalidInputError: If the city or date/month input is empty or invalid.
        MissingDestinationDataError: If the dataset, city, or month entry is missing.
        ToolExecutionError: If the weather JSON file cannot be parsed.
    """
    settings = load_settings()
    target_file = Path(weather_file) if weather_file is not None else settings.weather_data_file
    active_logger = (
        logger
        if logger is not None
        else setup_logger(
            log_file=settings.log_file,
            level=settings.log_level,
            logger_name="tripmate.weather_tool",
        )
    )

    log_event(
        active_logger,
        event_type="tool_call",
        tool_name="get_weather_forecast",
        arguments={"city": city, "date_or_month": date_or_month},
    )

    # Step 1: Validate inputs using the shared validators.
    try:
        cleaned_city = validate_city_name(city)
        validated_date = validate_date_or_month(date_or_month)
        month_name = resolve_month_name(validated_date)
    except InvalidInputError as exc:
        log_tool_error(
            active_logger,
            "get_weather_forecast",
            exc,
            {"city": city, "date_or_month": date_or_month},
        )
        raise

    # Step 2: Load the JSON dataset and look up the city and month.
    try:
        dataset = load_weather_dataset(target_file)
        cities_data = dataset["cities"]
        matched_city = find_city_key(cities_data, cleaned_city)

        if matched_city is None:
            supported = ", ".join(sorted(cities_data.keys()))
            raise MissingDestinationDataError(
                f"Weather data is not available for '{cleaned_city}'. "
                f"Supported cities: {supported}."
            )

        city_months = cities_data[matched_city]
        if not isinstance(city_months, dict) or month_name not in city_months:
            raise MissingDestinationDataError(
                f"Weather data for '{matched_city}' in '{month_name}' is missing."
            )

        month_entry = city_months[month_name]
        if (
            not isinstance(month_entry, dict)
            or "conditions" not in month_entry
            or "temp_range_c" not in month_entry
        ):
            raise MissingDestinationDataError(
                f"Weather entry for '{matched_city}' in '{month_name}' is incomplete."
            )

        metadata = dataset.get("metadata", {})
        result = {
            "city": matched_city,
            "month": month_name,
            "conditions": month_entry["conditions"],
            "temp_range_c": month_entry["temp_range_c"],
            "is_mock_data": bool(metadata.get("is_mock_data", True)),
        }
    except (MissingDestinationDataError, ToolExecutionError) as exc:
        log_tool_error(
            active_logger,
            "get_weather_forecast",
            exc,
            {"city": cleaned_city, "date_or_month": month_name},
        )
        raise

    log_tool_result(
        active_logger,
        "get_weather_forecast",
        {"city": matched_city, "month": month_name},
        result,
    )
    return result
