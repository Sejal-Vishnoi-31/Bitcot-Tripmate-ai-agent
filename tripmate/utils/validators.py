"""Input validation functions for TripMate.

These helpers check user queries, city names, and date/month inputs
and raise InvalidInputError with clear messages when input is invalid.
"""

from datetime import datetime
import re

from tripmate.utils.exceptions import InvalidInputError

# Map full and abbreviated month names (lowercase) to standard month names.
MONTH_MAP = {
    "january": "January",
    "jan": "January",
    "february": "February",
    "feb": "February",
    "march": "March",
    "mar": "March",
    "april": "April",
    "apr": "April",
    "may": "May",
    "june": "June",
    "jun": "June",
    "july": "July",
    "jul": "July",
    "august": "August",
    "aug": "August",
    "september": "September",
    "sep": "September",
    "sept": "September",
    "october": "October",
    "oct": "October",
    "november": "November",
    "nov": "November",
    "december": "December",
    "dec": "December",
}

MONTH_NUMBERS = {
    1: "January",
    2: "February",
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July",
    8: "August",
    9: "September",
    10: "October",
    11: "November",
    12: "December",
}

# Allow letters (including accented characters), spaces, hyphens, apostrophes, and periods.
CITY_PATTERN = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ\s\-'.]+$")


def validate_user_query(query: str) -> str:
    """Validate that a user query is a non-empty, reasonably sized string.

    Args:
        query: Natural-language question from the user.

    Returns:
        The cleaned query string.

    Raises:
        InvalidInputError: If the query is not a string, is empty, or is too long.
    """
    if not isinstance(query, str):
        raise InvalidInputError("User query must be a text string.")

    cleaned_query = query.strip()
    if not cleaned_query:
        raise InvalidInputError("User query cannot be empty. Please ask a travel question.")

    if len(cleaned_query) > 1000:
        raise InvalidInputError("User query is too long. Please keep it under 1000 characters.")

    return cleaned_query


def validate_city_name(city: str) -> str:
    """Validate and clean a city name.

    Args:
        city: Name of the destination city.

    Returns:
        The cleaned city name with extra whitespace collapsed.

    Raises:
        InvalidInputError: If the city name is empty or contains invalid characters.
    """
    if not isinstance(city, str):
        raise InvalidInputError("City name must be a text string.")

    # Collapse multiple spaces into a single space.
    cleaned_city = " ".join(city.strip().split())
    if not cleaned_city:
        raise InvalidInputError("City name cannot be empty. Please provide a valid city name.")

    if len(cleaned_city) < 2 or len(cleaned_city) > 100:
        raise InvalidInputError("City name must be between 2 and 100 characters long.")

    if not CITY_PATTERN.fullmatch(cleaned_city) or not any(ch.isalpha() for ch in cleaned_city):
        raise InvalidInputError(
            f"Invalid city name '{cleaned_city}'. Use letters, spaces, hyphens, or apostrophes only."
        )

    return cleaned_city


def validate_date_or_month(date_or_month: str) -> str:
    """Validate a month name, month number, YYYY-MM, or YYYY-MM-DD date string.

    Args:
        date_or_month: Month (e.g., 'July', 'jul', '7') or date (e.g., '2026-07-15').

    Returns:
        A normalized month name (e.g., 'July') or validated date string.

    Raises:
        InvalidInputError: If the input is empty or not a recognized month/date format.
    """
    if not isinstance(date_or_month, str):
        raise InvalidInputError("Date or month must be a text string.")

    cleaned_value = date_or_month.strip()
    if not cleaned_value:
        raise InvalidInputError(
            "Date or month cannot be empty. Provide a month name (e.g., 'July') "
            "or a date (e.g., '2026-07-15')."
        )

    # Check month names and common abbreviations (e.g., 'July', 'jul').
    lowered = cleaned_value.lower()
    if lowered in MONTH_MAP:
        return MONTH_MAP[lowered]

    # Check numeric months ('1' through '12').
    if cleaned_value.isdigit():
        month_number = int(cleaned_value)
        if 1 <= month_number <= 12:
            return MONTH_NUMBERS[month_number]
        raise InvalidInputError(
            f"Invalid month number '{cleaned_value}'. Month number must be between 1 and 12."
        )

    # Check ISO date format YYYY-MM-DD.
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", cleaned_value):
        try:
            datetime.strptime(cleaned_value, "%Y-%m-%d")
            return cleaned_value
        except ValueError as exc:
            raise InvalidInputError(
                f"Invalid calendar date '{cleaned_value}'. Expected a valid YYYY-MM-DD date."
            ) from exc

    # Check ISO year-month format YYYY-MM.
    if re.fullmatch(r"\d{4}-\d{2}", cleaned_value):
        try:
            datetime.strptime(cleaned_value, "%Y-%m")
            return cleaned_value
        except ValueError as exc:
            raise InvalidInputError(
                f"Invalid year-month '{cleaned_value}'. Expected a valid YYYY-MM value."
            ) from exc

    raise InvalidInputError(
        f"Invalid date or month '{cleaned_value}'. Use a month name (e.g., 'March') "
        "or an ISO date (e.g., '2026-03-15' or '2026-03')."
    )
