"""Unit tests for input validation helpers."""

import pytest

from tripmate.utils.exceptions import InvalidInputError
from tripmate.utils.validators import (
    validate_city_name,
    validate_date_or_month,
    validate_user_query,
)


def test_validate_user_query_valid():
    assert validate_user_query("  What should I pack for Tokyo in April?  ") == (
        "What should I pack for Tokyo in April?"
    )


@pytest.mark.parametrize("bad_query", ["", "   ", None, 123, "a" * 1001])
def test_validate_user_query_invalid(bad_query):
    with pytest.raises(InvalidInputError):
        validate_user_query(bad_query)


def test_validate_city_name_valid():
    assert validate_city_name("  New   York ") == "New York"
    assert validate_city_name("Reykjavik") == "Reykjavik"
    assert validate_city_name("St. Louis") == "St. Louis"


@pytest.mark.parametrize("bad_city", ["", "   ", "A", "12345", "Tokyo!", None])
def test_validate_city_name_invalid(bad_city):
    with pytest.raises(InvalidInputError):
        validate_city_name(bad_city)


def test_validate_date_or_month_valid():
    assert validate_date_or_month("july") == "July"
    assert validate_date_or_month("Jan") == "January"
    assert validate_date_or_month("12") == "December"
    assert validate_date_or_month("2026-07-15") == "2026-07-15"
    assert validate_date_or_month("2026-07") == "2026-07"


@pytest.mark.parametrize(
    "bad_date",
    ["", "   ", "13", "0", "2026-02-30", "2026-13", "next summer", None],
)
def test_validate_date_or_month_invalid(bad_date):
    with pytest.raises(InvalidInputError):
        validate_date_or_month(bad_date)
