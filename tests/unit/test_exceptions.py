"""Unit tests for custom TripMate exceptions."""

import pytest

from tripmate.utils.exceptions import (
    InvalidInputError,
    MissingDestinationDataError,
    ToolExecutionError,
    TripMateError,
)


def test_exception_inheritance():
    assert issubclass(InvalidInputError, TripMateError)
    assert issubclass(MissingDestinationDataError, TripMateError)
    assert issubclass(ToolExecutionError, TripMateError)


def test_exceptions_preserve_message():
    with pytest.raises(InvalidInputError, match="City name cannot be empty"):
        raise InvalidInputError("City name cannot be empty")

    with pytest.raises(MissingDestinationDataError, match="No guide found"):
        raise MissingDestinationDataError("No guide found")

    with pytest.raises(ToolExecutionError, match="Weather lookup failed"):
        raise ToolExecutionError("Weather lookup failed")
