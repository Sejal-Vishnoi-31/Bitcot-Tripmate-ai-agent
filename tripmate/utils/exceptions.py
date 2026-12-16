"""Custom exception classes for TripMate.

Keeping domain-specific exceptions in one place makes error handling
clear and consistent across validators, tools, RAG, and the agent.
"""


class TripMateError(Exception):
    """Base exception for all TripMate application errors."""


class InvalidInputError(TripMateError):
    """Raised when user input or tool arguments fail validation."""


class MissingDestinationDataError(TripMateError):
    """Raised when destination guide or weather data cannot be found."""


class ToolExecutionError(TripMateError):
    """Raised when a tool fails unexpectedly during execution."""
