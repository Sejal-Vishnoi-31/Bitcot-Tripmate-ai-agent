"""AI Agent with dynamic Google Gemini function/tool calling for TripMate."""

import json
import logging
from types import SimpleNamespace
from typing import Any

from tripmate.config import load_settings, validate_gemini_api_key
from tripmate.tools.guide_tool import search_destination_guide
from tripmate.tools.weather_tool import get_weather_forecast
from tripmate.utils.exceptions import (
    InvalidInputError,
    MissingDestinationDataError,
    ToolExecutionError,
)
from tripmate.utils.logger import (
    log_agent_decision,
    log_event,
    log_tool_error,
    setup_logger,
)
from tripmate.utils.validators import validate_user_query

DEFAULT_MAX_ITERATIONS = 5

SYSTEM_PROMPT = """You are TripMate, a helpful and honest AI travel assistant.

Your capabilities:
1. You have access to `search_destination_guide` for visa requirements, best time to visit, local customs, packing tips, and safety/health information from TripMate's destination guides (covering Tokyo, Bangkok, Barcelona, and Reykjavik).
2. You have access to `get_weather_forecast` for illustrative mock monthly weather estimates (not live forecasts) for Tokyo, Bangkok, Barcelona, and Reykjavik.

Important rules:
- Use the available tools whenever a question needs destination knowledge or seasonal weather information.
- When giving packing advice or planning around weather/seasons, call BOTH `search_destination_guide` and `get_weather_forecast` before answering.
- Clearly state when weather figures come from TripMate's mock seasonal dataset rather than live forecasts.
- You CANNOT perform bookings, reservations, ticket purchases, or payments (such as booking flights, hotels, trains, or event tickets). If asked to do any of those, politely explain that TripMate currently cannot perform bookings and do NOT fabricate confirmation details, prices, or availability.
- Never invent destination facts or unsupported tool results. If data is missing or a tool reports an error, explain that clearly to the user."""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "search_destination_guide",
        "description": (
            "Search the provided destination knowledge base for visa requirements, "
            "best time to visit, local customs, packing tips and safety information."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Natural-language search query about a destination, such as "
                        "'Tokyo packing tips' or 'Bangkok temple customs'."
                    ),
                }
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_weather_forecast",
        "description": (
            "Retrieve mock monthly weather information for a supported destination city."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": (
                        "Destination city name, such as 'Tokyo', 'Bangkok', "
                        "'Barcelona', or 'Reykjavik'."
                    ),
                },
                "date_or_month": {
                    "type": "string",
                    "description": (
                        "Month name, abbreviation, or ISO date, such as "
                        "'April', 'apr', or '2026-04-15'."
                    ),
                },
            },
            "required": ["city", "date_or_month"],
        },
    },
]


def _import_genai_types() -> Any | None:
    """Return google.genai.types if google-genai is installed, else None."""
    try:
        from google.genai import types

        return types
    except ImportError:
        return None


def create_gemini_client(api_key: str | None = None) -> Any:
    """Create a Google GenAI client after verifying the API key and SDK are available."""
    try:
        from google import genai
    except ImportError as exc:
        raise ToolExecutionError(
            "The 'google-genai' package is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc

    settings = load_settings()
    if api_key is not None:
        key_to_use = api_key.strip()
        if not key_to_use or key_to_use == "your_gemini_api_key_here":
            raise ToolExecutionError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set a valid API key."
            )
        return genai.Client(api_key=key_to_use)

    try:
        validate_gemini_api_key(settings)
    except ValueError as exc:
        raise ToolExecutionError(str(exc)) from exc

    return genai.Client(api_key=settings.gemini_api_key)


def build_gemini_config() -> Any:
    """Build Gemini generation configuration with manual function calling enabled."""
    types = _import_genai_types()
    if types is None:
        return SimpleNamespace(
            system_instruction=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
        )

    declarations = [
        types.FunctionDeclaration(
            name=schema["name"],
            description=schema["description"],
            parameters_json_schema=schema["parameters"],
        )
        for schema in TOOL_SCHEMAS
    ]
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[types.Tool(function_declarations=declarations)],
        # Disable auto-execution so our agent loop controls validation and logging.
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def build_user_content(text: str) -> Any:
    """Create a user message block for Gemini."""
    types = _import_genai_types()
    if types is None:
        return SimpleNamespace(role="user", parts=[SimpleNamespace(text=text)])
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def build_function_response_part(tool_name: str, response_data: dict[str, Any]) -> Any:
    """Wrap a tool output dictionary into a Gemini function_response part."""
    types = _import_genai_types()
    if types is None:
        return SimpleNamespace(
            function_response=SimpleNamespace(name=tool_name, response=response_data)
        )
    return types.Part.from_function_response(name=tool_name, response=response_data)


def build_function_response_content(response_parts: list[Any]) -> Any:
    """Wrap one or more function_response parts into a Gemini 'user' Content turn."""
    types = _import_genai_types()
    if types is None:
        return SimpleNamespace(role="user", parts=response_parts)
    # Gemini generate_content only accepts 'user' and 'model' roles.
    return types.Content(role="user", parts=response_parts)


def build_model_function_call_content(function_calls: list[Any]) -> Any:
    """Fallback builder for a 'model' turn containing function calls."""
    types = _import_genai_types()
    if types is None:
        parts = [
            SimpleNamespace(function_call=SimpleNamespace(name=fc.name, args=getattr(fc, "args", {}) or {}))
            for fc in function_calls
        ]
        return SimpleNamespace(role="model", parts=parts)

    parts = [
        types.Part.from_function_call(
            name=fc.name,
            args=dict(fc.args) if getattr(fc, "args", None) else {},
        )
        for fc in function_calls
    ]
    return types.Content(role="model", parts=parts)


def normalize_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    """Convert Gemini function call arguments into a standard Python dictionary."""
    if raw_arguments is None:
        return {}
    if isinstance(raw_arguments, dict):
        return dict(raw_arguments)
    if isinstance(raw_arguments, str):
        parsed = json.loads(raw_arguments)
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must decode to a JSON object.")
        return parsed
    return dict(raw_arguments)


def execute_tool_call(
    tool_name: str,
    raw_arguments: Any,
    logger: logging.Logger,
) -> dict[str, Any]:
    """Execute a tool selected by Gemini and return a dictionary result."""
    try:
        arguments = normalize_tool_arguments(raw_arguments)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        log_tool_error(logger, tool_name, exc, {"raw_arguments": str(raw_arguments)})
        return {"error": f"Invalid tool arguments: {exc}"}

    # Log the LLM's dynamic tool-selection decision and arguments.
    log_agent_decision(
        logger,
        decision="call_tool",
        tool_name=tool_name,
        arguments=arguments,
    )

    if tool_name == "search_destination_guide":
        query = arguments.get("query", "")
        results = search_destination_guide(query=query, logger=logger)
        return {"results": results}

    if tool_name == "get_weather_forecast":
        city = arguments.get("city", "")
        date_or_month = arguments.get("date_or_month", "")
        try:
            return get_weather_forecast(
                city=city,
                date_or_month=date_or_month,
                logger=logger,
            )
        except (InvalidInputError, MissingDestinationDataError, ToolExecutionError) as exc:
            # Return the error to Gemini so it can inform the user without fabricating data.
            return {"error": str(exc)}

    unknown_error = f"Unsupported tool requested: '{tool_name}'."
    log_tool_error(logger, tool_name, unknown_error, arguments)
    return {"error": unknown_error}


def run_agent(
    user_query: str,
    client: Any = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    logger: logging.Logger | None = None,
) -> str:
    """Run TripMate's Gemini tool-calling loop for a natural-language user query.

    Args:
        user_query: Question or request from the user.
        client: Optional Gemini-compatible client (useful for unit/integration testing).
        max_iterations: Maximum number of LLM round-trips before stopping.
        logger: Optional structured logger instance.

    Returns:
        The final natural-language response from the assistant.
    """
    settings = load_settings()
    active_logger = (
        logger
        if logger is not None
        else setup_logger(
            log_file=settings.log_file,
            level=settings.log_level,
            logger_name="tripmate.agent",
        )
    )

    # Validate user input before contacting Gemini.
    try:
        cleaned_query = validate_user_query(user_query)
    except InvalidInputError as exc:
        log_tool_error(active_logger, "agent", exc, {"user_query": user_query})
        raise

    log_event(
        active_logger,
        event_type="user_query",
        arguments={"query": cleaned_query},
    )

    active_client = client if client is not None else create_gemini_client()
    config = build_gemini_config()
    contents: list[Any] = [build_user_content(cleaned_query)]

    tools_called_count = 0

    for iteration in range(1, max_iterations + 1):
        try:
            response = active_client.models.generate_content(
                model=settings.gemini_model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            log_tool_error(active_logger, "gemini_api", exc, {"iteration": iteration})
            raise ToolExecutionError(f"Gemini API request failed: {exc}") from exc

        function_calls = getattr(response, "function_calls", None) or []

        # If Gemini did not request any tools, return its final answer.
        if not function_calls:
            final_answer = (getattr(response, "text", None) or "").strip()
            if not final_answer:
                error_msg = "The model returned an empty response."
                log_tool_error(active_logger, "agent", error_msg, {"iteration": iteration})
                raise ToolExecutionError(error_msg)

            decision_label = "respond_after_tools" if tools_called_count > 0 else "respond_directly"
            log_agent_decision(
                active_logger,
                decision=decision_label,
                arguments={"iteration": iteration, "tools_called": tools_called_count},
            )
            log_event(
                active_logger,
                event_type="final_response",
                decision=decision_label,
                result=final_answer,
            )
            return final_answer

        # Record the model's function-call turn in the conversation contents.
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None) is not None:
            contents.append(candidates[0].content)
        else:
            contents.append(build_model_function_call_content(function_calls))

        # Execute each tool chosen by Gemini and return results with role='user'.
        response_parts = []
        for fc in function_calls:
            tools_called_count += 1
            tool_result = execute_tool_call(
                tool_name=fc.name,
                raw_arguments=getattr(fc, "args", None),
                logger=active_logger,
            )
            response_parts.append(
                build_function_response_part(
                    tool_name=fc.name,
                    response_data=tool_result,
                )
            )

        contents.append(build_function_response_content(response_parts))

    limit_message = f"Agent exceeded the maximum tool-call limit ({max_iterations})."
    log_tool_error(active_logger, "agent", limit_message, {"query": cleaned_query})
    raise ToolExecutionError(limit_message)
