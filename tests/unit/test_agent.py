"""Unit tests for the TripMate Gemini dynamic tool-calling agent."""

import json
import sys
from types import SimpleNamespace

import pytest

from tripmate.agent import create_gemini_client, run_agent
from tripmate.utils.exceptions import InvalidInputError, ToolExecutionError
from tripmate.utils.logger import setup_logger


def _close_handlers(logger) -> None:
    """Close file handlers so temporary log directories clean up cleanly."""
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def _make_function_call(name: str, args: dict):
    return SimpleNamespace(name=name, args=args)


def _make_gemini_response(text: str | None = None, function_calls: list | None = None):
    model_content = SimpleNamespace(role="model", parts=[])
    return SimpleNamespace(
        text=text,
        function_calls=function_calls or [],
        candidates=[SimpleNamespace(content=model_content)],
    )


class FakeGeminiClient:
    """Sequential fake Gemini client returning scripted generate_content responses."""

    def __init__(self, responses: list):
        self._responses = list(responses)
        self.calls: list[dict] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs):
        self.calls.append(
            {
                "model": kwargs.get("model"),
                "contents": list(kwargs.get("contents", [])),
                "config": kwargs.get("config"),
            }
        )
        if not self._responses:
            raise AssertionError("No more scripted fake Gemini responses left.")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def test_agent_rag_tool_selection(monkeypatch, tmp_path):
    logger = setup_logger(log_file=tmp_path / "rag_only.jsonl", logger_name="test_agent_rag")
    monkeypatch.setattr(
        "tripmate.agent.search_destination_guide",
        lambda query, logger=None: [
            "Destination: Tokyo, Japan\nSection: LOCAL CUSTOMS\nTipping is not customary."
        ],
    )

    fake_client = FakeGeminiClient(
        [
            _make_gemini_response(
                function_calls=[
                    _make_function_call("search_destination_guide", {"query": "Tokyo tipping customs"})
                ]
            ),
            _make_gemini_response(text="In Tokyo, tipping is not customary."),
        ]
    )

    answer = run_agent("Should I tip in Tokyo?", client=fake_client, logger=logger)

    assert "not customary" in answer
    assert len(fake_client.calls) == 2

    # Confirm Gemini conversation history only uses 'user' and 'model' roles.
    second_call_contents = fake_client.calls[1]["contents"]
    roles = [getattr(c, "role", None) for c in second_call_contents]
    assert roles == ["user", "model", "user"]
    assert all(role in {"user", "model"} for role in roles)

    response_turn = second_call_contents[-1]
    part_response = response_turn.parts[0].function_response.response
    assert "Tipping is not customary" in part_response["results"][0]

    _close_handlers(logger)


def test_agent_weather_tool_selection(monkeypatch, tmp_path):
    logger = setup_logger(log_file=tmp_path / "weather_only.jsonl", logger_name="test_agent_weather")
    monkeypatch.setattr(
        "tripmate.agent.get_weather_forecast",
        lambda city, date_or_month, logger=None: {
            "city": city,
            "month": "April",
            "conditions": "Mild spring weather",
            "temp_range_c": {"min": 10, "max": 19},
            "is_mock_data": True,
        },
    )

    fake_client = FakeGeminiClient(
        [
            _make_gemini_response(
                function_calls=[
                    _make_function_call(
                        "get_weather_forecast",
                        {"city": "Tokyo", "date_or_month": "April"},
                    )
                ]
            ),
            _make_gemini_response(
                text="Tokyo in April has mild spring weather (10-19°C, mock estimate)."
            ),
        ]
    )

    answer = run_agent("What is the weather in Tokyo in April?", client=fake_client, logger=logger)

    assert "Tokyo" in answer
    assert "10-19°C" in answer
    _close_handlers(logger)


def test_agent_multi_tool_selection_for_packing(monkeypatch, tmp_path):
    logger = setup_logger(log_file=tmp_path / "multi.jsonl", logger_name="test_agent_multi")
    called_tools: list[str] = []

    def fake_guide(query, logger=None):
        called_tools.append("search_destination_guide")
        return ["Destination: Reykjavik, Iceland\nSection: PACKING TIPS\nBring waterproof and windproof layers."]

    def fake_weather(city, date_or_month, logger=None):
        called_tools.append("get_weather_forecast")
        return {
            "city": "Reykjavik",
            "month": "January",
            "conditions": "Cold and windy with snow",
            "temp_range_c": {"min": -3, "max": 2},
            "is_mock_data": True,
        }

    monkeypatch.setattr("tripmate.agent.search_destination_guide", fake_guide)
    monkeypatch.setattr("tripmate.agent.get_weather_forecast", fake_weather)

    fake_client = FakeGeminiClient(
        [
            _make_gemini_response(
                function_calls=[
                    _make_function_call("search_destination_guide", {"query": "Reykjavik packing tips"}),
                    _make_function_call("get_weather_forecast", {"city": "Reykjavik", "date_or_month": "January"}),
                ]
            ),
            _make_gemini_response(
                text="Pack warm layers and a waterproof windproof jacket for Reykjavik in January (-3 to 2°C, mock weather)."
            ),
        ]
    )

    answer = run_agent("What should I pack for Reykjavik in January?", client=fake_client, logger=logger)

    assert called_tools == ["search_destination_guide", "get_weather_forecast"]
    assert "waterproof" in answer

    # Confirm both function responses were returned in one 'user' turn.
    second_call_contents = fake_client.calls[1]["contents"]
    assert [getattr(c, "role", None) for c in second_call_contents] == ["user", "model", "user"]
    response_parts = second_call_contents[-1].parts
    assert len(response_parts) == 2
    assert response_parts[0].function_response.name == "search_destination_guide"
    assert response_parts[1].function_response.name == "get_weather_forecast"
    _close_handlers(logger)


def test_agent_no_tool_response(tmp_path):
    logger = setup_logger(log_file=tmp_path / "direct.jsonl", logger_name="test_agent_direct")
    fake_client = FakeGeminiClient(
        [
            _make_gemini_response(
                text="Hello! I am TripMate. Ask me about Tokyo, Bangkok, Barcelona, or Reykjavik."
            )
        ]
    )

    answer = run_agent("Hello!", client=fake_client, logger=logger)

    assert "TripMate" in answer
    assert len(fake_client.calls) == 1
    _close_handlers(logger)


def test_agent_unsupported_booking_request(tmp_path):
    logger = setup_logger(log_file=tmp_path / "booking.jsonl", logger_name="test_agent_booking")
    fake_client = FakeGeminiClient(
        [
            _make_gemini_response(
                text="I'm sorry, TripMate currently cannot book flights, hotels, or tickets."
            )
        ]
    )

    answer = run_agent("Book my flight to Tokyo tomorrow.", client=fake_client, logger=logger)

    assert "cannot book" in answer.lower()
    records = [
        json.loads(line)
        for line in (tmp_path / "booking.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(
        r["event_type"] == "final_response" and r["decision"] == "respond_directly"
        for r in records
    )
    _close_handlers(logger)


@pytest.mark.parametrize("bad_query", ["", "   ", None])
def test_agent_invalid_input_raises(tmp_path, bad_query):
    logger = setup_logger(log_file=tmp_path / "invalid.jsonl", logger_name="test_agent_invalid")
    fake_client = FakeGeminiClient([])

    with pytest.raises(InvalidInputError):
        run_agent(bad_query, client=fake_client, logger=logger)

    assert len(fake_client.calls) == 0
    _close_handlers(logger)


def test_agent_handles_tool_execution_failure_gracefully(monkeypatch, tmp_path):
    logger = setup_logger(log_file=tmp_path / "tool_err.jsonl", logger_name="test_agent_tool_err")

    def failing_weather(city, date_or_month, logger=None):
        raise ToolExecutionError("Weather dataset is corrupted.")

    monkeypatch.setattr("tripmate.agent.get_weather_forecast", failing_weather)

    fake_client = FakeGeminiClient(
        [
            _make_gemini_response(
                function_calls=[
                    _make_function_call(
                        "get_weather_forecast",
                        {"city": "Tokyo", "date_or_month": "April"},
                    )
                ]
            ),
            _make_gemini_response(
                text="I could not retrieve weather data right now due to a dataset error."
            ),
        ]
    )

    answer = run_agent("What is the weather in Tokyo in April?", client=fake_client, logger=logger)

    assert "could not retrieve weather data" in answer.lower()
    response_turn = fake_client.calls[1]["contents"][-1]
    assert response_turn.role == "user"
    assert "Weather dataset is corrupted." in response_turn.parts[0].function_response.response["error"]
    _close_handlers(logger)


def test_agent_max_iteration_limit(monkeypatch, tmp_path):
    logger = setup_logger(log_file=tmp_path / "max_iter.jsonl", logger_name="test_agent_max_iter")
    monkeypatch.setattr(
        "tripmate.agent.search_destination_guide",
        lambda query, logger=None: ["Sample chunk"],
    )

    # Return tool calls on every turn so the loop hits max_iterations=2.
    fake_client = FakeGeminiClient(
        [
            _make_gemini_response(function_calls=[_make_function_call("search_destination_guide", {"query": "Tokyo"})]),
            _make_gemini_response(function_calls=[_make_function_call("search_destination_guide", {"query": "Tokyo"})]),
        ]
    )

    with pytest.raises(ToolExecutionError, match="maximum tool-call limit"):
        run_agent("Tell me about Tokyo", client=fake_client, max_iterations=2, logger=logger)

    assert len(fake_client.calls) == 2
    _close_handlers(logger)


def test_create_gemini_client_missing_api_key(monkeypatch):
    # Provide a minimal fake google.genai module so this test checks API key validation offline.
    fake_genai = SimpleNamespace(Client=lambda api_key: SimpleNamespace(api_key=api_key))
    fake_google = SimpleNamespace(genai=fake_genai)
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setenv("GEMINI_API_KEY", "")

    with pytest.raises(ToolExecutionError, match="GEMINI_API_KEY"):
        create_gemini_client()
