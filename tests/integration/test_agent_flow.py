"""Integration test for TripMate's end-to-end multi-tool Gemini agent flow."""

import json
from types import SimpleNamespace

import numpy as np

from tripmate.agent import run_agent
from tripmate.tools.guide_tool import clear_guide_cache
from tripmate.utils.logger import setup_logger


class OfflineKeywordEmbeddingModel:
    """Deterministic offline embedding model used to exercise real RAG retrieval."""

    KEYWORDS = [
        "tokyo",
        "bangkok",
        "barcelona",
        "reykjavik",
        "pack",
        "packing",
        "shoes",
        "rain",
        "waterproof",
        "humidity",
        "layers",
    ]

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            rows.append([1.0 if kw in lower else 0.0 for kw in self.KEYWORDS])
        return np.array(rows, dtype=np.float32)


class ScriptedMultiToolGeminiClient:
    """Simulates Gemini requesting RAG + Weather tools, then composing a final answer."""

    def __init__(self):
        self.round_count = 0
        self.received_contents: list[list] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs):
        self.round_count += 1
        contents = list(kwargs["contents"])
        self.received_contents.append(contents)

        if self.round_count == 1:
            # Round 1: Gemini decides to call both search_destination_guide and get_weather_forecast.
            function_calls = [
                SimpleNamespace(
                    name="search_destination_guide",
                    args={"query": "Tokyo packing tips"},
                ),
                SimpleNamespace(
                    name="get_weather_forecast",
                    args={"city": "Tokyo", "date_or_month": "June"},
                ),
            ]
            return SimpleNamespace(
                text=None,
                function_calls=function_calls,
                candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
            )

        # Round 2: Gemini receives real tool outputs in a 'user' turn (never 'tool' role).
        roles = [getattr(c, "role", None) for c in contents]
        assert roles == ["user", "model", "user"]
        response_turn = contents[-1]
        rag_payload = response_turn.parts[0].function_response.response
        weather_payload = response_turn.parts[1].function_response.response

        final_text = (
            f"For {weather_payload['city']} in {weather_payload['month']}, mock seasonal weather is "
            f"'{weather_payload['conditions']}' ({weather_payload['temp_range_c']['min']}-"
            f"{weather_payload['temp_range_c']['max']}°C). Based on the destination guide: "
            f"{rag_payload['results'][0]}"
        )
        return SimpleNamespace(
            text=final_text,
            function_calls=[],
            candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
        )


def test_complete_multi_tool_packing_flow(monkeypatch, tmp_path):
    """End-to-end: User query -> Gemini selects RAG + Weather -> real tools run -> final answer."""
    clear_guide_cache()
    monkeypatch.setattr(
        "tripmate.tools.guide_tool.load_embedding_model",
        lambda *args, **kwargs: OfflineKeywordEmbeddingModel(),
    )

    log_file = tmp_path / "integration_trace.jsonl"
    logger = setup_logger(log_file=log_file, logger_name="test_integration_flow")
    fake_client = ScriptedMultiToolGeminiClient()

    answer = run_agent(
        "What should I pack for Tokyo in June?",
        client=fake_client,
        logger=logger,
    )

    # Verify real weather and real destination guide content made it into the final answer.
    assert "Tokyo" in answer
    assert "June" in answer
    assert "19-26°C" in answer
    assert "Tokyo, Japan" in answer
    assert fake_client.round_count == 2

    # Verify structured logging recorded the full trace.
    records = [
        json.loads(line)
        for line in log_file.read_text(encoding="utf-8").strip().splitlines()
    ]
    event_types = [r["event_type"] for r in records]
    assert "user_query" in event_types
    assert "agent_decision" in event_types
    assert "tool_call" in event_types
    assert "tool_result" in event_types
    assert "final_response" in event_types

    tool_names = {r.get("tool_name") for r in records if r.get("tool_name")}
    assert tool_names == {"search_destination_guide", "get_weather_forecast"}

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
