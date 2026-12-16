"""Unit tests for the search_destination_guide RAG tool."""

import json

import numpy as np

from tripmate.tools.guide_tool import clear_guide_cache, search_destination_guide
from tripmate.utils.logger import setup_logger


class KeywordVectorMockModel:
    """Offline mock model that maps travel keywords to orthogonal feature axes."""

    FEATURES = [
        "tokyo",
        "bangkok",
        "barcelona",
        "reykjavik",
        "pack",
        "shoes",
        "waterproof",
        "temple",
        "pickpocket",
        "northern lights",
        "cherry",
        "tipping",
        "visa",
    ]

    def encode(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            rows.append([1.0 if feat in lower else 0.0 for feat in self.FEATURES])
        return np.array(rows, dtype=np.float32)


def test_search_destination_guide_returns_relevant_results(tmp_path):
    clear_guide_cache()
    model = KeywordVectorMockModel()
    log_file = tmp_path / "guide_tool.jsonl"
    logger = setup_logger(log_file=log_file, logger_name="test_guide_tool")

    tokyo_results = search_destination_guide(
        "What should I pack for Tokyo walking and cherry blossoms?",
        model=model,
        logger=logger,
        use_cache=False,
    )
    assert 1 <= len(tokyo_results) <= 3
    assert any("Tokyo, Japan" in chunk for chunk in tokyo_results)

    bangkok_results = search_destination_guide(
        "Tell me about Bangkok temple customs",
        model=model,
        logger=logger,
        use_cache=False,
    )
    assert 1 <= len(bangkok_results) <= 3
    assert any("Bangkok, Thailand" in chunk for chunk in bangkok_results)

    barcelona_results = search_destination_guide(
        "Is pickpocketing a safety issue in Barcelona?",
        model=model,
        logger=logger,
        use_cache=False,
    )
    assert 1 <= len(barcelona_results) <= 3
    assert any("Barcelona, Spain" in chunk for chunk in barcelona_results)

    reykjavik_results = search_destination_guide(
        "When can I see the Northern Lights in Reykjavik?",
        model=model,
        logger=logger,
        use_cache=False,
    )
    assert 1 <= len(reykjavik_results) <= 3
    assert any("Reykjavik, Iceland" in chunk for chunk in reykjavik_results)

    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 4
    assert json.loads(lines[0])["tool_name"] == "search_destination_guide"

    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def test_search_destination_guide_handles_empty_and_invalid_queries():
    model = KeywordVectorMockModel()

    empty_res = search_destination_guide("", model=model, use_cache=False)
    assert len(empty_res) == 1
    assert "Invalid query" in empty_res[0]

    whitespace_res = search_destination_guide("   ", model=model, use_cache=False)
    assert len(whitespace_res) == 1
    assert "Invalid query" in whitespace_res[0]

    non_str_res = search_destination_guide(None, model=model, use_cache=False)  # type: ignore[arg-type]
    assert len(non_str_res) == 1
    assert "Invalid query" in non_str_res[0]


def test_search_destination_guide_handles_missing_destination_files(tmp_path):
    model = KeywordVectorMockModel()

    missing_res = search_destination_guide(
        "Packing tips for Tokyo",
        destinations_dir=tmp_path,
        model=model,
        use_cache=False,
    )
    assert len(missing_res) == 1
    assert "Destination data is unavailable" in missing_res[0]
