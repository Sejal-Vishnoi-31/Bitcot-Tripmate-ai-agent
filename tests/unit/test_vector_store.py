"""Unit tests for NumPy vector embeddings and cosine similarity search."""

import numpy as np
import pytest

from tripmate.rag.vector_store import (
    cosine_similarity_scores,
    generate_embeddings,
    normalize_embeddings,
    search_similar_chunks,
)
from tripmate.utils.exceptions import ToolExecutionError


class MockEmbeddingModel:
    """Deterministic offline embedding model for unit testing."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "tokyo" in lower or "cherry" in lower else 0.0,
                    1.0 if "bangkok" in lower or "temple" in lower else 0.0,
                    1.0 if "reykjavik" in lower or "northern lights" in lower else 0.0,
                    1.0 if "pack" in lower or "shoes" in lower else 0.0,
                ]
            )
        return np.array(vectors, dtype=np.float32)


def test_normalize_embeddings_unit_length_and_zero_safe():
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalized = normalize_embeddings(vectors)

    assert np.isclose(np.linalg.norm(normalized[0]), 1.0)
    assert np.allclose(normalized[1], [0.0, 0.0])


def test_generate_embeddings_with_mock_model():
    model = MockEmbeddingModel()
    embeddings = generate_embeddings(["Tokyo packing tips", ""], model=model)

    assert embeddings.shape == (2, 4)
    assert np.isclose(np.linalg.norm(embeddings[0]), 1.0)
    assert np.allclose(embeddings[1], [0.0, 0.0, 0.0, 0.0])


def test_cosine_similarity_scores_deterministic():
    query_vec = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    chunk_vecs = np.array(
        [
            [2.0, 0.0, 0.0],   # Exact same direction -> 1.0
            [0.0, 1.0, 0.0],   # Orthogonal -> 0.0
            [-1.0, 0.0, 0.0],  # Opposite -> -1.0
        ],
        dtype=np.float32,
    )
    scores = cosine_similarity_scores(query_vec, chunk_vecs)

    assert np.allclose(scores, [1.0, 0.0, -1.0])


def test_cosine_similarity_dimension_mismatch_raises():
    query_vec = np.array([[1.0, 0.0]], dtype=np.float32)
    chunk_vecs = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ToolExecutionError, match="dimension mismatch"):
        cosine_similarity_scores(query_vec, chunk_vecs)


def test_search_similar_chunks_ranks_and_handles_empty():
    chunks = [
        {"destination": "Tokyo, Japan", "section": "PACKING TIPS", "text": "Tokyo pack walking shoes"},
        {"destination": "Bangkok, Thailand", "section": "LOCAL CUSTOMS", "text": "Bangkok temple etiquette"},
        {"destination": "Reykjavik, Iceland", "section": "BEST TIME TO VISIT", "text": "Reykjavik northern lights"},
    ]
    model = MockEmbeddingModel()

    results = search_similar_chunks(
        query="What should I pack for Tokyo?",
        chunks=chunks,
        model=model,
        top_k=2,
    )

    assert len(results) == 1
    assert results[0]["destination"] == "Tokyo, Japan"
    assert results[0]["score"] > 0.9

    # Irrelevant query with 0 similarity returns empty list safely.
    no_match = search_similar_chunks(
        query="Moon base hotel prices",
        chunks=chunks,
        model=model,
        top_k=3,
    )
    assert no_match == []
    assert search_similar_chunks(query="", chunks=chunks, model=model) == []
    assert search_similar_chunks(query="Tokyo", chunks=[], model=model) == []
