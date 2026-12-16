"""Simple NumPy vector search using Sentence Transformers embeddings.

Generates normalized embeddings for destination chunks and user queries,
then ranks chunks by cosine similarity without an external vector database.
"""

from typing import Any

import numpy as np

from tripmate.utils.exceptions import ToolExecutionError

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Any:
    """Load a SentenceTransformer embedding model by name."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ToolExecutionError(
            "The 'sentence-transformers' package is not installed. "
            "Run 'pip install -r requirements.txt' first."
        ) from exc

    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise ToolExecutionError(
            f"Failed to load embedding model '{model_name}': {exc}"
        ) from exc


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """L2-normalize embeddings so dot product equals cosine similarity."""
    array = np.asarray(embeddings, dtype=np.float32)
    if array.size == 0:
        return array

    if array.ndim == 1:
        array = array.reshape(1, -1)

    norms = np.linalg.norm(array, axis=1, keepdims=True)
    # Prevent division by zero when a vector contains only zeros.
    safe_norms = np.where(norms == 0, 1.0, norms)
    return array / safe_norms


def generate_embeddings(
    texts: list[str],
    model: Any = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> np.ndarray:
    """Generate normalized embeddings for a list of strings."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    active_model = model if model is not None else load_embedding_model(model_name)

    try:
        raw_embeddings = active_model.encode(texts)
    except Exception as exc:
        raise ToolExecutionError(f"Failed to generate embeddings: {exc}") from exc

    return normalize_embeddings(np.asarray(raw_embeddings, dtype=np.float32))


def cosine_similarity_scores(
    query_embedding: np.ndarray,
    chunk_embeddings: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between one query vector and all chunk vectors."""
    if query_embedding.size == 0 or chunk_embeddings.size == 0:
        return np.array([], dtype=np.float32)

    norm_query = normalize_embeddings(query_embedding)
    norm_chunks = normalize_embeddings(chunk_embeddings)

    if norm_query.shape[1] != norm_chunks.shape[1]:
        raise ToolExecutionError(
            "Embedding dimension mismatch between query and stored chunks."
        )

    # Because both arrays are unit-normalized, dot product equals cosine similarity.
    return np.dot(norm_chunks, norm_query[0])


def search_similar_chunks(
    query: str,
    chunks: list[dict[str, Any]],
    chunk_embeddings: np.ndarray | None = None,
    model: Any = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    top_k: int = 3,
    min_score: float = 0.0,
) -> list[dict[str, Any]]:
    """Return the top_k most similar chunks for a user query."""
    if not query or not query.strip() or not chunks or top_k <= 0:
        return []

    active_model = model
    if chunk_embeddings is None:
        if active_model is None:
            active_model = load_embedding_model(model_name)
        chunk_texts = [chunk["text"] for chunk in chunks]
        chunk_embeddings = generate_embeddings(
            chunk_texts, model=active_model, model_name=model_name
        )

    query_embedding = generate_embeddings(
        [query], model=active_model, model_name=model_name
    )
    scores = cosine_similarity_scores(query_embedding, chunk_embeddings)
    if scores.size == 0:
        return []

    # Sort indices from highest similarity score to lowest.
    ranked_indices = np.argsort(scores)[::-1]

    results: list[dict[str, Any]] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score <= min_score:
            continue
        matched_chunk = dict(chunks[int(idx)])
        matched_chunk["score"] = score
        results.append(matched_chunk)
        if len(results) >= top_k:
            break

    return results
