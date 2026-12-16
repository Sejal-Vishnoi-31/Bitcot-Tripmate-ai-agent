"""RAG tool for searching TripMate destination guides."""

import logging
from pathlib import Path
from typing import Any, List

from tripmate.config import load_settings
from tripmate.rag.loader import load_destination_chunks
from tripmate.rag.vector_store import (
    generate_embeddings,
    load_embedding_model,
    search_similar_chunks,
)
from tripmate.utils.exceptions import (
    InvalidInputError,
    MissingDestinationDataError,
    ToolExecutionError,
)
from tripmate.utils.logger import log_tool_error, log_tool_result
from tripmate.utils.validators import validate_user_query

# Simple in-memory cache so repeated queries reuse loaded chunks and embeddings.
_RAG_CACHE: dict[str, Any] = {
    "destinations_dir": None,
    "model_name": None,
    "model": None,
    "chunks": None,
    "embeddings": None,
}


def clear_guide_cache() -> None:
    """Reset the cached destination chunks, embeddings, and model."""
    _RAG_CACHE["destinations_dir"] = None
    _RAG_CACHE["model_name"] = None
    _RAG_CACHE["model"] = None
    _RAG_CACHE["chunks"] = None
    _RAG_CACHE["embeddings"] = None


def _get_or_build_index(
    destinations_dir: Path,
    model_name: str,
    model: Any = None,
    use_cache: bool = True,
) -> tuple[list[dict[str, str]], Any, Any]:
    """Load chunks and compute embeddings, using the cache when allowed."""
    cache_matches = (
        use_cache
        and model is None
        and _RAG_CACHE["destinations_dir"] == str(destinations_dir)
        and _RAG_CACHE["model_name"] == model_name
        and _RAG_CACHE["chunks"] is not None
        and _RAG_CACHE["embeddings"] is not None
    )
    if cache_matches:
        return (
            _RAG_CACHE["chunks"],
            _RAG_CACHE["embeddings"],
            _RAG_CACHE["model"],
        )

    chunks = load_destination_chunks(destinations_dir=destinations_dir)
    active_model = model if model is not None else load_embedding_model(model_name)
    chunk_texts = [chunk["text"] for chunk in chunks]
    chunk_embeddings = generate_embeddings(
        chunk_texts, model=active_model, model_name=model_name
    )

    if use_cache and model is None:
        _RAG_CACHE["destinations_dir"] = str(destinations_dir)
        _RAG_CACHE["model_name"] = model_name
        _RAG_CACHE["model"] = active_model
        _RAG_CACHE["chunks"] = chunks
        _RAG_CACHE["embeddings"] = chunk_embeddings

    return chunks, chunk_embeddings, active_model


def search_destination_guide(
    query: str,
    top_k: int = 3,
    destinations_dir: Path | str | None = None,
    model: Any = None,
    logger: logging.Logger | None = None,
    use_cache: bool = True,
) -> List[str]:
    """Search destination guide documents and return the top matching chunks.

    Args:
        query: Natural-language question about destination travel info.
        top_k: Maximum number of matching chunks to return (default: 3).
        destinations_dir: Optional custom directory containing destination files.
        model: Optional embedding model instance (useful for testing/mocking).
        logger: Optional structured logger for recording results and errors.
        use_cache: Whether to reuse cached chunks and embeddings across calls.

    Returns:
        A list of up to `top_k` relevant text chunks, or a clear status message
        if the query is invalid or destination data is unavailable.
    """
    try:
        cleaned_query = validate_user_query(query)
    except InvalidInputError as exc:
        if logger is not None:
            log_tool_error(logger, "search_destination_guide", exc, {"query": query})
        return [f"Invalid query: {exc}"]

    settings = load_settings()
    target_dir = Path(destinations_dir) if destinations_dir is not None else settings.destinations_dir

    try:
        chunks, chunk_embeddings, active_model = _get_or_build_index(
            destinations_dir=target_dir,
            model_name=settings.embedding_model,
            model=model,
            use_cache=use_cache,
        )
        matches = search_similar_chunks(
            query=cleaned_query,
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
            model=active_model,
            model_name=settings.embedding_model,
            top_k=top_k,
        )
    except (MissingDestinationDataError, ToolExecutionError) as exc:
        if logger is not None:
            log_tool_error(
                logger,
                "search_destination_guide",
                exc,
                {"query": cleaned_query},
            )
        return [f"Destination data is unavailable: {exc}"]
    except Exception as exc:
        wrapped = ToolExecutionError(f"Unexpected search error: {exc}")
        if logger is not None:
            log_tool_error(
                logger,
                "search_destination_guide",
                wrapped,
                {"query": cleaned_query},
            )
        return [f"Destination guide search failed: {wrapped}"]

    if not matches:
        no_match_msg = "No relevant destination guide information found for your query."
        if logger is not None:
            log_tool_result(
                logger,
                "search_destination_guide",
                {"query": cleaned_query},
                {"matches": 0},
            )
        return [no_match_msg]

    results = [match["text"] for match in matches]
    if logger is not None:
        log_tool_result(
            logger,
            "search_destination_guide",
            {"query": cleaned_query},
            {"matches": len(results)},
        )
    return results
