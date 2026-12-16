"""Configuration management for TripMate.

Loads settings from environment variables (and an optional `.env` file)
so that API keys and runtime options are never hardcoded in source code.
"""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root directory (e.g., e:\tripmate-agent)
BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    gemini_api_key: str
    gemini_model: str
    embedding_model: str
    log_level: str
    log_file: Path
    data_dir: Path
    destinations_dir: Path
    weather_data_file: Path


def load_settings(env_file: Path | None = None) -> Settings:
    """Load configuration from `.env` (if present) and environment variables.

    Args:
        env_file: Optional path to a custom `.env` file. Defaults to `<BASE_DIR>/.env`.

    Returns:
        A populated, immutable `Settings` instance.
    """
    target_env = env_file if env_file is not None else BASE_DIR / ".env"
    load_dotenv(dotenv_path=target_env, override=False)

    data_dir = BASE_DIR / "data"
    log_file_raw = os.getenv("LOG_FILE", "logs/tripmate.jsonl")
    log_file_path = Path(log_file_raw)
    if not log_file_path.is_absolute():
        log_file_path = BASE_DIR / log_file_path

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip(),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
        log_file=log_file_path,
        data_dir=data_dir,
        destinations_dir=data_dir / "destinations",
        weather_data_file=data_dir / "weather" / "mock_weather.json",
    )


def validate_gemini_api_key(settings: Settings) -> None:
    """Ensure that a non-empty Gemini API key is configured.

    Raises:
        ValueError: If `GEMINI_API_KEY` is missing or still set to the example placeholder.
    """
    if not settings.gemini_api_key or settings.gemini_api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env and set a valid API key."
        )
