"""Document loader and text chunker for TripMate destination guides.

Reads the destination text files in data/destinations/ and splits each guide
into smaller section-based chunks while keeping destination and section metadata.
"""

from pathlib import Path
import re

from tripmate.config import load_settings
from tripmate.utils.exceptions import MissingDestinationDataError

# The four official destination guides expected for TripMate.
DESTINATION_FILES = (
    "tokyo.txt",
    "bangkok.txt",
    "barcelona.txt",
    "reykjavik.txt",
)

# Match uppercase section headings such as "VISA & ENTRY" or "PACKING TIPS".
SECTION_HEADER_PATTERN = re.compile(r"^[A-Z0-9 &/\-]{3,50}$")


def read_destination_file(file_path: Path) -> str:
    """Read text from a single destination file and verify it is not empty."""
    if not file_path.exists() or not file_path.is_file():
        raise MissingDestinationDataError(
            f"Destination guide file is missing: '{file_path}'."
        )

    try:
        content = file_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise MissingDestinationDataError(
            f"Could not read destination guide file '{file_path}': {exc}"
        ) from exc

    if not content:
        raise MissingDestinationDataError(
            f"Destination guide file is empty: '{file_path.name}'."
        )

    return content


def extract_destination_name(text: str, fallback_name: str) -> str:
    """Extract a readable destination name from the guide header or filename."""
    for line in text.splitlines():
        cleaned_line = line.strip()
        if cleaned_line.upper().startswith("DESTINATION GUIDE:"):
            raw_name = cleaned_line.split(":", 1)[1].strip()
            if raw_name:
                return raw_name.title()

    return fallback_name.replace("_", " ").title()


def chunk_destination_text(
    text: str,
    destination: str,
    source_file: str,
) -> list[dict[str, str]]:
    """Split a destination guide into meaningful section-based chunks.

    Each chunk includes the destination name and section title so vector search
    can match both topic and city accurately.
    """
    chunks: list[dict[str, str]] = []
    current_section = "GENERAL"
    current_lines: list[str] = []

    def save_current_chunk() -> None:
        body = " ".join(current_lines).strip()
        if not body:
            return
        chunk_text = f"Destination: {destination}\nSection: {current_section}\n{body}"
        chunks.append(
            {
                "destination": destination,
                "section": current_section,
                "source_file": source_file,
                "text": chunk_text,
            }
        )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Skip the top guide title and assessment disclaimer note.
        upper_line = line.upper()
        if upper_line.startswith("DESTINATION GUIDE:"):
            continue
        if line.startswith("Note: This is a simplified reference document"):
            continue

        # Start a new chunk whenever an uppercase section heading appears.
        if SECTION_HEADER_PATTERN.fullmatch(line) and any(ch.isalpha() for ch in line):
            save_current_chunk()
            current_section = line
            current_lines = []
        else:
            current_lines.append(line)

    save_current_chunk()
    return chunks


def load_destination_chunks(
    destinations_dir: Path | str | None = None,
    filenames: tuple[str, ...] | list[str] = DESTINATION_FILES,
) -> list[dict[str, str]]:
    """Load and chunk all configured destination guide files."""
    if destinations_dir is None:
        target_dir = load_settings().destinations_dir
    else:
        target_dir = Path(destinations_dir)

    if not target_dir.exists() or not target_dir.is_dir():
        raise MissingDestinationDataError(
            f"Destinations folder does not exist: '{target_dir}'."
        )

    all_chunks: list[dict[str, str]] = []
    for filename in filenames:
        file_path = target_dir / filename
        text = read_destination_file(file_path)
        destination = extract_destination_name(text, fallback_name=file_path.stem)
        file_chunks = chunk_destination_text(
            text=text,
            destination=destination,
            source_file=file_path.name,
        )
        if not file_chunks:
            raise MissingDestinationDataError(
                f"No usable content chunks found in '{file_path.name}'."
            )
        all_chunks.extend(file_chunks)

    return all_chunks
