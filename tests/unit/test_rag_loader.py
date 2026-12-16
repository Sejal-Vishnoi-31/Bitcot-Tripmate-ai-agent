"""Unit tests for destination guide loading and chunking."""

import pytest

from tripmate.rag.loader import (
    DESTINATION_FILES,
    chunk_destination_text,
    extract_destination_name,
    load_destination_chunks,
)
from tripmate.utils.exceptions import MissingDestinationDataError


def test_load_real_destination_files():
    """Verify all four real destination files load and produce 5 section chunks each."""
    chunks = load_destination_chunks()

    assert len(chunks) == 20
    destinations = {chunk["destination"] for chunk in chunks}
    assert destinations == {
        "Tokyo, Japan",
        "Bangkok, Thailand",
        "Barcelona, Spain",
        "Reykjavik, Iceland",
    }

    sections = {chunk["section"] for chunk in chunks}
    assert "VISA & ENTRY" in sections
    assert "BEST TIME TO VISIT" in sections
    assert "LOCAL CUSTOMS" in sections
    assert "PACKING TIPS" in sections
    assert "SAFETY & HEALTH" in sections


def test_chunk_destination_text_keeps_metadata_and_skips_note():
    sample_text = (
        "DESTINATION GUIDE: TOKYO, JAPAN\n\n"
        "Note: This is a simplified reference document created for a technical assessment exercise.\n\n"
        "PACKING TIPS\n"
        "Comfortable walking shoes are essential.\n\n"
        "LOCAL CUSTOMS\n"
        "Tipping is not customary.\n"
    )
    chunks = chunk_destination_text(
        sample_text,
        destination="Tokyo, Japan",
        source_file="tokyo.txt",
    )

    assert len(chunks) == 2
    assert chunks[0]["destination"] == "Tokyo, Japan"
    assert chunks[0]["section"] == "PACKING TIPS"
    assert chunks[0]["source_file"] == "tokyo.txt"
    assert "Destination: Tokyo, Japan" in chunks[0]["text"]
    assert "Section: PACKING TIPS" in chunks[0]["text"]
    assert "Comfortable walking shoes" in chunks[0]["text"]
    assert "simplified reference document" not in chunks[0]["text"]


def test_extract_destination_name_fallback():
    assert extract_destination_name("Just plain text", "barcelona") == "Barcelona"


def test_missing_destination_file_raises(tmp_path):
    # Create only 1 of the 4 expected files so missing files trigger an error.
    (tmp_path / "tokyo.txt").write_text("DESTINATION GUIDE: TOKYO, JAPAN\n\nPACKING TIPS\nShoes.", encoding="utf-8")

    with pytest.raises(MissingDestinationDataError, match="missing"):
        load_destination_chunks(destinations_dir=tmp_path, filenames=DESTINATION_FILES)


def test_empty_destination_file_raises(tmp_path):
    (tmp_path / "tokyo.txt").write_text("   \n  ", encoding="utf-8")

    with pytest.raises(MissingDestinationDataError, match="empty"):
        load_destination_chunks(destinations_dir=tmp_path, filenames=("tokyo.txt",))
