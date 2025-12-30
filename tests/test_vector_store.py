import pytest
from src.llm.vector_store import PineconeStore, REQUIRED_METADATA_FIELDS


def test_required_metadata_constant():
    assert "filename" in REQUIRED_METADATA_FIELDS
    assert "section_number" in REQUIRED_METADATA_FIELDS
    assert "page_numbers" in REQUIRED_METADATA_FIELDS
    assert "text" in REQUIRED_METADATA_FIELDS


def test_validate_metadata_raises_for_missing():
    store = object.__new__(PineconeStore)
    with pytest.raises(ValueError) as exc:
        store._validate_metadata({"filename": "x"})
    assert "Missing metadata fields" in str(exc.value)
