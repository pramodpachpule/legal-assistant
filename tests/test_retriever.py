import pytest
import asyncio
from src.rag.retriever import Retriever
from src.rag.config import RAGConfig
from src.rag.models import RetrievedChunk


def test_build_filter_none():
    r = object.__new__(Retriever)
    assert r._build_filter(None) is None


def test_build_filter_list():
    r = object.__new__(Retriever)
    assert r._build_filter([1, 2]) == {"section_number": {"$in": ["1", "2"]}}


def test_build_filter_str():
    r = object.__new__(Retriever)
    assert r._build_filter("1") == {"section_number": "1"}


def test_parse_matches():
    r = object.__new__(Retriever)
    matches = [
        {"metadata": {"text": "foo", "filename": "f1", "section_number": "1", "page_numbers": [1]}, "score": 0.9}
    ]
    res = r._parse_matches(matches)
    assert isinstance(res[0], RetrievedChunk)
    assert res[0].text == "foo"


def test_retrieve_empty_query_raises():
    r = object.__new__(Retriever)
    r.config = RAGConfig()
    import asyncio

    with pytest.raises(ValueError):
        asyncio.run(r.retrieve(""))
