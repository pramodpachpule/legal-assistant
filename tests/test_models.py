from src.rag.models import RetrievedChunk, Answer


def test_models_dataclasses():
    rc = RetrievedChunk(text="t", filename="f", section_number="1", page_numbers=[1], score=0.5)
    ans = Answer(text="A", sources=[rc])
    assert ans.text == "A"
    assert ans.sources[0].filename == "f"
