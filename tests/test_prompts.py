from src.rag.prompts import PromptBuilder


def test_build_includes_context_and_query():
    msgs = PromptBuilder.build("CTX", "What is X?")
    assert isinstance(msgs, list) and len(msgs) == 2
    assert "CTX" in msgs[1]["content"]
    assert "What is X?" in msgs[1]["content"]
