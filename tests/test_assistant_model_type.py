import pytest
import asyncio

from src.rag.assistant import ToolCallingLegalAgent


class DummyConfig:
    pass


def test_call_llm_rejects_non_string_model():
    agent = object.__new__(ToolCallingLegalAgent)
    # Provide a non-string chat_model (class object)
    cfg = DummyConfig()
    cfg.chat_model = DummyConfig
    cfg.max_tokens = 10
    agent.config = cfg
    agent.tools = []
    agent.client = None  # should not be used because check happens first

    with pytest.raises(TypeError) as exc:
        asyncio.run(agent._call_llm([], tools=False))

    assert "RAGConfig.chat_model must be a model ID string" in str(exc.value)
