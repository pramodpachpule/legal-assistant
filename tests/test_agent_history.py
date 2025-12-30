from src.rag.assistant import ToolCallingLegalAgent


def test_trim_history_keeps_system_and_last_turns():
    agent = object.__new__(ToolCallingLegalAgent)
    # set MAX_TURNS small for test
    agent.MAX_TURNS = 2
    # create history: system + many messages
    agent.history = [{"role": "system", "content": "sys"}] + [
        {"role": "user", "content": f"u{i}"} if i % 2 == 0 else {"role": "assistant", "content": f"a{i}"}
        for i in range(10)
    ]

    agent._trim_history()
    # after trim should be system + last MAX_TURNS*2 messages
    assert agent.history[0]["role"] == "system"
    assert len(agent.history) == 1 + (agent.MAX_TURNS * 2)
