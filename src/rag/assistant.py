import asyncio
import json
import logging
import os
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from src.logger import get_logger
from src.utils import log_latency

from .config import RAGConfig
from .models import Answer, RetrievedChunk, RewrittenQuery
from .models import REWRITTEN_QUERY_SCHEMA 
from .prompts import QUERY_REWRITE_SYSTEM_PROMPT
from .prompts import PromptBuilder
from .tools import TOOL_SCHEMA, get_legal_documents

load_dotenv()
logger = get_logger("agent")


class ToolCallingLegalAgent:
    """
    Production-grade, multi-turn Legal RAG agent
    with correct OpenAI tool-calling semantics.
    """

    MAX_TURNS = 6  # user+assistant pairs

    def __init__(self, config: Optional[RAGConfig] = None):
        self.config = config or RAGConfig()

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set")

        self.client = OpenAI(api_key=api_key)
        self.tools = TOOL_SCHEMA

        # Persistent conversation memory
        self.history: List[dict] = [
            {"role": "system", "content": PromptBuilder.SYSTEM_PROMPT}
        ]

    # --------------------------------------------------
    # Public API
    # --------------------------------------------------
    async def answer(self, query: str) -> Answer:
        if not query or not query.strip():
            raise ValueError("Query must be non-empty")

        logger.info("New query received")

        with log_latency(logger, "agent.total_latency"):
            rewritten = await self._preprocess_query(query)
            query = rewritten.rewritten_query
            logger.info(f"Rewritten query: {query}")
            # 1️⃣ Add user message
            self.history.append({"role": "user", "content": query})
            self._trim_history()

            try:
                # 2️⃣ First LLM call (may request tools)
                assistant_msg = await self._call_llm(self.history, tools=True)

                # 🔹 ALWAYS append assistant message first
                self.history.append(assistant_msg)

                # 3️⃣ Tool execution if requested
                if assistant_msg.tool_calls:
                    sources = await self._execute_tools(assistant_msg.tool_calls)

                    # 4️⃣ Final LLM call (no tools)
                    final_msg = await self._call_llm(self.history, tools=False)

                    self.history.append(final_msg)
                    self._trim_history()

                    return Answer(
                        text=final_msg.content,
                        sources=sources,
                    )

                # 5️⃣ No tools → direct answer
                self._trim_history()
                return Answer(text=assistant_msg.content, sources=[])

            except Exception:
                logger.exception("Agent failed")
                return Answer(
                    text="An internal error occurred while answering the query.",
                    sources=[],
                )

    # --------------------------------------------------
    # Tool execution
    # --------------------------------------------------
    async def _execute_tools(self, tool_calls) -> List[RetrievedChunk]:
        all_sources: List[RetrievedChunk] = []

        for call in tool_calls:
            tool_result = None

            try:
                if call.function.name != "get_legal_documents":
                    tool_result = {"error": "Unknown tool"}
                else:
                    args = json.loads(call.function.arguments)
                    logger.info(f"Executing tool: {call.function.name} with args: {args}")
                    tool_result = await asyncio.wait_for(
                        get_legal_documents(**args),
                        timeout=15.0,
                    )
                    logger.info(f"Tool result: {tool_result}")

                    # Convert tool result dicts to RetrievedChunk safely (ignore extra keys)
                    if isinstance(tool_result, list):
                        for c in tool_result:
                            if not isinstance(c, dict):
                                continue
                            try:
                                rc = RetrievedChunk(
                                    text=c.get("text", ""),
                                    filename=c.get("filename", ""),
                                    section_number=c.get("section_number", None),
                                    page_numbers=c.get("page_numbers", []),
                                    score=c.get("score", 0.0),
                                )
                                all_sources.append(rc)
                            except Exception:
                                logger.exception("Failed to parse tool result chunk")
                    else:
                        logger.debug("Tool result not a list; skipping conversion")

            except asyncio.TimeoutError:
                logger.warning("Tool timeout")
                tool_result = {"error": "Tool timeout"}

            except Exception as e:
                logger.exception("Tool execution failed")
                tool_result = {"error": str(e)}

            # 🔹 REQUIRED tool message
            self.history.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(tool_result),
                }
            )

        return all_sources

    # --------------------------------------------------
    # LLM wrapper
    # --------------------------------------------------
    async def _call_llm(self, messages: list, tools: bool):
        label = "llm.call.with_tools" if tools else "llm.call.final"
        llm_logger = get_logger("llm")

        # Defensive check: ensure model ID is a string and not a BaseModel/class
        model = getattr(self.config, "chat_model", None)
        if not isinstance(model, str):
            raise TypeError(
                "RAGConfig.chat_model must be a model ID string (e.g. 'gpt-4o-mini'), "
                f"got {type(model).__name__} instead."
            )

        try:
            with log_latency(llm_logger, label):
                def _sync_call():
                    return self.client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tools=self.tools if tools else None,
                        tool_choice="auto" if tools else None,
                        temperature=0.0,
                        max_tokens=self.config.max_tokens,
                    )

                response = await asyncio.to_thread(_sync_call)

                return response.choices[0].message

        except OpenAIError as e:
            llm_logger.exception("OpenAI API error")
            raise RuntimeError("LLM call failed") from e
    
    # --------------------------------------------------
    # Query preprocessing (rewriting)
    # --------------------------------------------------
    async def _preprocess_query(self, query: str) -> RewrittenQuery:
        llm_logger = get_logger("query_rewriter")

        try:
            with log_latency(llm_logger, "query.rewrite"):
                def _sync_call():
                    return self.client.responses.parse(
                        model="gpt-4o-mini",
                        input=[
                            {
                                "role": "system",
                                "content": QUERY_REWRITE_SYSTEM_PROMPT,
                            },
                            {
                                "role": "user",
                                "content": query,
                            },
                        ],
                        text_format=RewrittenQuery
                    )

                response = await asyncio.to_thread(_sync_call)
                return response.output_parsed

        except Exception:
            llm_logger.exception("Query preprocessing failed")
            return RewrittenQuery(rewritten_query=query)

    # --------------------------------------------------
    # History management
    # --------------------------------------------------
    def _trim_history(self):
        """
        Keep system prompt + last N turns.
        Preserves tool-call integrity.
        """
        if len(self.history) <= 1:
            return

        max_msgs = self.MAX_TURNS * 2
        self.history = [self.history[0]] + self.history[-max_msgs:]




if __name__ == "__main__":
    import asyncio

    logging.basicConfig(level=logging.INFO)

    agent = ToolCallingLegalAgent()

    async def test_agent():
        query = "What is Section 1 of Bharatiya Nagarik Suraksha Sanhita 2023?"
        answer = await agent.answer(query)
        print("Answer:", answer.text)
        print("Sources:", answer.sources)

    asyncio.run(test_agent())
