import asyncio
from typing import List, Optional, Union

from src.llm.embeddings import EmbeddingService
from src.llm.vector_store import PineconeStore
from src.logger import get_logger
from src.utils import log_latency

from .config import RAGConfig
from .models import RetrievedChunk

logger = get_logger("retriever")

# ---------------------------
# Document Retriever
# ---------------------------

class Retriever:
    """Retriever for legal documents using vector search and metadata filtering."""

    _semaphore = asyncio.Semaphore(15)

    def __init__(self, config: RAGConfig):
        self.config = config
        self.embedding_service = EmbeddingService(max_workers=1, batch_size=1)
        self.store = PineconeStore(
            index_name=config.index_name,
            namespace=config.namespace,
        )

    async def retrieve(
        self,
        query: str,
        section_number: Optional[Union[str, List[str]]] = None,
        timeout: float = 15.0,
    ) -> List[RetrievedChunk]:
        """
        Retrieve legal relevant context to the query.
        
        Args:
        query: str - The legal query string (Ex. "What is Section 1 of Bharatiya Nagarik Suraksha Sanhita 2023?")
        section_number: Optional[Union[str, List[str]]] - Optional section number(s) to filter results.
        timeout: float - The maximum time to wait for retrieval.

        Returns:
        List of RetrievedChunk objects containing the retrieved documents.
        """

        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string")

        async with self._semaphore:
            try:
                with log_latency(logger, "retriever.total_latency"):
                    embedding = await asyncio.wait_for(
                        asyncio.to_thread(self.embedding_service.embed, query),
                        timeout=timeout,
                    )
                    pinecone_filter = self._build_filter(section_number)
                    top_k = len(section_number) if isinstance(section_number, list) else self.config.top_k
                    matches = await asyncio.to_thread(
                        self.store.query,
                        vector=embedding,
                        top_k=top_k,
                        filters=pinecone_filter,
                        min_score=self.config.score_threshold,
                    )
                    logger.info(f"Retrieved {len(matches)} chunks for query are:\n {matches}")
                    results = self._parse_matches(matches)

                    return results

            except asyncio.TimeoutError:
                logger.warning("Retrieval timed out")
                return []

            except Exception:
                logger.exception("Retrieval failed")
                return []

    # ------------------ Helpers ------------------ #

    def _build_filter(
        self,
        section_number: Optional[Union[str, List[str]]],
    ) -> Optional[dict]:
        if not section_number:
            return None

        if isinstance(section_number, list):
            return {"section_number": {"$in": [str(s) for s in section_number]}}

        return {"section_number": section_number}

    def _parse_matches(self, matches: list) -> List[RetrievedChunk]:
        return [
            RetrievedChunk(
                text=(m.get("metadata") or {}).get("text", ""),
                filename=(m.get("metadata") or {}).get("filename", "unknown"),
                section_number=(m.get("metadata") or {}).get("section_number"),
                page_numbers=(m.get("metadata") or {}).get("page_numbers", []),
                score=m.get("score", 0.0),
            )
            for m in matches
        ]
