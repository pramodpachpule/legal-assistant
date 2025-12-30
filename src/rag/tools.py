import logging
from typing import List, Optional, Union

from .config import RAGConfig
from .retriever import Retriever

logger = logging.getLogger(__name__)

_config = RAGConfig()
_retriever = None  # created lazily to avoid heavy initialization on import


async def get_legal_documents(
    query: str,
    section_number: Optional[Union[str, List[str]]] = None,
):
    """
    Retrieve legal relevant context to the query.

    Args:
    query: str - The legal query string (Ex. "What is Section 1 of Bharatiya Nagarik Suraksha Sanhita 2023?")
    section_number: Optional[Union[str, List[str]]] - Optional section number(s) to filter results.
    
    Returns:
    List of retrieved documents with metadata.
    """
    try:
        global _retriever
        if _retriever is None:
            _retriever = Retriever(_config)

        docs = await _retriever.retrieve(
            query=query,
            section_number=section_number,
        )

        # Convert to JSON-safe structure
        return [
            {
                "text": d.text,
                "filename": d.filename,
                "section_number": d.section_number,
                "page_numbers": d.page_numbers,
                "score": d.score,
            }
            for d in docs
        ]

    except Exception as e:
        logger.exception("Document retrieval failed")
        return {
            "error": "Document retrieval failed",
            "details": str(e),
        }


TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_legal_documents",
            "description": "Retrieve legal documents relevant to the query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The legal query string",
                    },
                    "section_number": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "array", "items": {"type": "string"}},
                        ],
                        "description": "Optional section number(s)",
                    },
                },
                "required": ["query"],
            },
        },
    }
]


if __name__ == "__main__":
    import asyncio
    query = "give me section 103 of Bharatiya Nagarik Suraksha Sanhita 2023"
    section_number = "103"
    results = asyncio.run(get_legal_documents(query, section_number))

    for doc in results:
        print(f"Filename: {doc['filename']}")
        print(f"Section: {doc['section_number']}")
        print(f"Score: {doc['score']}")
        print(f"Text: {doc['text'][:200]}...")
        print("-" * 40)
