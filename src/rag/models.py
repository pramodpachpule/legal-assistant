from dataclasses import dataclass
from typing import List, Optional
from pydantic import BaseModel, Field

@dataclass
class RetrievedChunk:
    text: str
    filename: str
    section_number: Optional[str]
    page_numbers: List[int]
    score: float


@dataclass
class Answer:
    text: str
    sources: List[RetrievedChunk]

from pydantic import BaseModel, Field
from typing import Optional


class RewrittenQuery(BaseModel):
    rewritten_query: str = Field(description="Cleaned, precise legal query suitable for retrieval")


REWRITTEN_QUERY_SCHEMA = {
    "type": "object",
    "properties": {
        "rewritten_query": {"type": "string"},
    },
    "required": ["rewritten_query", ],
    "additionalProperties": False,
}


