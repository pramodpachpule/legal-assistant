from dataclasses import dataclass


@dataclass
class LLMConfig:
    chat_model: str = "gpt-4o-mini"
    max_tokens: int = 8000
    embedding_model: str = "text-embedding-3-small"
    dimension: int = 1536
    batch_size: int = 50
    workers: int = 4
    timeout: float = 10.0
    pinecone_index: str = "legal-assistant-index"
    pinecone_namespace: str = "default"