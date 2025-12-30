from dataclasses import dataclass


@dataclass
class RAGConfig:
    chat_model: str = "gpt-4.1"
    top_k: int = 1
    score_threshold: float = 0.4
    max_tokens: int = 8000
    index_name: str = "legal-assistant-index"
    namespace: str = "default"
