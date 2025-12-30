import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI
from .config import LLMConfig
load_dotenv()


# ---------------------------
# Configuration
# ---------------------------
_config = LLMConfig()
DEFAULT_MODEL = _config.embedding_model
DEFAULT_DIM = _config.dimension
DEFAULT_BATCH_SIZE = _config.batch_size
DEFAULT_MAX_WORKERS = _config.workers
DEFAULT_TIMEOUT = _config.timeout

MAX_RETRIES = 5
INITIAL_BACKOFF = 0.5  # seconds
MAX_BACKOFF = 8.0


# ---------------------------
# Exceptions
# ---------------------------
class EmbeddingServiceError(RuntimeError):
    pass


# ---------------------------
# Utility: batching
# ---------------------------

def batch_texts(items: List[str], batch_size: int) -> List[List[str]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]

# ---------------------------
# Embedding Worker
# ---------------------------

def embed_batch(texts: List[str], model: str, timeout: float) -> List[List[float]]:
    """
    Single batch embedding with retries + backoff.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EmbeddingServiceError("OPENAI_API_KEY not set")

    client = OpenAI(api_key=api_key, timeout=timeout)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.embeddings.create(model=model, input=texts)
            return [item.embedding for item in response.data]

        except Exception as e:
            if attempt == MAX_RETRIES:
                raise EmbeddingServiceError(
                    f"Embedding batch failed after {MAX_RETRIES} retries"
                ) from e

            backoff = min(MAX_BACKOFF, INITIAL_BACKOFF * (2 ** (attempt - 1)))
            backoff += random.uniform(0, 0.25)
            time.sleep(backoff)

    raise EmbeddingServiceError("Embedding batch failed without exception")


# ---------------------------
# Main Service
# ---------------------------

class EmbeddingService:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        dim: int = DEFAULT_DIM,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_workers: int = DEFAULT_MAX_WORKERS,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.model = model
        self.dim = dim
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.timeout = timeout

    def embed(self, text: str) -> List[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        batches = batch_texts(texts, self.batch_size)
        
        results: List[Optional[List[List[float]]]] = [None] * len(batches)

        workers = min(self.max_workers, len(batches))

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(embed_batch, batch, self.model, self.timeout): idx
                for idx, batch in enumerate(batches)
            }

            for future in as_completed(futures):
                idx = futures[future]
                results[idx] = future.result()

        # Flatten while preserving order
        embeddings: List[List[float]] = []
        for batch_result in results:
            if not batch_result:
                continue
            embeddings.extend(batch_result)

        return embeddings
