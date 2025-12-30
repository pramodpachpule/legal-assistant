import os
import time
from typing import Any, Dict, List, Optional

from pinecone import Pinecone, ServerlessSpec

from dotenv import load_dotenv
load_dotenv()


REQUIRED_METADATA_FIELDS = {
    "filename",
    "section_number",
    "page_numbers",
    "text",
}

# ---------------------------
# Pinecone Vector Store
# ---------------------------
class PineconeStore:
    def __init__(
        self,
        index_name: str,
        namespace: str,
        dimension: int = 1536,
        metric: str = "cosine",
        cloud: str = "aws",
        region: str = "us-east-1",
    ):
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY not set")

        self.index_name = index_name
        self.namespace = namespace
        self.dimension = dimension
        self.metric = metric

        self.client = Pinecone(api_key=api_key)
        self._ensure_index(cloud, region)
        self._validate_index_schema()

        self.index = self.client.Index(self.index_name)

    # ------------------ Index lifecycle ------------------

    def _ensure_index(self, cloud, region):
        existing = [i.name for i in self.client.list_indexes()]
        if self.index_name in existing:
            return

        self.client.create_index(
            name=self.index_name,
            dimension=self.dimension,
            metric=self.metric,
            spec=ServerlessSpec(cloud=cloud, region=region),
        )

        self._wait_until_ready()

    def _wait_until_ready(self, timeout=300):
        start = time.time()
        while time.time() - start < timeout:
            desc = self.client.describe_index(self.index_name)
            if desc.status["ready"]:
                return
            time.sleep(2)
        raise TimeoutError("Index not ready")

    def _validate_index_schema(self):
        desc = self.client.describe_index(self.index_name)
        if desc.dimension != self.dimension:
            raise RuntimeError("Index dimension mismatch")
        if desc.metric != self.metric:
            raise RuntimeError("Index metric mismatch")

    # ------------------ Validation ------------------

    def _validate_metadata(self, metadata: Dict[str, Any]):
        missing = REQUIRED_METADATA_FIELDS - metadata.keys()
        if missing:
            raise ValueError(f"Missing metadata fields: {missing}")

    # ------------------ CRUD ------------------

    def upsert(self, vectors: List[Dict[str, Any]]):
        items = []

        for v in vectors:
            if len(v["values"]) != self.dimension:
                raise ValueError("Vector dimension mismatch")

            self._validate_metadata(v["metadata"])

            items.append(
                (
                    v["id"],
                    v["values"],
                    v["metadata"],
                )
            )

        return self.index.upsert(vectors=items, namespace=self.namespace)

    def query(
        self,
        vector: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
    ):
        res: Any = self.index.query(
            vector=vector,
            top_k=top_k,
            namespace=self.namespace,
            filter=filters,
            include_metadata=True,
            include_values=False,
        )

        return [
            {"id": m.id, "score": m.score, "metadata": m.metadata}
            for m in res.matches
            if m.score >= min_score
        ]

    def delete_by_doc(self, id: str):
        return self.index.delete(filter={"id": {"$eq": id}}, namespace=self.namespace)

    def delete_namespace(self):
        return self.index.delete(delete_all=True, namespace=self.namespace)
