import glob
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice

from dotenv import load_dotenv

load_dotenv()

from src.llm.embeddings import EmbeddingService
from src.llm.vector_store import PineconeStore

from src.logger import  get_logger, setup_logging

logger = get_logger("ingest")

# -------------------------------------------------
# Utility: batch grouper
# -------------------------------------------------


def _grouper(iterable, n):
    it = iter(iterable)
    while True:
        batch = list(islice(it, n))
        if not batch:
            break
        yield batch


# -------------------------------------------------
# Normalize chunk → vector payload
# -------------------------------------------------


def _normalize_chunk(ch):
    return {
        "id": ch["id"],
        "metadata": {
            "filename": ch.get("filename") or ch.get("source_document_id") or "",
            "section_number": ch.get("section_number", ""),
            "page_numbers": [str(p) for p in ch.get("page_numbers", [])],
            "text": ch.get("text", ""),
        },
    }


# -------------------------------------------------
# Process single chunk JSON file (pure function)
# -------------------------------------------------


def _process_chunk_file(fp: str):
    """
    Returns normalized chunks for one chunk JSON file.
    No embeddings, no I/O side effects.
    """
    import json

    with open(fp, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        logger.warning(f"Unexpected chunk file format (expected list): {fp}")
        return []

    return [_normalize_chunk(ch) for ch in data]




# -------------------------------------------------
# Main ingestion (STREAMING & SAFE)
# -------------------------------------------------

def ingest_folder(
    data_dir: str,
    embed_batch: int = 50,
    upsert_batch: int = 100,
    workers: int = 4,
    skip_upsert: bool = False,
    count_only: bool = False,
):

    json_files = glob.glob(os.path.join(data_dir, "**", "*.json"), recursive=True)


    if not json_files:
        logger.warning(f"No PDF or JSON files found in {data_dir}")
        return


    logger.info(f"Found {len(json_files)} JSON files in {data_dir}")

    # --- Embedding service
    embedder = EmbeddingService(
        batch_size=embed_batch,
        max_workers=workers,
    )

    # --- Vector store
    store = None
    if not skip_upsert:
        pine_api = os.getenv("PINECONE_API_KEY")
        if not pine_api:
            raise RuntimeError("PINECONE_API_KEY not set")

        store = PineconeStore(
            index_name=os.getenv("PINECONE_INDEX_NAME", "legal-assistant-index"),
            namespace=os.getenv("PINECONE_NAMESPACE", "default"),
            dimension=embedder.dim,
        )

    total_chunks = 0

    # -------------------------------------------------
    # Concurrent processing (JSON chunk files or PDFs)
    # -------------------------------------------------

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process_chunk_file, fp): fp for fp in json_files}

        for future in as_completed(futures):
            fp = futures[future]

            try:
                chunks = future.result()
            except Exception:
                logger.exception(f"Failed to process {fp}")
                continue

            if not chunks:
                continue

            total_chunks += len(chunks)

            if count_only:
                logger.info(f"[COUNT ONLY] {fp}: {len(chunks)} chunks")
                continue

            # -------------------------------------------------
            # Streaming embed + upsert
            # -------------------------------------------------

            texts = [c["metadata"]["text"] for c in chunks]
            embeddings = embedder.embed_many(texts)

            vectors = []
            for ch, emb in zip(chunks, embeddings):
                vectors.append(
                    {
                        "id": ch["id"],
                        "values": emb,
                        "metadata": ch["metadata"],
                    }
                )

            if skip_upsert:
                logger.info(f"[DRY RUN] {fp}: {len(vectors)} chunks")
                continue

            for batch in _grouper(vectors, upsert_batch):
                store.upsert(batch)

            logger.info(f"{fp}: {len(vectors)} chunks ingested")

    logger.info(f"Total chunks ingested: {total_chunks}")


# -------------------------------------------------
# CLI
# -------------------------------------------------

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/chunks")
    p.add_argument("--input-dir", dest="data_dir", help=argparse.SUPPRESS)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--upsert-batch", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-upsert", action="store_true")
    p.add_argument("--count-only", action="store_true", help="Only count chunks without calling embeddings or upserting")
    args = p.parse_args()

    setup_logging()

    ingest_folder(
        args.data_dir,
        embed_batch=args.batch_size,
        upsert_batch=args.upsert_batch,
        workers=args.workers,
        skip_upsert=args.skip_upsert,
        count_only=args.count_only,
    )

    logger.info("Done.")
