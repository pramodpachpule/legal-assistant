import hashlib
import re
import json
from typing import List, Dict, Any
from pathlib import Path
import tiktoken
from src.logger import get_logger, setup_logging

logger = get_logger("chunk")

# ---- Section regex ----
SECTION_REGEX = re.compile(
    r"(?:^|\n)\s*(\d+)\.\s+",
    re.MULTILINE,
)

# ---- Token config ----
ENC = tiktoken.get_encoding("cl100k_base")
MAX_TOKENS = 8000 


#---- Helper functions ----
def _token_count(text: str) -> int:
    return len(ENC.encode(text))


def _split_by_tokens(text: str, max_tokens: int) -> List[str]:
    tokens = ENC.encode(text)
    return [
        ENC.decode(tokens[i : i + max_tokens])
        for i in range(0, len(tokens), max_tokens)
    ]


#---- create chunk id ----
def make_chunk_id(act_code: str, section_number: int, content: str) -> str:
    hash8 = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    return f"{act_code}_s{section_number}_{hash8}"

#---- Main chunking function ----
def chunk_by_section(
    pages: List[Dict[str, Any]],
    filename: str,
    act_title: str,
) -> List[Dict[str, Any]]:
    """
    Chunk legal text by section with token-size validation.
    Oversized sections are split into sub-chunks.
    """

    chunks = []
    current_section = None
    buffer = []
    page_numbers = set()

    def flush_section():
        nonlocal buffer, page_numbers, current_section

        if current_section is None or not buffer:
            return

        base_content = (
            f"Section {current_section} of {act_title}\n"
            + " ".join(buffer).strip()
        )

        # ---- Token validation & split ----
        token_count = _token_count(base_content)

        if token_count <= MAX_TOKENS:
            chunks.append(
                {
                    "id": make_chunk_id(filename, current_section, base_content),
                    "section_number": str(current_section),
                    "text": base_content,
                    "filename": filename,
                    "page_numbers": sorted(page_numbers),
                }
            )
        else:
            # Split large section safely
            sub_chunks = _split_by_tokens(base_content, MAX_TOKENS)

            for idx, sub_text in enumerate(sub_chunks, start=1):
                labeled_text = (
                    f"Section {current_section} of {act_title} "
                    f"(Part {idx})\n{sub_text.strip()}"
                )

                chunks.append(
                    {
                        "id": make_chunk_id(
                            filename,
                            current_section,
                            labeled_text,
                        ),
                        "section_number": str(current_section),
                        "text": labeled_text,
                        "filename": filename,
                        "page_numbers": sorted(page_numbers),
                    }
                )

        buffer = []
        page_numbers = set()

    # ---- Main loop ----
    for page in pages:
        page_no = page["page_number"]
        text = page["text"]

        splits = SECTION_REGEX.split(text)

        if len(splits) == 1:
            if current_section is not None:
                buffer.append(text)
                page_numbers.add(page_no)
            continue

        for i in range(1, len(splits), 2):
            sec_no = int(splits[i])
            sec_text = splits[i + 1].strip()

            # Flush previous section
            flush_section()

            current_section = sec_no
            buffer.append(f"{sec_no}. {sec_text}")
            page_numbers.add(page_no)

    # Flush last section
    flush_section()

    return chunks


def chunk_pdfs_by_section(
    input_dir: str,
    output_dir: str,
    *,
    overwrite: bool = False,
) -> int:
    """
    Chunk extracted text of all PDFs (JSON pages) in a directory by sections.

    Args:
        input_dir: Directory containing cleaned page-level JSON files
        output_dir: Directory to write section-chunked JSON files
        overwrite: Whether to overwrite existing chunk files

    Returns:
        int: Number of successfully processed documents
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_path}")

    processed = 0

    for json_file in input_path.rglob("*.json"):
        try:
            output_file = output_path / json_file.name

            if output_file.exists() and not overwrite:
                logger.info(f"Skipping (exists): {json_file.name}")
                continue

            logger.info(f"Chunking: {json_file.name}")

            with open(json_file, "r", encoding="utf-8") as f:
                pages: List[Dict] = json.load(f)

            # ---- Basic validation ----
            if not pages:
                logger.warning(f"Empty document: {json_file.name}")
                continue

            act_title = json_file.stem.replace("_", " ")

            chunks = chunk_by_section(
                pages=pages,
                filename=json_file.name,
                act_title=act_title,
            )

            if not chunks:
                logger.warning(f"No chunks generated: {json_file.name}")
                continue

            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)

            processed += 1

        except Exception as e:
            logger.exception(f"Failed to chunk {json_file.name}: {e}")

    logger.info(f"Chunking completed for {processed} documents")
    return processed

if __name__ == "__main__":
    setup_logging()
    input_dir = r"data\extracted_pages"
    output_dir = r"data\chunks"
    chunk_pdfs_by_section(input_dir, output_dir)