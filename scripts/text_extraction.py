import re
from collections import Counter
from pathlib import Path

import fitz


def extract_pages(pdf_path: Path):
    doc = fitz.open(pdf_path)
    return [
        {"page_number": i + 1, "text": page.get_text("text")}
        for i, page in enumerate(doc)
    ]


def learn_headers_and_footers(
    pages,
    top_n=3,
    bottom_n=3,
    min_pages_ratio=0.4,
):
    header_counter = Counter()
    footer_counter = Counter()
    total_pages = len(pages)

    for page in pages:
        lines = [l.strip() for l in page["text"].splitlines() if l.strip()]
        if not lines:
            continue

        for line in lines[:top_n]:
            header_counter[line] += 1

        for line in lines[-bottom_n:]:
            footer_counter[line] += 1

    headers = {
        line
        for line, count in header_counter.items()
        if count / total_pages >= min_pages_ratio
    }
    footers = {
        line
        for line, count in footer_counter.items()
        if count / total_pages >= min_pages_ratio
    }

    return headers, footers


def clean_page_text(text, headers, footers):
    lines = text.splitlines()
    cleaned = []
    total = len(lines)

    for i, line in enumerate(lines):
        stripped = line.strip()

        if i <= 2 and stripped in headers:
            continue

        if i >= total - 3 and stripped in footers:
            continue

        if i >= total - 3 and stripped.isdigit() and len(stripped) <= 4:
            continue

        cleaned.append(line)

    text = "\n".join(cleaned)
    return re.sub(r"\n{2,}", "\n", text).strip()


def remove_toc(text: str) -> str:
    upper = text.upper()
    for marker in (
        "ARRANGEMENT OF SECTIONS",
        "ARRANGEMENT OF CHAPTERS",
        "TABLE OF CONTENTS",
        "CONTENTS",
    ):
        if marker in upper:
            return text.split(marker, 1)[-1]
    return text

from pathlib import Path
from typing import List, Dict
import json
import logging

# --------------------------------------------------
# Logger
# --------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# --------------------------------------------------
# Core Processing
# --------------------------------------------------
def process_doc_folder(input_dir: str, output_dir: str) -> int:
    """
    Process all PDF files in a directory recursively,
    clean headers/footers, and store page-wise JSON output.
    Args:
        input_dir (str): Directory containing PDF files
        output_dir (str): Directory to write cleaned JSON files
    Returns:
        int: Number of successfully processed PDF files
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    processed_count = 0

    for pdf_file in input_dir.rglob("*.pdf"):
        try:
            logger.info(f"Processing: {pdf_file}")

            pages: List[Dict] = extract_pages(pdf_file)
            headers, footers = learn_headers_and_footers(pages)

            cleaned_pages = [
                {
                    "page_number": page["page_number"],
                    "text": clean_page_text(
                        page["text"],
                        headers=headers,
                        footers=footers,
                    ),
                }
                for page in pages
            ]

            output_file = output_dir / pdf_file.relative_to(input_dir)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(output_file.with_suffix(".json"), "w", encoding="utf-8") as f:
                json.dump(cleaned_pages, f, ensure_ascii=False, indent=2)

            processed_count += 1

        except Exception as e:
            logger.exception(f"Failed to process {pdf_file}: {e}")

    logger.info(f"Completed processing {processed_count} PDFs")
    return processed_count


# --------------------------------------------------
# CLI Entry
# --------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Clean PDF text by removing learned headers and footers."
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Directory containing PDF files",
    )
    parser.add_argument(
        "output_dir",
        type=str,
        help="Directory to write cleaned JSON files",
    )
    args = parser.parse_args()
    process_doc_folder(args.input_dir, args.output_dir)

