import logging
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


@dataclass
class ParsedPage:
    text: str
    page_number: int


@dataclass
class ParsedDocument:
    filename: str
    pages: list[ParsedPage] = field(default_factory=list)


def parse_document(path: Path) -> ParsedDocument:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: {SUPPORTED_EXTENSIONS}")

    if suffix == ".pdf":
        return _parse_pdf(path)
    return _parse_text(path)


def _parse_pdf(path: Path) -> ParsedDocument:
    logger.info("Parsing PDF: %s", path.name)
    doc = pymupdf.open(str(path))
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append(ParsedPage(text=text, page_number=i + 1))
    doc.close()
    logger.info("Extracted %d non-empty pages from %s", len(pages), path.name)
    return ParsedDocument(filename=path.name, pages=pages)


def _parse_text(path: Path) -> ParsedDocument:
    logger.info("Parsing text file: %s", path.name)
    text = path.read_text(encoding="utf-8")
    pages = [ParsedPage(text=text, page_number=1)] if text.strip() else []
    return ParsedDocument(filename=path.name, pages=pages)
