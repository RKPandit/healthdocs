import logging

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.services.parser import ParsedDocument

logger = logging.getLogger(__name__)


def chunk_document(parsed: ParsedDocument) -> list[Document]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: list[Document] = []
    chunk_index = 0

    for page in parsed.pages:
        texts = splitter.split_text(page.text)
        for text in texts:
            doc = Document(
                page_content=text,
                metadata={
                    "source": parsed.filename,
                    "page": page.page_number,
                    "chunk_index": chunk_index,
                },
            )
            all_chunks.append(doc)
            chunk_index += 1

    logger.info("Created %d chunks from %s", len(all_chunks), parsed.filename)
    return all_chunks
