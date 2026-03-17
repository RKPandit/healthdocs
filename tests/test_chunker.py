from app.services.chunker import chunk_document
from app.services.parser import ParsedDocument, ParsedPage


def test_chunk_document_metadata():
    parsed = ParsedDocument(
        filename="test.pdf",
        pages=[
            ParsedPage(text="A " * 600, page_number=1),
            ParsedPage(text="B " * 600, page_number=2),
        ],
    )
    chunks = chunk_document(parsed)

    assert len(chunks) > 0
    for chunk in chunks:
        assert "source" in chunk.metadata
        assert chunk.metadata["source"] == "test.pdf"
        assert "page" in chunk.metadata
        assert "chunk_index" in chunk.metadata


def test_chunk_indices_are_sequential():
    parsed = ParsedDocument(
        filename="test.pdf",
        pages=[
            ParsedPage(text="Hello world. " * 200, page_number=1),
        ],
    )
    chunks = chunk_document(parsed)
    indices = [c.metadata["chunk_index"] for c in chunks]
    assert indices == list(range(len(chunks)))


def test_chunk_empty_document():
    parsed = ParsedDocument(filename="empty.pdf", pages=[])
    chunks = chunk_document(parsed)
    assert chunks == []
