from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


def _make_mock_embeddings(dim=384):
    """Create a mock that passes isinstance(mock, Embeddings) check."""
    mock = MagicMock(spec=Embeddings)
    mock.embed_documents.return_value = [[0.1] * dim]
    mock.embed_query.return_value = [0.1] * dim
    return mock


@patch("app.services.vector_store.get_embedding_model")
def test_add_and_count_documents(mock_get_embed, tmp_data_dir):
    from app.services.vector_store import add_documents, get_document_count, reset_store

    reset_store()

    mock_embed = _make_mock_embeddings()
    mock_embed.embed_documents.return_value = [[0.1] * 384, [0.2] * 384]
    mock_get_embed.return_value = mock_embed

    meta = {"source": "test.txt", "page": 1}
    docs = [
        Document(page_content="Test content 1", metadata={**meta, "chunk_index": 0}),
        Document(page_content="Test content 2", metadata={**meta, "chunk_index": 1}),
    ]

    count = add_documents(docs)
    assert count == 2
    assert get_document_count() == 2

    reset_store()


@patch("app.services.vector_store.get_embedding_model")
def test_add_documents_incremental(mock_get_embed, tmp_data_dir):
    from app.services.vector_store import add_documents, get_document_count, reset_store

    reset_store()

    mock_embed = _make_mock_embeddings()
    mock_get_embed.return_value = mock_embed

    meta1 = {"source": "a.txt", "page": 1, "chunk_index": 0}
    doc1 = [Document(page_content="First", metadata=meta1)]
    add_documents(doc1)
    assert get_document_count() == 1

    mock_embed.embed_documents.return_value = [[0.2] * 384]
    meta2 = {"source": "b.txt", "page": 1, "chunk_index": 0}
    doc2 = [Document(page_content="Second", metadata=meta2)]
    add_documents(doc2)
    assert get_document_count() == 2

    reset_store()
