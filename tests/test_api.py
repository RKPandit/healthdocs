import io
from unittest.mock import patch


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"
    assert "llm_provider" in data
    assert "documents_indexed" in data


def test_upload_unsupported_type(client):
    file = io.BytesIO(b"some data")
    resp = client.post("/upload", files={"file": ("data.csv", file, "text/csv")})
    assert resp.status_code == 400
    assert "Unsupported" in resp.json()["detail"]


@patch("app.api.routes.add_documents")
@patch("app.api.routes.chunk_document")
@patch("app.api.routes.parse_document")
def test_upload_text_file(mock_parse, mock_chunk, mock_add, client, sample_text_content):
    from langchain_core.documents import Document

    from app.services.parser import ParsedDocument, ParsedPage

    mock_parse.return_value = ParsedDocument(
        filename="policy.txt",
        pages=[ParsedPage(text=sample_text_content, page_number=1)],
    )
    meta = {"source": "policy.txt", "page": 1}
    mock_chunk.return_value = [
        Document(page_content="chunk1", metadata={**meta, "chunk_index": 0}),
        Document(page_content="chunk2", metadata={**meta, "chunk_index": 1}),
    ]
    mock_add.return_value = 2

    file = io.BytesIO(sample_text_content.encode())
    resp = client.post("/upload", files={"file": ("policy.txt", file, "text/plain")})
    assert resp.status_code == 201
    data = resp.json()
    assert data["filename"] == "policy.txt"
    assert data["num_chunks"] == 2
    assert "document_id" in data


@patch("app.api.routes.ask_question")
def test_ask_endpoint(mock_ask, client):
    from langchain_core.documents import Document

    mock_ask.return_value = {
        "answer": "Yes, MRI is covered.",
        "source_documents": [
            Document(
                page_content="covers diagnostic imaging such as MRI",
                metadata={"source": "policy.txt", "page": 1, "chunk_index": 0},
            )
        ],
    }

    resp = client.post("/ask", json={"question": "Does this cover MRI?"})
    assert resp.status_code == 200
    data = resp.json()
    assert "MRI" in data["answer"]
    assert len(data["sources"]) == 1
    assert data["sources"][0]["document_name"] == "policy.txt"


def test_ask_empty_question(client):
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422
