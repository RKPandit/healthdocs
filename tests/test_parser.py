import pytest

from app.services.parser import parse_document


def test_parse_text_file(sample_text_file):
    result = parse_document(sample_text_file)
    assert result.filename == "test_policy.txt"
    assert len(result.pages) == 1
    assert "HEALTH INSURANCE POLICY" in result.pages[0].text
    assert result.pages[0].page_number == 1


def test_parse_empty_text_file(tmp_data_dir):
    file_path = tmp_data_dir / "empty.txt"
    file_path.write_text("")
    result = parse_document(file_path)
    assert result.filename == "empty.txt"
    assert len(result.pages) == 0


def test_parse_unsupported_file(tmp_data_dir):
    file_path = tmp_data_dir / "data.csv"
    file_path.write_text("a,b,c")
    with pytest.raises(ValueError, match="Unsupported file type"):
        parse_document(file_path)
