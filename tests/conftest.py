import os
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# Set test env vars before importing app modules
os.environ.setdefault("LLM_PROVIDER", "openai")
os.environ.setdefault("LLM_MODEL", "gpt-4o")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-key")
os.environ.setdefault("DATA_DIR", "/tmp/healthdocs_test_data")


@pytest.fixture(autouse=True)
def _clean_settings_cache():
    """Clear settings cache between tests."""
    from app.core.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def tmp_data_dir(tmp_path):
    with patch.dict(os.environ, {"DATA_DIR": str(tmp_path)}):
        from app.core.config import get_settings

        get_settings.cache_clear()
        yield tmp_path
        get_settings.cache_clear()


@pytest.fixture
def client(tmp_data_dir):
    from app.services.vector_store import reset_store

    reset_store()
    from app.main import create_app

    app = create_app()
    with TestClient(app) as c:
        yield c
    reset_store()


@pytest.fixture
def sample_text_content():
    return (
        "HEALTH INSURANCE POLICY\n\n"
        "Section 1: Coverage\n"
        "This policy covers inpatient and outpatient services including "
        "diagnostic imaging such as MRI and CT scans. "
        "Emergency room visits are covered with a $250 copay.\n\n"
        "Section 2: Exclusions\n"
        "Cosmetic procedures are not covered under this plan. "
        "Experimental treatments require prior authorization.\n\n"
        "Section 3: Deductibles\n"
        "The annual deductible is $1,500 for individual coverage "
        "and $3,000 for family coverage."
    )


@pytest.fixture
def sample_text_file(tmp_data_dir, sample_text_content):
    raw_dir = tmp_data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    file_path = raw_dir / "test_policy.txt"
    file_path.write_text(sample_text_content)
    return file_path
