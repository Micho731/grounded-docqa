import os
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.pop("OPENAI_API_KEY", None)          # tests never call the real API


@pytest.fixture(scope="session")
def qa():
    from docqa.config import Settings
    from docqa.llm import FakeLLM
    from docqa.pipeline import DocQA
    s = Settings(); s.embeddings = "local"
    return DocQA(s, llm=FakeLLM())
