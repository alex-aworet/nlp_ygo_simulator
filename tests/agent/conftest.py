"""Agent tests run with the lexical tools (src/agent/tools.py, LexicalBackend): no retrieval model
is loaded. The real tools are checked in tests/agent/test_tools.py, which loads them only if asked."""
import pytest

from src.agent import tools


@pytest.fixture(autouse=True)
def lexical_tools():
    tools.set_backend(tools.LexicalBackend())
    yield
    tools.set_backend(None)
