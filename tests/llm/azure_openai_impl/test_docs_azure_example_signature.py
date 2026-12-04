"""The "Using Azure OpenAI Models" example in docs/ProgramingWithCore.md must
actually run against the real ``azure_openai_complete_if_cache`` /
``azure_openai_embed`` signatures.

That example predates the PR that consolidated the Azure and plain-OpenAI
implementations into a single module (``lightrag/llm/openai.py``, re-exported
by ``lightrag/llm/azure_openai.py``). The consolidation made ``model`` the
first positional parameter and renamed the Azure endpoint/deployment knobs to
``base_url`` / (the ``model`` argument, optionally backed by the
``AZURE_OPENAI_DEPLOYMENT`` env var), but the doc example was never updated:
it still calls ``azure_openai_complete_if_cache(prompt, ...)`` with no
``model`` argument, and passes ``azure_endpoint=`` / ``deployment_name=``,
neither of which the real functions accept. Any user who copies the
documented pattern verbatim for a custom ``llm_model_func`` or
``embedding_func`` hits a ``TypeError`` on the very first call.

This test extracts the real fenced code block from the doc (so it fails the
moment the two drift apart again) and exercises the ``llm_model_func`` /
``embedding_func`` it defines against a fake Azure client.
"""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.offline

DOC_PATH = Path(__file__).resolve().parents[3] / "docs" / "ProgramingWithCore.md"


def _extract_azure_example_source() -> str:
    """Pull the ```python fenced block under "#### Using Azure OpenAI Models".

    Only the ``llm_model_func`` / ``embedding_func`` definitions are kept:
    the trailing ``rag = LightRAG(...)`` statement needs a ``WORKING_DIR``
    this test has no reason to define, and isn't part of what's under test.
    """
    text = DOC_PATH.read_text(encoding="utf-8")
    section = re.search(
        r"#### Using Azure OpenAI Models\n(.*?)\n#### ",
        text,
        re.DOTALL,
    )
    assert section, "Could not find the 'Using Azure OpenAI Models' doc section"
    code_block = re.search(r"```python\n(.*?)```", section.group(1), re.DOTALL)
    assert code_block, "Could not find a fenced python block in that doc section"
    source = code_block.group(1)
    source = source.split("\nrag = LightRAG(")[0]
    return source


class _FakeAzureClient:
    """Captures params reaching the (would-be) Azure OpenAI SDK calls."""

    def __init__(self, captured_calls):
        self._captured_calls = captured_calls
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._chat_create)
        )
        self.embeddings = SimpleNamespace(create=self._embeddings_create)

    async def close(self):
        pass

    async def _chat_create(self, **params):
        self._captured_calls.append(("chat", params))
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="hello from azure"),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    async def _embeddings_create(self, **params):
        self._captured_calls.append(("embeddings", params))
        # The doc example declares embedding_dim=1536 via
        # @wrap_embedding_func_with_attrs; EmbeddingFunc.__call__ validates
        # the returned vector width against that, so the fake must match it.
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=[0.0] * 1536) for _ in params["input"]],
            usage=None,
        )


@pytest.fixture
def doc_example_namespace(monkeypatch):
    """Exec the doc's example source and capture the client build/call params."""
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "doc-example-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://doc-example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "doc-example-chat-deployment")
    monkeypatch.setenv(
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME", "doc-example-embed-deployment"
    )
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_MODEL", "doc-example-embed-deployment")
    # The deployment-selecting env var the real functions read must be unset,
    # otherwise it would mask a wrong/missing `model` argument and the test
    # would pass for the wrong reason.
    monkeypatch.delenv("AZURE_OPENAI_DEPLOYMENT", raising=False)
    monkeypatch.delenv("AZURE_EMBEDDING_DEPLOYMENT", raising=False)

    build_calls = []
    captured_calls = []

    def fake_create_client(**kwargs):
        build_calls.append(kwargs)
        return _FakeAzureClient(captured_calls)

    monkeypatch.setattr(
        "lightrag.llm.openai.create_openai_async_client", fake_create_client
    )

    namespace: dict = {}
    exec(compile(_extract_azure_example_source(), str(DOC_PATH), "exec"), namespace)
    return namespace, build_calls, captured_calls


@pytest.mark.asyncio
async def test_doc_azure_llm_model_func_matches_real_signature(doc_example_namespace):
    namespace, build_calls, captured_calls = doc_example_namespace
    llm_model_func = namespace["llm_model_func"]

    result = await llm_model_func("What is LightRAG?", system_prompt="You are terse.")

    assert result == "hello from azure"
    assert build_calls, (
        "azure client was never built -- call never reached the SDK layer"
    )
    assert build_calls[-1]["use_azure"] is True
    assert build_calls[-1]["azure_deployment"] == "doc-example-chat-deployment"
    assert build_calls[-1]["base_url"] == "https://doc-example.openai.azure.com/"
    kind, params = captured_calls[-1]
    assert kind == "chat"
    assert params["model"] == "doc-example-chat-deployment"
    assert params["messages"][-1] == {
        "role": "user",
        "content": "What is LightRAG?",
    }


@pytest.mark.asyncio
async def test_doc_azure_embedding_func_matches_real_signature(doc_example_namespace):
    namespace, build_calls, captured_calls = doc_example_namespace
    embedding_func = namespace["embedding_func"]

    result = await embedding_func(["LightRAG is a RAG framework."])

    assert result.shape[0] == 1
    assert build_calls[-1]["use_azure"] is True
    assert build_calls[-1]["azure_deployment"] == "doc-example-embed-deployment"
    kind, params = captured_calls[-1]
    assert kind == "embeddings"
    assert params["model"] == "doc-example-embed-deployment"
    assert params["input"] == ["LightRAG is a RAG framework."]
