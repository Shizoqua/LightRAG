"""``only_need_prompt`` must preview the real request, history included.

docs/ProgramingWithCore.md documents ``only_need_prompt=True`` as returning
"the composed prompt" and states that it and ``only_need_context`` "preview
the real request" -- the same principle the token-budget comment in
``_build_query_context`` invokes for why those debug switches are charged for
the system-prompt prefix. ``QueryParam.conversation_history`` is real request
data: it is handed to the model as ``history_messages`` ahead of the final
user turn at the live call site (see ``openai_complete_if_cache`` and every
other provider adapter's ``messages.extend(history_messages)``). A preview
that silently drops it understates what the LLM will actually receive, and
the ``rag_response`` / ``naive_rag_response`` templates it renders even
instruct the model to "Consider the conversation history if provided" --
instructions the preview would show with no history attached.
"""

import pytest

from lightrag.base import QueryContextResult, QueryParam
from lightrag.operate import kg_query, naive_query
from lightrag.utils import Tokenizer


class _FakeTokenizerImpl:
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: list[int]) -> str:
        return "".join(chr(token) for token in tokens)


def _fake_tokenizer() -> Tokenizer:
    return Tokenizer("fake", _FakeTokenizerImpl())


class _FakeChunksVDB:
    cosine_better_than_threshold = 0.0

    async def query(self, *_args, **_kwargs):
        return [
            {
                "id": "chunk-1",
                "content": "Some retrieved fact about Tesla.",
                "file_path": "test.md",
            }
        ]


async def _unreachable_model(*_args, **_kwargs):
    raise AssertionError("only_need_prompt must return before calling the LLM")


def _global_config() -> dict:
    return {
        "tokenizer": _fake_tokenizer(),
        "role_llm_funcs": {"query": _unreachable_model},
        "addon_params": {"language": "en"},
        "min_rerank_score": 0.0,
        "max_total_tokens": 4096,
    }


HISTORY = [
    {"role": "user", "content": "we were discussing Tesla the carmaker"},
    {"role": "assistant", "content": "Yes, the automotive company."},
]
QUERY = "Can you give me more details?"


# ---------------------------------------------------------------------------
# naive_query
# ---------------------------------------------------------------------------


@pytest.mark.offline
@pytest.mark.asyncio
async def test_naive_only_need_prompt_includes_conversation_history():
    cfg = _global_config()
    chunks_vdb = _FakeChunksVDB()

    result = await naive_query(
        QUERY,
        chunks_vdb,
        QueryParam(
            mode="naive",
            enable_rerank=False,
            conversation_history=HISTORY,
            only_need_prompt=True,
        ),
        cfg,
    )

    assert "we were discussing Tesla the carmaker" in result.content
    assert "Yes, the automotive company." in result.content
    # History must precede the current turn, matching the order
    # `history_messages` is extended into the real chat-completion call.
    assert result.content.index("automotive company") < result.content.index(
        "---User Query---"
    )


@pytest.mark.offline
@pytest.mark.asyncio
async def test_naive_only_need_prompt_unchanged_without_history():
    """No-history preview stays byte-identical to the pre-fix format."""
    cfg = _global_config()
    chunks_vdb = _FakeChunksVDB()

    result = await naive_query(
        QUERY,
        chunks_vdb,
        QueryParam(mode="naive", enable_rerank=False, only_need_prompt=True),
        cfg,
    )

    assert "---Conversation History---" not in result.content
    assert result.content.endswith(f"---User Query---\n\n{QUERY}")


# ---------------------------------------------------------------------------
# kg_query
# ---------------------------------------------------------------------------


@pytest.fixture
def stub_query_context(monkeypatch):
    """Skip retrieval: kg_query only forwards its storage args into this call."""

    async def _fake_build_query_context(*_args, **_kwargs):
        return QueryContextResult(context="KG CONTEXT", raw_data={})

    monkeypatch.setattr(
        "lightrag.operate._build_query_context", _fake_build_query_context
    )


@pytest.mark.offline
@pytest.mark.asyncio
async def test_kg_only_need_prompt_includes_conversation_history(
    stub_query_context,
):
    cfg = _global_config()

    result = await kg_query(
        QUERY,
        None,
        None,
        None,
        None,
        QueryParam(
            mode="local",
            enable_rerank=False,
            ll_keywords=["Tesla"],
            conversation_history=HISTORY,
            only_need_prompt=True,
        ),
        cfg,
    )

    assert "we were discussing Tesla the carmaker" in result.content
    assert "Yes, the automotive company." in result.content
    assert result.content.index("automotive company") < result.content.index(
        "---User Query---"
    )


@pytest.mark.offline
@pytest.mark.asyncio
async def test_kg_only_need_prompt_unchanged_without_history(stub_query_context):
    cfg = _global_config()

    result = await kg_query(
        QUERY,
        None,
        None,
        None,
        None,
        QueryParam(
            mode="local",
            enable_rerank=False,
            ll_keywords=["Tesla"],
            only_need_prompt=True,
        ),
        cfg,
    )

    assert "---Conversation History---" not in result.content
    assert result.content.endswith(f"---User Query---\n\n{QUERY}")
