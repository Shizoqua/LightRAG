"""``NanoVectorDBStorage.query`` must return zero rows for a non-positive top_k.

``nano_vectordb``'s ``_cosine_query`` selects the top-k slice with
``np.argsort(scores)[-top_k:]``. For ``top_k == 0`` that is ``[-0:]``, which
Python/NumPy evaluate as ``[0:]`` -- the *whole* array -- because unary minus
on an ``int`` zero is still zero: there is no way to spell "the last zero
elements" with this slicing idiom. The caller asking for zero results gets
every row in the store instead, silently, with no exception. A negative
top_k is just as nonsensical and no better behaved (``[-(-1):] == [1:]``,
dropping the single best match and returning the rest).

This is reachable from real configuration: ``QueryParam.top_k`` /
``chunk_top_k`` come straight from the ``TOP_K`` / ``CHUNK_TOP_K`` env vars
(or the REST request body) with no minimum enforced anywhere in
``lightrag/base.py`` or ``lightrag/operate.py`` (``_get_node_data`` passes
``query_param.top_k`` straight through to ``entities_vdb.query``). A user who
sets ``TOP_K=0`` meaning "retrieve nothing from this vector index" gets back
the entire index instead -- every entity/relation/chunk row, regardless of
relevance. Every other query-capable vector backend in this repo treats a
non-positive k through its native API semantics as "no results" (Faiss's
``index.search(embedding, 0)`` returns an empty array; Postgres/Milvus/Qdrant
do too, as does the library this test pins once fixed), so Nano's query
contract silently inverting that expectation is specific to this one
backend's dependence on Python's negative-slice idiom.
"""

from __future__ import annotations

import numpy as np
import pytest

nano_vectordb = pytest.importorskip("nano_vectordb")  # noqa: F841

from lightrag.kg.nano_vector_db_impl import NanoVectorDBStorage  # noqa: E402
from lightrag.kg.shared_storage import (  # noqa: E402
    initialize_share_data,
    finalize_share_data,
)
from lightrag.utils import EmbeddingFunc  # noqa: E402

DIM = 2


@pytest.fixture(autouse=True)
def _shared_data():
    finalize_share_data()
    initialize_share_data()
    yield
    finalize_share_data()


class _FixedEmbed:
    """Always embeds to (1.0, 0.0) so every row has a known cosine score of
    1.0 against the (1.0, 0.0) query -- the exact score is not the point
    here, only that the store is non-empty."""

    async def __call__(self, texts, **kwargs):
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


async def _populated_storage(tmp_path, n=5) -> NanoVectorDBStorage:
    storage = NanoVectorDBStorage(
        namespace="test_topk",
        workspace="ws",
        global_config={
            "working_dir": str(tmp_path),
            "embedding_batch_num": 32,
            "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.0},
        },
        embedding_func=EmbeddingFunc(
            embedding_dim=DIM, max_token_size=512, func=_FixedEmbed()
        ),
        meta_fields={"content"},
    )
    await storage.initialize()
    await storage.upsert({f"id{i}": {"content": f"doc{i}"} for i in range(n)})
    await storage.index_done_callback()
    return storage


@pytest.mark.offline
@pytest.mark.asyncio
async def test_query_top_k_zero_returns_no_rows(tmp_path):
    storage = await _populated_storage(tmp_path, n=5)

    results = await storage.query("q", top_k=0, query_embedding=[1.0, 0.0])

    assert results == [], (
        f"top_k=0 must return zero rows, got {len(results)} "
        "(np.argsort(scores)[-0:] is the whole array, not empty)"
    )


@pytest.mark.offline
@pytest.mark.asyncio
async def test_query_negative_top_k_returns_no_rows(tmp_path):
    storage = await _populated_storage(tmp_path, n=5)

    results = await storage.query("q", top_k=-1, query_embedding=[1.0, 0.0])

    assert results == [], (
        f"a negative top_k must return zero rows, got {len(results)} "
        "(np.argsort(scores)[1:] silently drops the best match instead)"
    )


@pytest.mark.offline
@pytest.mark.asyncio
async def test_query_positive_top_k_is_unaffected(tmp_path):
    """Guard against an overcorrection that also breaks ordinary top_k."""
    storage = await _populated_storage(tmp_path, n=5)

    results = await storage.query("q", top_k=3, query_embedding=[1.0, 0.0])

    assert len(results) == 3
