"""Regression test: PGVectorStorage's buffered-read ``created_at`` must be a
UTC epoch regardless of the host process's local timezone.

``upsert()`` stores ``created_at`` as a naive datetime that already holds the
*UTC* wall-clock time (``datetime.now(timezone.utc).replace(tzinfo=None)``),
to match PostgreSQL's ``create_time TIMESTAMP(0)`` column: once flushed,
``EXTRACT(EPOCH FROM create_time)`` treats that naive value as UTC with no
local-timezone conversion. ``get_by_id`` / ``get_by_ids`` must answer the same
epoch for a doc that is still sitting in the pending buffer (read-your-writes),
but calling ``.timestamp()`` directly on a naive datetime makes Python treat
it as *local* time instead of UTC -- so on any host whose local timezone is
not UTC, the buffered answer drifts from the post-flush SQL answer by exactly
the local UTC offset. See the ``PGVectorStorage.upsert`` docstring and
commit 7e988158a ("Fix: Resolve timezone handling problem in PostgreSQL
storage"), which established the naive-UTC convention these reads must honor.
"""

import calendar
import datetime
import os
import time

import pytest

from .test_postgres_vector_deferred import _chunk_data, _make_storage

pytestmark = pytest.mark.offline

# A timezone with a fixed, non-zero, non-DST offset so the test is
# deterministic and fails the same way everywhere, including on a CI host
# that happens to run in UTC already.
_NON_UTC_TZ = "Etc/GMT-8"  # fixed UTC+8, no daylight saving


def _with_local_timezone(tz_name: str):
    """Context manager: force the process's local timezone for the block."""

    class _Ctx:
        def __enter__(self):
            self._old_tz = os.environ.get("TZ")
            os.environ["TZ"] = tz_name
            time.tzset()
            return self

        def __exit__(self, *exc_info):
            if self._old_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = self._old_tz
            time.tzset()

    return _Ctx()


@pytest.mark.asyncio
async def test_get_by_id_created_at_is_utc_epoch_regardless_of_local_tz():
    storage = _make_storage()
    await storage.upsert({"c1": _chunk_data(content="hello")})

    # Freeze the buffered doc's created_at to a known naive-UTC wall-clock
    # value, exactly the shape upsert() produces.
    fixed_naive_utc = datetime.datetime(2024, 1, 1, 12, 0, 0)
    storage._pending_vector_docs["c1"].created_at = fixed_naive_utc
    # Ground truth: the epoch PostgreSQL's EXTRACT(EPOCH FROM create_time)
    # would report for this same naive value once flushed -- UTC, no local
    # conversion.
    expected_epoch = calendar.timegm(fixed_naive_utc.timetuple())

    with _with_local_timezone(_NON_UTC_TZ):
        doc = await storage.get_by_id("c1")

    assert doc is not None
    assert doc["created_at"] == expected_epoch


@pytest.mark.asyncio
async def test_get_by_ids_created_at_is_utc_epoch_regardless_of_local_tz():
    storage = _make_storage()
    await storage.upsert({"c1": _chunk_data(content="hello")})

    fixed_naive_utc = datetime.datetime(2024, 1, 1, 12, 0, 0)
    storage._pending_vector_docs["c1"].created_at = fixed_naive_utc
    expected_epoch = calendar.timegm(fixed_naive_utc.timetuple())

    with _with_local_timezone(_NON_UTC_TZ):
        docs = await storage.get_by_ids(["c1"])

    assert docs[0] is not None
    assert docs[0]["created_at"] == expected_epoch
