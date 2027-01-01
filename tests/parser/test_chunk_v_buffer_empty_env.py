"""Blank CHUNK_V_* knobs must fall back to their defaults in default_chunker_config."""

from __future__ import annotations

import pytest

from lightrag.parser.routing import default_chunker_config


@pytest.mark.offline
@pytest.mark.parametrize(
    ("env_name", "slot", "default"),
    [
        ("CHUNK_V_BUFFER_SIZE", "buffer_size", 1),
        # Passed through, "" fails every V document at chunk time.
        (
            "CHUNK_V_BREAKPOINT_THRESHOLD_TYPE",
            "breakpoint_threshold_type",
            "percentile",
        ),
    ],
)
@pytest.mark.parametrize("env_value", ["", "  "])
def test_blank_chunk_v_env_falls_back(
    env_name: str,
    slot: str,
    default: object,
    env_value: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(env_name, env_value)
    assert default_chunker_config()["semantic_vector"][slot] == default


@pytest.mark.offline
def test_valid_chunk_v_buffer_size_is_honored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHUNK_V_BUFFER_SIZE", "3")
    assert default_chunker_config()["semantic_vector"]["buffer_size"] == 3
