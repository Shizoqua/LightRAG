"""The hf binding cannot see images, so it must refuse them rather than drop them."""

import types

import pytest

from .test_hf_model_if_cache_device_placement import make_hf_module

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


async def test_image_inputs_are_refused_before_generation(monkeypatch):
    """hf_model_if_cache discards unknown kwargs, so an image reached only the
    bin: a text model then "described" a picture it never received and the
    VLM analysis stored that as a success. Same contract as lollms."""
    hf, model, _ = make_hf_module(monkeypatch, model_device="cpu", host_has_cuda=False)
    hashing_kv = types.SimpleNamespace(global_config={"llm_model_name": "fake-model"})

    with pytest.raises(NotImplementedError, match="image_inputs"):
        await hf.hf_model_complete(
            "describe the image",
            image_inputs=[{"base64": "iVBORw0KGgo=", "mime_type": "image/png"}],
            hashing_kv=hashing_kv,
        )

    assert model.received_kwargs is None
