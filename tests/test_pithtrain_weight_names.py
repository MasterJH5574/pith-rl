"""
CPU tests for the HuggingFace names the PithTrain weight sync sends to SGLang.

A multimodal checkpoint (Qwen3.5 / Qwen3.8) nests its text tower under model.language_model. and
also holds vision and MTP tensors that PithTrain does not train. The sync must name the text tower
as the engines loaded it and must not expect the frozen towers.
"""

import importlib
import json
import struct
import sys
from types import ModuleType
from unittest import mock

import pytest
import torch


def _stub(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.fixture
def weights(monkeypatch):
    """Import update_weight_tensor, stubbing heavy runtime packages that are absent on CPU hosts."""
    stubs = {
        "ray": _stub("ray"),
        "ray.actor": _stub("ray.actor", ActorHandle=object),
        "pithtrain": _stub("pithtrain"),
        "pithtrain.contexts": _stub("pithtrain.contexts", distributed=None),
        "pithtrain.modules": _stub("pithtrain.modules"),
        "pithtrain.modules.checkpoint": _stub("pithtrain.modules.checkpoint", iter_canonical_parameters=None),
        "slime.backends.megatron_utils.sglang": _stub(
            "slime.backends.megatron_utils.sglang",
            FlattenedTensorBucket=object,
            MultiprocessingSerializer=object,
            monkey_patch_torch_reductions=lambda: None,
        ),
        "slime.utils.distributed_utils": _stub("slime.utils.distributed_utils", get_gloo_group=None),
    }
    for name, module in stubs.items():
        try:
            importlib.import_module(name)
        except Exception:
            monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delitem(sys.modules, "slime.backends.pithtrain_utils.update_weight_tensor", raising=False)
    module = importlib.import_module("slime.backends.pithtrain_utils.update_weight_tensor")
    module.hf_text_prefix.cache_clear()
    module._checkpoint_dtypes.cache_clear()
    return module


def _checkpoint(path, entries):
    """Write a config, an index and one safetensors shard header (no tensor data is read)."""
    header = {name: {"dtype": dtype, "shape": [1], "data_offsets": [0, 0]} for name, dtype in entries.items()}
    raw = json.dumps(header).encode()
    (path / "model-00001.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw)
    weight_map = {name: "model-00001.safetensors" for name in entries}
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    (path / "config.json").write_text("{}")  # no quantization_config: nothing is quantized to FP8
    return str(path)


MULTIMODAL = {
    "lm_head.weight": "BF16",
    "model.language_model.embed_tokens.weight": "BF16",
    "model.language_model.norm.weight": "BF16",
    "model.language_model.layers.0.linear_attn.A_log": "F32",
    "model.visual.blocks.0.attn.qkv.weight": "BF16",
    "mtp.fc.weight": "BF16",
}
TEXT_ONLY = {
    "lm_head.weight": "BF16",
    "model.embed_tokens.weight": "BF16",
    "model.norm.weight": "BF16",
    "model.layers.0.mlp.up_proj.weight": "BF16",
}


def test_multimodal_checkpoint_names_and_expected_set(weights, tmp_path):
    checkpoint = _checkpoint(tmp_path, MULTIMODAL)
    assert weights.hf_text_prefix(checkpoint) == "model.language_model."
    assert weights.trained_index_names(tmp_path) == {
        "lm_head.weight",
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "model.language_model.layers.0.linear_attn.A_log",
    }
    canonical = [
        ("embed_tokens.weight", torch.zeros(2, dtype=torch.float32)),
        ("layers.0.linear_attn.A_log", torch.zeros(2, dtype=torch.float32)),
        ("norm.weight", torch.zeros(2, dtype=torch.float32)),
        ("lm_head.weight", torch.zeros(2, dtype=torch.float32)),
    ]
    with mock.patch.object(weights, "iter_canonical_parameters", return_value=iter(canonical)):
        sent = {name: tensor.dtype for name, tensor in weights.iter_hf_parameters(checkpoint)}
    assert sent == {
        "model.language_model.embed_tokens.weight": torch.bfloat16,
        "model.language_model.layers.0.linear_attn.A_log": torch.float32,
        "model.language_model.norm.weight": torch.bfloat16,
        "lm_head.weight": torch.bfloat16,
    }
    assert set(sent) == weights.trained_index_names(tmp_path)


def test_text_only_checkpoint_is_unchanged(weights, tmp_path):
    checkpoint = _checkpoint(tmp_path, TEXT_ONLY)
    assert weights.hf_text_prefix(checkpoint) == "model."
    assert weights.trained_index_names(tmp_path) == set(TEXT_ONLY)
    assert weights.to_hf_name("layers.0.mlp.up_proj.weight") == "model.layers.0.mlp.up_proj.weight"
    assert weights.to_hf_name("lm_head.weight", "model.language_model.") == "lm_head.weight"
