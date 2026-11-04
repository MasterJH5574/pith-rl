"""
Write the model weights of a PithTrain DCP checkpoint as a HuggingFace checkpoint SGLang can serve.

    python parity/dcp_to_hf.py <torch-dcp/step dir> <out dir> <reference hf dir>

The DCP checkpoint holds fp32 master weights next to the optimizer state. Only the model weights are
read, each is cast to the dtype the reference checkpoint stores it in (bf16 for Qwen3), and the
config, generation config and tokenizer files of the reference are copied, so the output is a drop-in
replacement for the reference. Used to evaluate trained checkpoints offline with more samples.
"""

import json
import shutil
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from safetensors.torch import save_file
from torch.distributed.checkpoint import FileSystemReader

from slime.backends.pithtrain_utils.update_weight_tensor import _checkpoint_dtypes, to_hf_name

PREFIX = "app.model."


def main(load: Path, save: Path, reference: Path, shard_bytes: int = 4 << 30) -> None:
    """
    Convert the checkpoint at load into save, in shards of at most shard_bytes, matching reference.
    """
    dtypes = _checkpoint_dtypes(str(reference))
    metadata = FileSystemReader(load).read_metadata()
    state = {
        key: torch.empty(meta.size, dtype=meta.properties.dtype)
        for key, meta in metadata.state_dict_metadata.items()
        if key.startswith(PREFIX)
    }
    dcp.load(state, checkpoint_id=load, no_dist=True)
    weights = {}
    for key, tensor in state.items():
        name = to_hf_name(key.removeprefix(PREFIX))
        weights[name] = tensor.to(dtypes.get(name, tensor.dtype)).contiguous()
    expected = set(json.loads(Path(reference, "model.safetensors.index.json").read_text())["weight_map"])
    assert set(weights) == expected, (sorted(expected - set(weights))[:4], sorted(set(weights) - expected)[:4])

    save.mkdir(parents=True, exist_ok=True)
    shards, current, size = [], {}, 0
    for name in sorted(weights):
        nbytes = weights[name].numel() * weights[name].element_size()
        if current and size + nbytes > shard_bytes:
            shards.append(current)
            current, size = {}, 0
        current[name], size = weights[name], size + nbytes
    shards.append(current)
    weight_map, total = {}, 0
    for i, shard in enumerate(shards):
        file = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(shard, str(Path(save, file)), metadata={"format": "pt"})
        for name, tensor in shard.items():
            weight_map[name] = file
            total += tensor.numel() * tensor.element_size()
    Path(save, "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2)
    )
    for item in reference.iterdir():
        if (
            item.is_file()
            and not item.name.startswith("model")
            and item.suffix in (".json", ".txt", ".jinja", ".model")
        ):
            shutil.copy2(item, Path(save, item.name))
    print(f"wrote {len(weights)} tensors in {len(shards)} shards to {save}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
