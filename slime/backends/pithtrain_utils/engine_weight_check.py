"""
Do the rollout engines hold the trainer's weights? (--engine-weight-check-path)

After a sync and before generation resumes, SGLang's own checksum action (/weights_checker) hashes every tensor
that each engine GPU serves from. The trainer predicts those hashes from the tensors it sends: `Layout` says which
slices of which HuggingFace tensors make up each engine tensor, and every training rank hashes the shards of its
share of the engine GPUs while the full buckets pass through it.

Nothing is guessed and nothing is left out in silence. A HuggingFace tensor without a rule here, or of another shape
than its rule expects, is `underivable`; an engine tensor that nothing predicts is `unexpected`; a predicted one that
the engine does not report is `missing`. Each is a failure, by name. SGLang itself only logs a warning for a name it
does not know. The tensors that the trainer never sends (the vision tower, tables the engine computes) are listed as
`not_sent` and must stay what they were at the first check.

The rules are those of SGLang 0.5.20 for Qwen3.5 on CUDA (srt/models/qwen3_5.py, srt/layers/linear.py), unquantized,
with one pipeline stage and no attention data parallelism. setup/tirx-b200/rl/engine_weight_probe.py proves them
against a real engine that loaded the checkpoint itself.
"""

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

TEXT_PREFIX = "model.language_model."
# Engine tensors that no sync writes: the vision tower and the table that places the rotary sections.
NOT_SENT = re.compile(r"visual\..+|.+\.rotary_emb\.axis_map")
SHOWN = 20  # names listed per kind in a report


class Underivable(ValueError):
    pass


@dataclass(frozen=True)
class Piece:
    """`size` entries from `start` along `dim` of one HuggingFace tensor; the whole tensor if dim is None."""

    source: str
    dim: int | None = None
    start: int = 0
    size: int = 0

    def of(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor if self.dim is None else tensor.narrow(self.dim, self.start, self.size)


@dataclass(frozen=True)
class Target:
    """One engine tensor on one GPU: its pieces joined along dimension 0, in the engine's dtype."""

    pieces: tuple[Piece, ...]
    dtype: torch.dtype = torch.bfloat16
    plus_one: bool = False  # GemmaRMSNorm multiplies by a buffer that holds weight + 1

    def build(self, parts: Sequence[torch.Tensor]) -> torch.Tensor:
        value = (parts[0] if len(parts) == 1 else torch.cat(list(parts), dim=0)).to(self.dtype)
        return torch.add(value, 1.0) if self.plus_one else value


class Layout:
    """
    The engine tensors that the tensors `shapes` (HuggingFace name -> shape) become on `tp_size` GPUs.

    targets(rank) maps the engine's names to Targets; `underivable` maps the HuggingFace names without a rule to why.
    """

    def __init__(self, config: Mapping, shapes: Mapping[str, Sequence[int]], tp_size: int) -> None:
        if config.get("model_type") != "qwen3_5" or "text_config" not in config:
            raise Underivable(f"no engine layout for model type {config.get('model_type')!r}")
        self.text, self.tp_size = config["text_config"], tp_size
        if config.get("quantization_config") or self.text.get("quantization_config"):
            raise Underivable("no engine layout for a quantized checkpoint")
        if self.text.get("dtype") != "bfloat16" or config.get("tie_word_embeddings"):
            raise Underivable("the engine layout is known for bfloat16 weights and untied embeddings only")
        self.shapes = {name: tuple(shape) for name, shape in shapes.items()}
        self.underivable: dict[str, str] = {}
        self._targets: list[dict[str, Target]] = [{} for _ in range(tp_size)]
        done: set[str] = set()
        for name in self.shapes:
            if name in done:
                continue
            try:
                sources, targets = self._rule(name)
            except Underivable as error:
                self.underivable[name] = str(error)
                continue
            done.update(sources)
            for rank, of_rank in enumerate(targets):
                self._targets[rank].update(of_rank)

    def targets(self, rank: int) -> dict[str, Target]:
        return self._targets[rank]

    def _even(self, size: int, what: str) -> int:
        if size % self.tp_size:
            raise Underivable(f"{what} {size} does not divide over {self.tp_size} GPUs")
        return size // self.tp_size

    def _expect(self, name: str, shape: tuple[int, ...]) -> None:
        if name not in self.shapes:
            raise Underivable(f"{name}, which the engine stores in the same tensor, is not sent")
        if self.shapes[name] != shape:
            raise Underivable(f"{name} has shape {self.shapes[name]}, the config says {shape}")

    def _split(self, engine: str, name: str, shape: tuple[int, ...], dim: int, dtype=torch.bfloat16):
        """One tensor cut evenly along dim."""
        self._expect(name, shape)
        size = self._even(shape[dim], f"dimension {dim}")
        return [name], [{engine: Target((Piece(name, dim, rank * size, size),), dtype)} for rank in range(self.tp_size)]

    def _packed(self, engine: str, parts: Sequence[tuple[str, int, int]], shapes: Mapping[str, tuple[int, ...]]):
        """Ranges (name, start, size) of dimension 0, each cut evenly and joined in this order."""
        for name, shape in shapes.items():
            self._expect(name, shape)
        targets = []
        for rank in range(self.tp_size):
            pieces = []
            for name, start, size in parts:
                share = self._even(size, f"a part of {name}")
                pieces.append(Piece(name, 0, start + rank * share, share))
            targets.append({engine: Target(tuple(pieces))})
        return list(shapes), targets

    def _whole(self, engine: str, name: str, shape: tuple[int, ...], gemma: bool):
        """The same tensor on every GPU, for GemmaRMSNorm with the buffer that it multiplies by."""
        self._expect(name, shape)
        piece = (Piece(name),)
        one = {f"{engine}.weight": Target(piece)}
        if gemma:
            one[f"{engine}.gemma_weight"] = Target(piece, plus_one=True)
        return [name], [dict(one) for _ in range(self.tp_size)]

    def _rule(self, name: str):
        text = self.text
        hidden, vocab = text["hidden_size"], (text["vocab_size"], text["hidden_size"])
        if name in ("lm_head.weight", TEXT_PREFIX + "embed_tokens.weight"):
            if vocab[0] % 64:  # SGLang pads the vocabulary to a multiple of 64
                raise Underivable(f"a padded vocabulary of {vocab[0]}")
            return self._split(name.replace(TEXT_PREFIX, "model."), name, vocab, 0)
        if name == TEXT_PREFIX + "norm.weight":
            return self._whole("model.norm", name, (hidden,), gemma=True)
        match = re.fullmatch(re.escape(TEXT_PREFIX) + r"layers\.(\d+)\.(.+)", name)
        if match is None or int(match[1]) >= text["num_hidden_layers"]:
            raise Underivable("no rule for this name")
        layer, suffix = int(match[1]), match[2]
        source, engine = f"{TEXT_PREFIX}layers.{layer}.", f"model.layers.{layer}."

        if suffix in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            return self._whole(engine + suffix.removesuffix(".weight"), name, (hidden,), gemma=True)
        inner = text["intermediate_size"]
        if suffix == "mlp.down_proj.weight":
            return self._split(engine + suffix, name, (hidden, inner), 1)
        if suffix in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
            parts = [source + f"mlp.{part}_proj.weight" for part in ("gate", "up")]
            return self._packed(engine + "mlp.gate_up_proj.weight", [(part, 0, inner) for part in parts],
                                dict.fromkeys(parts, (inner, hidden)))
        kind = text["layer_types"][layer]
        if suffix.startswith("self_attn.") and kind == "full_attention":
            return self._attention(name, suffix.removeprefix("self_attn."), source + "self_attn.", engine)
        if suffix.startswith("linear_attn.") and kind == "linear_attention":
            return self._linear_attention(name, suffix.removeprefix("linear_attn."), source + "linear_attn.",
                                          engine + "linear_attn.")
        raise Underivable(f"no rule for this name in a {kind} layer")

    def _attention(self, name: str, suffix: str, source: str, engine: str):
        text = self.text
        hidden, head = text["hidden_size"], text["head_dim"]
        heads, kv_heads = text["num_attention_heads"], text["num_key_value_heads"]
        if suffix in ("q_norm.weight", "k_norm.weight"):
            return self._whole(engine + suffix.removesuffix(".weight"), name, (head,), gemma=True)
        if suffix == "o_proj.weight":
            return self._split(engine + suffix, name, (hidden, heads * head), 1)
        if suffix not in ("q_proj.weight", "k_proj.weight", "v_proj.weight"):
            raise Underivable("no rule for this name in an attention layer")
        if text.get("attention_bias"):
            raise Underivable("attention with biases")
        # The output gate is a second set of query heads. A key or value head that has to serve several GPUs is
        # on each of them.
        queries = heads * (2 if text["attn_output_gate"] else 1)
        q, k, v = (source + f"{part}_proj.weight" for part in "qkv")
        shapes = {q: (queries * head, hidden), k: (kv_heads * head, hidden), v: (kv_heads * head, hidden)}
        for part, shape in shapes.items():
            self._expect(part, shape)
        q_size = self._even(queries, "the number of query heads") * head
        if self.tp_size >= kv_heads:
            if self.tp_size % kv_heads:
                raise Underivable(f"{kv_heads} key/value heads over {self.tp_size} GPUs")
            kv_size, replicas = head, self.tp_size // kv_heads
        else:
            kv_size, replicas = self._even(kv_heads, "the number of key/value heads") * head, 1
        return list(shapes), [
            {engine + "qkv_proj.weight": Target((Piece(q, 0, rank * q_size, q_size),
                                                 Piece(k, 0, rank // replicas * kv_size, kv_size),
                                                 Piece(v, 0, rank // replicas * kv_size, kv_size)))}
            for rank in range(self.tp_size)]

    def _linear_attention(self, name: str, suffix: str, source: str, engine: str):
        text = self.text
        hidden, v_heads = text["hidden_size"], text["linear_num_value_heads"]
        key = text["linear_num_key_heads"] * text["linear_key_head_dim"]
        value = v_heads * text["linear_value_head_dim"]
        self._even(text["linear_num_key_heads"], "the number of key heads")
        self._even(v_heads, "the number of value heads")
        if suffix == "A_log":  # the engine keeps this one in float32
            return self._split(engine + suffix, name, (v_heads,), 0, torch.float32)
        if suffix == "dt_bias":
            return self._split(engine + suffix, name, (v_heads,), 0)
        if suffix == "norm.weight":
            return self._whole(engine + "norm", name, (text["linear_value_head_dim"],), gemma=False)
        if suffix == "out_proj.weight":
            return self._split(engine + suffix, name, (hidden, value), 1)
        qkv = [(0, key), (key, key), (2 * key, value)]
        if suffix == "conv1d.weight":
            return self._packed(engine + suffix, [(name, *part) for part in qkv],
                                {name: (2 * key + value, 1, text["linear_conv_kernel_dim"])})
        if suffix in ("in_proj_qkv.weight", "in_proj_z.weight"):
            both, z = source + "in_proj_qkv.weight", source + "in_proj_z.weight"
            return self._packed(engine + "in_proj_qkvz.weight", [*((both, *part) for part in qkv), (z, 0, value)],
                                {both: (2 * key + value, hidden), z: (value, hidden)})
        if suffix in ("in_proj_b.weight", "in_proj_a.weight"):
            b, a = source + "in_proj_b.weight", source + "in_proj_a.weight"
            return self._packed(engine + "in_proj_ba.weight", [(b, 0, v_heads), (a, 0, v_heads)],
                                dict.fromkeys((b, a), (v_heads, hidden)))
        raise Underivable("no rule for this name in a linear attention layer")


def engine_hash(tensor: torch.Tensor) -> str:
    """The checksum of one tensor as SGLang's WeightChecker writes it (srt/managers/mm_utils.tensor_hash)."""
    if tensor.is_cuda:
        from sglang.kernels.ops.memory.gpu_tensor_hash import gpu_tensor_hash

        return f"{gpu_tensor_hash(tensor):016x}"
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return f"{int.from_bytes(hashlib.sha256(memoryview(data)).digest()[:8], 'big'):016x}"


class Expected:
    """
    The checksums that the engine GPUs `ranks` must report, from the full tensors as they are sent.

    A tensor may be freed after add(): pieces that wait for the rest of a packed engine tensor are copies.
    """

    def __init__(self, layout: Layout, ranks: Iterable[int], hash_tensor: Callable = engine_hash) -> None:
        self._hash = hash_tensor
        self.checksums: dict[int, dict[str, str]] = {rank: {} for rank in ranks}
        self.seconds = 0.0
        self._users: dict[str, list] = {}
        for rank in self.checksums:
            for name, target in layout.targets(rank).items():
                waiting = [None] * len(target.pieces)
                for index, piece in enumerate(target.pieces):
                    self._users.setdefault(piece.source, []).append((rank, name, target, index, waiting))

    def add(self, name: str, tensor: torch.Tensor) -> None:
        start = time.monotonic()
        for rank, engine_name, target, index, waiting in self._users.pop(name, ()):
            part = target.pieces[index].of(tensor)
            waiting[index] = part if len(waiting) == 1 else part.clone()
            if all(piece is not None for piece in waiting):
                self.checksums[rank][engine_name] = self._hash(target.build(waiting))
                waiting[:] = [None] * len(waiting)
        self.seconds += time.monotonic() - start


def compare(
    layout: Layout, expected: Mapping[int, Mapping[str, str]], replies: Sequence[Mapping], not_sent: dict | None = None
) -> dict:
    """
    The engines' replies to the checksum action against the expected checksums of every engine GPU.

    not_sent: what the tensors that no sync writes were at the first check, by (engine, GPU, name); filled then.
    """
    found: dict[str, list[str]] = {"underivable": sorted(f"{n}: {why}" for n, why in layout.underivable.items())}
    mismatched, missing, unexpected, changed, failures = set(), set(), set(), set(), []
    others, compared = set(), 0
    for engine, reply in enumerate(replies):
        shards = {row["parallelism_info"]["tp_rank"]: row for row in reply.get("ranks") or []}
        layouts = {
            tuple(row["parallelism_info"][key] for key in ("tp_size", "dp_size", "pp_size")) for row in shards.values()
        }
        if sorted(shards) != list(range(layout.tp_size)) or layouts != {(layout.tp_size, 1, 1)}:
            failures.append(f"engine {engine} reported GPUs {sorted(shards)} as {sorted(layouts)}, not {layout.tp_size} "
                            "of one tensor-parallel group")
            continue
        for rank, row in shards.items():
            reported, wanted = row["checksums"], expected[rank]
            where = f" (engine {engine}, GPU {rank})"
            missing.update(name + where for name in layout.targets(rank) if name not in reported)
            for name, value in reported.items():
                if name in layout.targets(rank):
                    compared += 1
                    if wanted.get(name) != value:  # also a tensor that was never completely sent
                        mismatched.add(name + where)
                elif NOT_SENT.fullmatch(name):
                    others.add(name)
                    if not_sent is not None and not_sent.setdefault((engine, rank, name), value) != value:
                        changed.add(name + where)
                else:
                    unexpected.add(name + where)
    found.update(mismatched=sorted(mismatched), missing=sorted(missing), unexpected=sorted(unexpected),
                 changed_without_a_sync=sorted(changed))
    if not replies or not compared:
        failures.append("no engine tensor was compared")
    failures += [f"{len(names)} {kind}: {', '.join(names[:SHOWN])}" for kind, names in found.items() if names]
    return {"ok": not failures, "failures": failures, "compared": compared, "not_sent": len(others),
            **{kind: names[:SHOWN] for kind, names in found.items()}}


def trainer_changed(before: Mapping | None, now: Mapping, applied: bool | None) -> str | None:
    """Why the trainer's own weights are not what its last optimizer step should have left, or None.

    applied: whether an optimizer step ran since `before`; None when that is not known."""
    if before is None or applied is None:
        return None
    changed = sum(before[rank].get(name) != value for rank, names in now.items() for name, value in names.items())
    if applied and not changed:
        return "old weights: an optimizer step ran, but every tensor sent is the one of the sync before"
    if not applied and changed:
        return f"{changed} tensors changed although no optimizer step ran"
    return None


def read_config(hf_checkpoint: str) -> dict:
    return json.loads((Path(hf_checkpoint) / "config.json").read_text())
