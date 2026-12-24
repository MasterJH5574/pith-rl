"""
Weight sync into SGLang engines on their own GPUs, over a NCCL broadcast.

This is the PithTrain counterpart of megatron_utils/update_weight/update_weight_from_distributed.py,
used when the actor and the engines do not share GPUs (no --colocate), which is how slime runs
asynchronous RL: the engines keep generating while the trainer steps, and the trainer pushes each new
policy into them.

It reuses the sync plan and the bucket replication of the CUDA IPC transport in
update_weight_tensor.py, and replaces the hand-off: rank 0, which after replication holds every
bucket in full, broadcasts each bucket over one NCCL group made of itself and every engine GPU, and
every engine worker slices its own shard from the full tensors. The other ranks only take part in the
replication.

The pause before a sync follows --flush-cache-interval through should_flush_cache, as the Megatron
transport does: a flushing sync aborts in-flight requests and flushes the KV cache, any other sync
pauses generation in place and lets unfinished requests continue under the new weights.

The connect and send helpers mirror connect_rollout_engines_from_distributed and
update_weights_from_distributed in the Megatron module, which cannot be imported here because it
imports megatron.core at module scope.
"""

import argparse
import logging
import socket
from collections.abc import Sequence

import ray
import torch
import torch.distributed as dist
from ray import ObjectRef
from ray.actor import ActorHandle

from slime.utils import accelerator
from slime.utils.distributed_utils import get_gloo_group, init_process_group
from slime.utils.http_utils import _wrap_ipv6
from slime.utils.weight_sync import should_flush_cache

from .update_weight_tensor import UpdateWeightToTensor, _Parameter

logger = logging.getLogger(__name__)

GROUP_NAME = "pithtrain-full"


def connect_engines(
    group_name: str, engines: Sequence[ActorHandle], engine_gpu_counts: Sequence[int]
) -> dist.ProcessGroup:
    """
    Create the NCCL group of this rank (rank 0 of the group) and every engine GPU, and return it.

    The workers of engine i take ranks 1 + sum(engine_gpu_counts[:i]) onwards. Blocks until every
    engine has joined.
    """
    master_address = ray._private.services.get_node_ip_address()
    with socket.socket() as sock:
        sock.bind(("", 0))
        master_port = sock.getsockname()[1]
    offsets = [1]
    for count in engine_gpu_counts:
        offsets.append(offsets[-1] + count)
    world_size = offsets[-1]

    backend = accelerator.weight_update_backend()
    refs = [
        engine.init_weights_update_group.remote(
            master_address=master_address,
            master_port=master_port,
            rank_offset=offset,
            world_size=world_size,
            group_name=group_name,
            backend=backend,
        )
        for engine, offset in zip(engines, offsets, strict=False)
    ]
    group = init_process_group(
        backend=backend,
        init_method=f"tcp://{_wrap_ipv6(master_address)}:{master_port}",
        world_size=world_size,
        rank=0,
        group_name=group_name,
    )
    ray.get(refs)
    return group


def send_bucket(
    group_name: str,
    group: dist.ProcessGroup,
    weight_version: int,
    engines: Sequence[ActorHandle],
    named_tensors: Sequence[tuple[str, torch.Tensor]],
) -> list[ObjectRef]:
    """
    Announce one bucket to every engine over Ray, then broadcast its tensors from rank 0.

    The engines post their receiving broadcasts when the Ray call arrives, so the calls are issued
    before the sends. Returns the Ray references, which resolve once every engine has loaded the bucket.
    """
    refs = [
        engine.update_weights_from_distributed.remote(
            names=[name for name, _ in named_tensors],
            dtypes=[tensor.dtype for _, tensor in named_tensors],
            shapes=[tensor.shape for _, tensor in named_tensors],
            group_name=group_name,
            weight_version=str(weight_version),
        )
        for engine in engines
    ]
    handles = [dist.broadcast(tensor, 0, group=group, async_op=True) for _, tensor in named_tensors]
    for handle in handles:
        handle.wait()
    return refs


class UpdateWeightFromDistributed(UpdateWeightToTensor):
    """
    Send the current weights to engines on separate GPUs, one bucket at a time, from rank 0.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self._group: dist.ProcessGroup | None = None
        self._start_version = self.weight_version

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        engine_gpu_counts: Sequence[int],
        engine_gpu_offsets: Sequence[int],
    ) -> None:
        """
        Build the NCCL group between rank 0 and every engine GPU. A collective over the training ranks.

        A reconnect, after the manager replaced an engine, destroys the old group first, on the
        engines as well, since a NCCL group cannot gain members.
        """
        self._engines = list(rollout_engines)
        self._engine_gpu_counts = list(engine_gpu_counts)
        if dist.get_rank() == 0:
            if self._group is not None:
                ray.get([engine.destroy_weights_update_group.remote(GROUP_NAME) for engine in self._engines])
                dist.destroy_process_group(self._group)
            self._group = connect_engines(GROUP_NAME, self._engines, engine_gpu_counts)
            logger.info(
                f"connected {len(self._engines)} engines over {sum(engine_gpu_counts)} GPUs to the weight broadcast"
            )
        dist.barrier(group=get_gloo_group())

    def _pause_engines(self) -> None:
        """
        Abort and flush on a flushing sync, otherwise pause generation in place.

        should_flush_cache counts from the version the run started at, so the first sync after a
        start or a resume always flushes.
        """
        flush = should_flush_cache(self.args.flush_cache_interval, self.weight_version, self._start_version)
        ray.get([engine.pause_generation.remote(mode="abort" if flush else "in_place") for engine in self._engines])
        if flush:
            ray.get([engine.flush_cache.remote() for engine in self._engines])

    def _resume_engines(self) -> None:
        """
        Resume generation once rank 0 has sent every bucket.

        A NCCL broadcast is only queued when its wait() returns, on the engines as well, whose replies
        therefore say nothing about completion. Waiting for the device here makes a failed transfer
        show before the engines resume. An engine rank can still be receiving after that. Its forward
        pass follows the receives in stream order, but torch.cuda.empty_cache(), which SGLang runs on
        resume by default, frees buffers NCCL is still writing to: the network card then refuses the
        write and both sides abort. The engines keep that cache until the next flush instead.
        """
        torch.cuda.synchronize()
        ray.get([engine.continue_generation.remote(torch_empty_cache=False) for engine in self._engines])

    def _send(
        self,
        bucket: Sequence[_Parameter],
        held: dict[str, torch.Tensor],
        stage_group: dist.ProcessGroup,
    ) -> None:
        """
        Replicate one bucket to every rank, then broadcast it from rank 0 into the engines.

        Rank 0 waits for every engine to load the bucket before it drops its copy, and every other
        rank is held at the replication of the next bucket until then.
        """
        named_tensors = self._replicate_bucket(bucket, held, stage_group)
        if dist.get_rank() == 0:
            ray.get(send_bucket(GROUP_NAME, self._group, self.weight_version, self._engines, named_tensors))
        del named_tensors
