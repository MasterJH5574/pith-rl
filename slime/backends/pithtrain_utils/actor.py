"""
The PithTrain training actor.

PithTrainRayActor is the PithTrain peer of MegatronTrainRayActor. It implements the five abstract
methods of TrainRayActor and publishes train_parallel_config, which set_rollout_manager reads.

Scope is SFT: --debug-train-only, no SGLang, no Megatron, no weight sync. validate_args has
already refused everything not implemented.

The whole interface to PithTrain is training.model.step(microbatches, objective). Nothing here
reaches into the pipeline, and nothing in PithTrain learns what a rollout is.
"""

import argparse
import logging
import os
from pathlib import Path

import torch
import torch.distributed as dist
from pithtrain.contexts import distributed, training
from pithtrain.modules.checkpoint import find_checkpoint, load_checkpoint, save_checkpoint
from pithtrain.modules.distributed import setup_device_mesh, setup_torch_runtime
from pithtrain.modules.logging import setup_logging
from pithtrain.modules.optimizer import clip_grad_norm
from pithtrain.modules.training import setup_training
from pithtrain.pipeline import min_chunks

from slime.observability import logging_utils
from slime.observability.logging_utils import init_tracking
from slime.observability.metric_utils import compute_rollout_step
from slime.observability.profile_utils import TrainProfiler
from slime.observability.timer import Timer, timer
from slime.ray.train_actor import TrainRayActor
from slime.utils.data import process_rollout_data
from slime.utils.flops_utils import calculate_fwd_flops
from slime.utils.misc import Box
from slime.utils.types import RolloutBatch

from .data import get_microbatches
from .loss import make_sft_objective

logger = logging.getLogger(__name__)


class PithTrainRayActor(TrainRayActor):
    """
    A Ray actor owning one PithTrain training rank, one per GPU in the training group.

    init builds the model and returns the rollout to resume from, train walks the optimizer steps
    of one rollout, and save_model writes a DCP checkpoint. update_weights is a no-op under
    --debug-train-only, and sleep and wake_up refuse.
    """

    def init(self, args: argparse.Namespace, role: str, with_ref: bool = False, with_opd_teacher: bool = False) -> int:
        if args.debug_rollout_only:
            self.args = args
            return 0

        # Derived from the rollout geometry rather than read off the config file.
        self.cfg = args.pithtrain
        self.cfg.training.micro_batch_size = 1
        self.cfg.training.global_batch_size = args.global_batch_size
        steps_per_rollout = max(1, args.rollout_batch_size * args.n_samples_per_prompt // args.global_batch_size)
        self.cfg.training.max_steps = steps_per_rollout * args.num_rollout

        # Bring up the PithTrain runtime: slime owns the process group, PithTrain the rest. Rank 0
        # is the (pp, dp, cp) zero rank and the only one with a loss, so wandb attaches there.
        super().init(args, role, with_ref, with_opd_teacher)
        if dist.get_rank() == 0:
            init_tracking(args, primary=False, role=role)
        self.prof = TrainProfiler(args)
        setup_logging(self.cfg)
        setup_torch_runtime()
        setup_device_mesh(self.cfg.distributed, int(os.environ["LOCAL_RANK"]))
        setup_training(self.cfg)

        # DualPipeV gives every rank two model chunks, as interleaved VPP does, so the VPP fields
        # express its micro-batch floor: build_dp_schedule rounds each rank's per-step count up to
        # a multiple of the group size.
        self.train_parallel_config = dict()
        self.train_parallel_config["dp_size"] = distributed.dp_size
        self.train_parallel_config["cp_size"] = distributed.cp_size
        self.train_parallel_config["vpp_size"] = 2
        self.train_parallel_config["microbatch_group_size_per_vp_stage"] = min_chunks(distributed.pp_size)

        # The slime log-prob kernel reduces the softmax over the group it is handed and resolves
        # None to WORLD. PithTrain never shards the vocabulary, so hand it this rank alone.
        self.vocab_parallel_group = dist.new_group(ranks=[dist.get_rank()], use_local_synchronization=True)

        # The replica group the attention parameters reduce over, so also the group the loss
        # normalizer sums over. apply_fsdp already built this flattening at hsdp_replica 1.
        self.data_parallel_group = distributed.attn_mesh["dp", "cp"]._flatten().get_group()

        # save_model stores rollout_id + 1, so this count is already the next index. The weights
        # resume from it, but slime pins the rollout loop to 0 unless --start-rollout-id is passed.
        rollout_id = find_checkpoint(Path(args.load)) if args.load is not None else None
        if rollout_id is not None:
            load_checkpoint(Path(args.load), rollout_id)
        start_rollout_id = rollout_id or 0

        self.prof.on_init_end()
        return start_rollout_id

    def sleep(self) -> None:
        raise NotImplementedError(
            "PithRL cannot offload: the FSDP2 shards and the DualPipeV chunk records have no "
            "torch_memory_saver integration. validate_args refuses --offload-train."
        )

    def wake_up(self) -> None:
        raise NotImplementedError(
            "PithRL cannot offload: the FSDP2 shards and the DualPipeV chunk records have no "
            "torch_memory_saver integration. validate_args refuses --offload-train."
        )

    @timer
    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        """
        Write a PithTrain DCP checkpoint, stepped by completed rollouts so init resumes from it.

        force_sync is a no-op: save_checkpoint is synchronous and collective.
        """
        if self.args.debug_rollout_only:
            return
        save_checkpoint(Path(self.args.save), rollout_id + 1)

    @timer
    def update_weights(self) -> None:
        """
        A no-op: validate_args allows only --debug-train-only, so the guard below always returns.
        """
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return
        raise NotImplementedError(
            "PithRL cannot push weights into the rollout engines: live HuggingFace weight "
            "projection is not implemented. validate_args refuses anything but --debug-train-only."
        )

    def _get_rollout_data(self, rollout_data_ref: Box) -> RolloutBatch:
        """
        Dereference the share of the rollout batch for this DP rank and move it to the device.
        """
        rollout_data = process_rollout_data(rollout_data_ref, distributed.dp_rank, distributed.dp_size)
        device = distributed.device
        rollout_data["tokens"] = [
            t.to(device=device, dtype=torch.long, non_blocking=True) for t in rollout_data["tokens"]
        ]
        rollout_data["loss_masks"] = [
            t.to(device=device, dtype=torch.int, non_blocking=True) for t in rollout_data["loss_masks"]
        ]
        if "rollout_mask_sums" in rollout_data:
            rollout_data["rollout_mask_sums"] = rollout_data["rollout_mask_sums"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
        return rollout_data

    def _log_train_step(
        self,
        train_step: int,
        objective_outputs: list[torch.Tensor],
        normalizer: torch.Tensor,
        gradient_norm: torch.Tensor,
        step_global_batch_size: int,
    ) -> None:
        """
        Report the same train/* keys the Megatron backend reports, at the same step index.
        """
        if distributed.pp_rank != 0:
            return

        loss = torch.stack(objective_outputs).sum().to(device=distributed.device, dtype=torch.float32)
        dist.all_reduce(loss, op=dist.ReduceOp.SUM, group=self.data_parallel_group)
        loss = (loss / normalizer).item()

        if dist.get_rank(group=self.data_parallel_group) != 0:
            return

        payload = dict()
        payload["train/loss"] = loss
        payload["train/grad_norm"] = gradient_norm.item()
        payload["train/global_batch_size"] = step_global_batch_size
        payload["train/step"] = train_step
        for group_id, scheduler in enumerate(training.schedulers):
            payload[f"train/lr-pg_{group_id}"] = scheduler.get_last_lr()[0]

        logger.info(f"step {payload['train/step']}: {payload}")
        logging_utils.log(self.args, payload, step_key="train/step")

    def _train_one_step(
        self,
        train_step: int,
        rollout_data: RolloutBatch,
        micro_batch_indices: list[list[int]],
        step_global_batch_size: int,
    ) -> None:
        """
        Run one optimizer step over the micro-batches slime assigned this rank for it.
        """
        args, model = self.args, training.model

        model.train()
        microbatches = get_microbatches(args, rollout_data, micro_batch_indices, distributed.device)
        objective = make_sft_objective(args, self.vocab_parallel_group, distributed.cp_size)
        objective_outputs = model.step(microbatches, objective)

        # The objective returns an unnormalized sum, so divide once here, before the clip below
        # sees the gradients. The reduction runs over dp by cp rather than WORLD, since every
        # pipeline rank holds the same micro-batches.
        if args.calculate_per_token_loss:
            normalizer = sum(mb.objective_inputs.num_loss_tokens() for mb in microbatches)
            normalizer = normalizer.to(device=distributed.device, dtype=torch.float32)
            dist.all_reduce(normalizer, op=dist.ReduceOp.SUM, group=self.data_parallel_group)
            normalizer = normalizer.clamp_min(1)
        else:
            normalizer = torch.tensor(float(step_global_batch_size), device=distributed.device)
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(1.0 / normalizer)

        # Clip the gradients, then step every optimizer and its scheduler. PithTrain composes
        # more than one, since Muon and AdamW take different parameter groups.
        gradient_norm = clip_grad_norm(model, args.clip_grad, hsdp_replica=self.cfg.distributed.hsdp_replica)
        for optimizer, scheduler in zip(training.optimizers, training.schedulers, strict=True):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        self._log_train_step(train_step, objective_outputs, normalizer, gradient_norm, step_global_batch_size)

    def _log_perf_data(self, rollout_id: int) -> None:
        """
        Report the same perf/* keys the Megatron backend reports.
        """
        timer_instance = Timer()
        timings = dict(timer_instance.log_dict())
        timer_instance.reset()

        if dist.get_rank() != 0:
            return

        payload = dict()
        for key, value in timings.items():
            payload[f"perf/{key}_time"] = value
        train_time = payload.get("perf/actor_train_time", 0.0)
        if train_time > 0:
            total_flops = calculate_fwd_flops(seqlens=timer_instance.seq_lens, args=self.args)
            total_fwd_flops = total_flops / dist.get_world_size() / 1e12
            payload["perf/actor_train_tflops"] = 3 * total_fwd_flops / train_time
            payload["perf/actor_train_tok_per_s"] = sum(timer_instance.seq_lens) / train_time
        payload["rollout/step"] = compute_rollout_step(self.args, rollout_id)

        logger.info(f"perf {rollout_id}: {payload}")
        logging_utils.log(self.args, payload, step_key="rollout/step")

    def train(self, rollout_id: int, rollout_data_ref: Box, external_data: None = None) -> None:
        """
        Train on one rollout, walking the optimizer steps build_dp_schedule split it into.
        """
        if self.args.debug_rollout_only:
            return None

        with timer("data_preprocess"):
            rollout_data = self._get_rollout_data(rollout_data_ref)

        num_microbatches = rollout_data["num_microbatches"]
        global_batch_sizes = rollout_data["global_batch_sizes"]
        micro_batch_indices = rollout_data["micro_batch_indices"]
        steps_per_rollout = len(global_batch_sizes)

        offset = 0
        with timer("actor_train"):
            for step_id, (step_num_mbs, step_global_batch_size) in enumerate(
                zip(num_microbatches, global_batch_sizes, strict=True)
            ):
                step_indices = micro_batch_indices[offset : offset + step_num_mbs]
                offset += step_num_mbs
                train_step = rollout_id * steps_per_rollout + step_id
                self._train_one_step(train_step, rollout_data, step_indices, step_global_batch_size)
        assert offset == len(micro_batch_indices), f"{offset=} != {len(micro_batch_indices)=}"

        self.prof.step(rollout_id=rollout_id)
        self._log_perf_data(rollout_id)
        return None
