import logging
import time

import ray

from slime.data.checkpoint import save_checkpoint, save_held_checkpoint
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.cleanup import Cleanup
from slime.utils.misc import load_function, should_run_periodic_action

logger = logging.getLogger(__name__)


def train(args, pgs, rollout_manager, num_rollout_per_epoch, restore_plan):
    release_train = args.release_train

    # On GPUs of their own (serving.trainer_startup_overlaps_engines) the trainers start while the
    # rollout engines are still initializing; otherwise the engines were ready before this point.
    start = time.monotonic()
    logger.info("Startup: creating the training actors")
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)
    logger.info("Startup: training actors ready in %.1fs", time.monotonic() - start)
    # Join: the weight sync below connects to the engines.
    start = time.monotonic()
    ray.get(rollout_manager.wait_engines_ready.remote())
    logger.info("Startup: rollout engines joined after %.1fs more", time.monotonic() - start)

    if args.offload_rollout and not release_train:
        ray.get(rollout_manager.onload_weights.remote())

    def sync_weights(rollout_id):
        """Give the engines the weights after rollout_id's update. False: the run ends, they do not hold them."""
        report = actor_model.update_weights()
        if report is None:
            return True
        go_on = load_function(args.engine_weight_check_path)(
            args,
            rollout_id,
            report,
            save_weights=lambda **progress: save_held_checkpoint(
                args,
                rollout_id + 1,  # no batch of the next rollout has been trained
                actor_model,
                rollout_manager,
                num_rollout_per_epoch=num_rollout_per_epoch,
                **progress,
            ),
        )
        assert report["ok"] or not go_on, "the engines do not hold the trainer's weights and stay paused"
        return go_on

    # Always push actor weights to rollout once weights are loaded.
    if not sync_weights(args.start_rollout_id - 1):
        return
    # Reattached async producers stay paused until restored weights are installed.
    # This startup notification resumes them once, before entering the train loop.
    ray.get(rollout_manager.training_ready.remote())

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(actor_trains_this_step):
        # Each model auto-offloads after train() when offload_train is set,
        # so we only need clear_memory for the non-offload case.
        if not args.offload_train:
            if not args.use_critic or actor_trains_this_step:
                actor_model.clear_memory()
            else:
                critic_model.clear_memory()

    # train loop.
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())

        if release_train:
            actor_model.create()

        actor_trains = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
        if args.use_critic:
            value_refs = critic_model.async_train(rollout_id, rollout_data_ref)
            if actor_trains:
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref, external_data=value_refs))
            else:
                ray.get(value_refs)
        else:
            held = ray.get(actor_model.async_train(rollout_id, rollout_data_ref))
            if getattr(args, "held_batch_path", None) is not None and any(held):
                settle = load_function(args.held_batch_path)
                if not settle(
                    args,
                    rollout_id,
                    held,
                    train_held=lambda decision: ray.get(actor_model.async_train_held(rollout_id, decision)),  # noqa: B023
                    save_weights=lambda **progress: save_held_checkpoint(  # noqa: B023
                        args,
                        rollout_id,  # noqa: B023
                        actor_model,
                        rollout_manager,
                        num_rollout_per_epoch=num_rollout_per_epoch,
                        **progress,
                    ),
                ):
                    return

        # Runtime completion releases queue capacity, without claiming that the
        # model/optimizer or this data progress have a durable joint checkpoint.
        ray.get(rollout_manager.training_completed.remote(rollout_id))

        if release_train or should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        ):
            save_checkpoint(
                args,
                rollout_id,
                actor_model,
                critic_model,
                rollout_manager,
                actor_trains=actor_trains,
                restore_plan=restore_plan,
            )

        offload_train(actor_trains)
        if args.offload_rollout and not release_train:
            ray.get(rollout_manager.onload_weights.remote())
        was_paused = ray.get(rollout_manager.pause_rollout_admission.remote())
        if not sync_weights(rollout_id):
            return
        # Final evaluation uses the synchronized engines directly. Keep training
        # producers paused when no later rollout will consume their new work.
        if rollout_id + 1 < args.num_rollout:
            ray.get(rollout_manager.resume_rollout_admission.remote(was_paused))

        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))


def main(args, restore_plan):
    """Own the attempt's exit policy; actors only clean up their own resources."""
    with Cleanup() as cleanup:
        init_tracking(args)
        startup = None
        lease = None
        if getattr(args, "commit_checkpoints", False):
            from slime.data.checkpoint import RootLease

            # One attempt per checkpoint root for this attempt's lifetime.
            lease = RootLease.acquire(args.save)
        try:
            # Create or reattach rollout resources, then run this training attempt.
            startup = create_rollout_manager(args, restore_plan=restore_plan)
            train(
                startup.args, startup.placements, startup.manager, startup.num_rollout_per_epoch, startup.restore_plan
            )
        except BaseException:
            # Failures and interruptions retain serving and replay data for a manual
            # restart. Detach this driver's trainers instead of disposing the session.
            if startup is not None:
                try:
                    startup.close(failed=True)
                except Exception:
                    logging.getLogger(__name__).exception("Failed to clean up training attempt")
            raise
        else:
            startup.close(failed=False)
        finally:
            # Finish this driver's tracking on success, startup failure, or interruption.
            cleanup.run("finish driver tracking", finish_tracking, args)
            if lease is not None:
                cleanup.run("release checkpoint lease", lease.release)


if __name__ == "__main__":
    args, restore_plan = parse_args(return_restore_plan=True)
    configure_logger()
    main(args, restore_plan)
