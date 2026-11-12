"""Checkpoint guards for the built-in continuous async policy data source."""


def requires_async_cursor(args):
    return (
        getattr(args, "train_backend", None) == "pithtrain"
        and getattr(args, "loss_type", None) == "policy_loss"
        and not getattr(args, "debug_train_only", False)
        and not getattr(args, "debug_rollout_only", False)
        and not getattr(args, "load_debug_rollout_data", None)
        and getattr(args, "rollout_function_path", None)
        == "slime.rollout.fully_async_rollout.generate_rollout_fully_async"
        and getattr(args, "data_source_path", None) in (
            "slime.data.data_source.RolloutDataSource",
            "slime.data.data_source.RolloutDataSourceWithBuffer",
        )
    )


def validate_load(args, loaded_step):
    # The PithTrain backend has no --ref-load: the weights of a run come from the checkpoint under
    # --load and from nothing else. Without one the model trains from its random init.
    if args.load is not None and loaded_step is None:
        raise FileNotFoundError(f"--load {args.load} holds no complete checkpoint under torch-dcp/")


def validate_start_id(args, loaded_step):
    if requires_async_cursor(args) and args.start_rollout_id is not None and args.start_rollout_id != loaded_step:
        raise ValueError(f"--start-rollout-id={args.start_rollout_id} does not match loaded learner step {loaded_step}")


def validate_async_cursor(state):
    required = ("sample_offset", "epoch_id", "sample_group_index", "sample_index")
    if any(type(state.get(key)) is not int or state[key] < 0 for key in required):
        raise ValueError("Continuous async resume requires a complete nonnegative data cursor")
    worker = state.get("consumers", {}).get("fully_async", {})
    if not isinstance(worker.get("ready"), list):
        raise ValueError("Continuous async resume requires the saved fully_async ready queue")
