# Sourced, in the repository root, by run_one_step_pithtrain.sh and run_async_pithtrain.sh after rollout_args.sh.
# Sets training_args, the slime arguments of the update itself, which the single-update run and the asynchronous run
# share: the trainer's node, the loss, the guards of one_step.py and the weight-version probe.
#
# slime's rollout correction in the loss: token TIS truncated at 2, token rejection outside [0.5, 2] and the 1e-4
# sequence veto (examples/train_infer_mismatch_helper/mis.yaml), on the frozen trainer's own old log-probs, which
# SGLang's behavior log-probs would correct twice.
training_args=(
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 --micro-batch-size 1
  --advantage-estimator grpo --kl-coef 0 --entropy-coef 0 --eps-clip 0.2 --eps-clip-high 0.2
  --loss-type policy_loss --clip-grad 1.0 --log-probs-chunk-size 128
  --use-tis --custom-tis-function-path examples.train_infer_mismatch_helper.mis.compute_mis_weights_with_cp
  --custom-config-path examples/train_infer_mismatch_helper/mis.yaml
  --rollout-data-postprocess-path examples.tirx_agent.one_step.guard_frozen_batch_pithtrain
  --held-batch-path examples.tirx_agent.alignment_hold.settle
  --custom-pithtrain-before-optimizer-step-hook-path examples.tirx_agent.one_step.guard_optimizer_step_pithtrain
  --eval-function-path slime.rollout.sglang_rollout.generate_rollout
  --eval-config setup/tirx-b200/rl/weight-sync-eval.json --skip-eval-before-train)
# Compare the engines' weights with the trainer's after every sync: launch_trial.py turns it on. About 0.7 s a sync.
if [[ ${TIRX_CHECK_ENGINE_WEIGHTS:-0} == 1 ]]; then
  training_args+=(--engine-weight-check-path examples.tirx_agent.engine_weights.settle)
fi
