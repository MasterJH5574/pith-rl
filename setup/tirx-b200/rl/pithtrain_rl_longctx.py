"""One PithTrain RL update on synthetic long episodes, on one node without SGLang: the real slime
driver (train.main) and PithTrain actor with the TIRx run's training arguments
(run_one_step_pithtrain.sh), on examples.tirx_agent.synthetic_rollout data. Reports the actor's
perf/train_peak_memory_gib and train time in the log. Run by pithtrain_rl_longctx.sh.
usage: python pithtrain_rl_longctx.py <data .pt> <samples> <length> <prompt> -- <slime arguments>
"""
import os
import sys
from pathlib import Path

import ray

data, samples, length, prompt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
assert sys.argv[5] == "--"
sys.argv = [sys.argv[0], *sys.argv[6:], "--load-debug-rollout-data", data]

from examples.tirx_agent.synthetic_rollout import write  # noqa: E402
from slime.observability.logging_utils import configure_logger  # noqa: E402
from slime.utils.arguments import parse_args  # noqa: E402

if not Path(data).exists():
    write(data, samples, length, prompt)
args, restore = parse_args(return_restore_plan=True)
ray.init(address="local", num_gpus=8, num_cpus=32, include_dashboard=False,
         _temp_dir=os.environ["TIRX_RAY_TEMP"])
try:
    from train import main

    configure_logger()
    main(args, restore)
finally:
    ray.shutdown()
