"""Rollout-only benchmark driver: the one-step's real twenty-sibling rollout, no trainer.

slime's --debug-rollout-only: SGLang engines load the frozen checkpoint, the fully-async worker runs
the twenty episodes through examples.tirx_agent.generate (real sandboxes and judge), and nothing is
trained, synchronized or checkpointed. The retained traces (TIRX_RL_OUTPUT/train) feed
rollout_timeline.py and, optionally, a trainer replay of the generated contexts.
"""
import json
import os
from pathlib import Path
import tempfile
import time

import ray
from slime.utils.arguments import parse_args
from slime.observability.logging_utils import configure_logger

args, restore = parse_args(return_restore_plan=True)
if not args.debug_rollout_only or args.num_rollout != 1:
    raise RuntimeError('The rollout benchmark runs exactly one rollout with --debug-rollout-only')
if args.save is not None or args.eval_interval is not None:
    raise RuntimeError('The rollout benchmark never saves or evaluates')
output = Path(os.environ['TIRX_RL_OUTPUT'])
output.mkdir(parents=True, exist_ok=True)
def describe(value):
    try:
        return str(value)
    except Exception:  # partially initialized backend configs cannot always render themselves
        return f'<{type(value).__name__}>'


(output / 'parsed-args.json').write_text(json.dumps(vars(args), indent=2, default=describe))
env = {name: value for name, value in os.environ.items()
       if name.startswith('TIRX_') or name in ('PYTHONPATH', 'SLURM_JOB_ID', 'SLURM_JOB_UID',
           'SLURM_JOB_USER', 'PITH_TIRX_JUDGE_WAIT_SECONDS', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
ray.init(address='local', num_gpus=args.rollout_num_gpus, num_cpus=24, include_dashboard=False,
         _temp_dir=tempfile.mkdtemp(prefix='pith-rl-rollout-bench-'), runtime_env={'env_vars': env})
try:
    from train import main
    configure_logger()
    started = time.time()
    main(args, restore)
    (output / 'bench-result.json').write_text(json.dumps({'status': 'passed', 'driver_start': started,
        'driver_end': time.time()}, indent=2))
finally:
    ray.shutdown()
