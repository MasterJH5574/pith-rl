"""
The PithTrainActorCfg run-qwen3-30B-A3B-eval-aime-pithtrain.sh names: the config of the RL pair with
training.model pointed at the checkpoint to evaluate. Under --debug-rollout-only no trainer starts,
so only the model path matters, but argument parsing reads the other training fields too.
"""

import os
from pathlib import Path

from parity.rl_qwen3_30b_a3b import cfg

cfg.training.model = Path(os.environ["EVAL_HF_CHECKPOINT"])
