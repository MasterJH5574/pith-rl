"""Convert the verified Qwen3.8-27B HuggingFace checkpoint to PithTrain's step-0 DCP root.

usage: python pithtrain_hf2dcp.py <hf checkpoint dir> <checkpoint root>
Writes <root>/torch-dcp/00000000, the layout --load expects (the newest step under root is loaded).
CPU-only; the text tower and lm_head are converted, the vision tower and MTP head skipped.
"""
import sys
from pathlib import Path

from pithtrain.tasks.convert_checkpoint import ConvertCheckpointCfg, launch

source, root = Path(sys.argv[1]), Path(sys.argv[2])
target = root / "torch-dcp" / "00000000"
if target.exists():
    raise SystemExit(f"{target} exists; refusing to overwrite a checkpoint")
cfg = ConvertCheckpointCfg()
cfg.operation = "hf2dcp"
cfg.load_path = source
cfg.save_path = target
launch(cfg)
