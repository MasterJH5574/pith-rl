"""
Where pithtrain_parse_args takes the model directory from: --hf-checkpoint, else the config.
"""

import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from slime.backends.pithtrain_utils import arguments


def PithTrainActorCfg():
    # The fields pithtrain_parse_args reads, without importing PithTrain.
    return SimpleNamespace(training=SimpleNamespace(lr=1e-6, seed=0),
                           distributed=SimpleNamespace(timeout=timedelta(minutes=30)))


def parse(monkeypatch, cfg, *argv):
    def provider(parser):
        parser.add_argument("--hf-checkpoint", default=None)
        parser.add_argument("--actor-num-nodes", type=int, default=1)
        parser.add_argument("--actor-num-gpus-per-node", type=int, default=8)
        return parser

    monkeypatch.setattr(arguments, "load_function", lambda path: cfg)
    monkeypatch.setattr(arguments.AutoConfig, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(arguments, "_derive_model_shape", lambda args, hf: None)
    monkeypatch.setattr(sys, "argv", ["train.py", "--pithtrain-config", "m.cfg", *argv])
    return arguments.pithtrain_parse_args(provider)


def test_hf_checkpoint_names_the_model(monkeypatch):
    cfg = PithTrainActorCfg()
    args = parse(monkeypatch, cfg, "--hf-checkpoint", "/models/a")
    assert args.hf_checkpoint == "/models/a" and cfg.training.model == Path("/models/a")


def test_the_config_names_it_without_the_flag(monkeypatch):
    cfg = PithTrainActorCfg()
    cfg.training.model = Path("/models/b")
    assert parse(monkeypatch, cfg).hf_checkpoint == "/models/b"


def test_no_model_anywhere_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="--hf-checkpoint"):
        parse(monkeypatch, PithTrainActorCfg())
