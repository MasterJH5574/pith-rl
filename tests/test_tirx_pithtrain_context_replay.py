"""CPU checks of the PithTrain arm's context replay: capture validation, batch accounting, and that
the PithTrain micro-batch scores response token j of a context with the logits before it."""

import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "setup/tirx-b200/rl/pithtrain_context_replay.py"
CHECKPOINT = "/models/Qwen3.8-27B"


def manifest(contexts=None):
    contexts = contexts or [
        {"tokens": [5, 6, 7, 8, 9, 10], "response_length": 3, "loss_mask": [1, 0, 1],
         "rollout_log_probs": [-0.5, 0.0, -0.25], "weight_versions": ["frozen-checkpoint-smoke"] * 3,
         "kind": "execution"},
        {"tokens": [11, 12, 13, 14], "response_length": 2, "loss_mask": [1, 1],
         "rollout_log_probs": [-1.0, -2.0], "weight_versions": ["frozen-checkpoint-smoke"] * 2,
         "kind": "summary"},
    ]
    return {"status": "passed", "checkpoint": CHECKPOINT, "contexts": contexts,
            "generated_tokens": sum(sum(c["loss_mask"]) for c in contexts)}


@pytest.fixture(scope="module")
def replay():
    return runpy.run_path(str(SCRIPT), run_name="replay_test")


def test_capture_validation_and_accounting(replay):
    rows = replay["validated_rows"](manifest(), CHECKPOINT)
    assert [r.tokens for r in rows] == [[5, 6, 7, 8, 9, 10], [11, 12, 13, 14]]
    batch, total = replay["build_batch"](rows, manifest())
    assert total == 4 and batch["rollout_mask_sums"] == [4, 4]
    with pytest.raises(ValueError, match="checkpoint differs"):
        replay["validated_rows"](manifest(), "/other")
    with pytest.raises(ValueError, match="did not pass"):
        replay["validated_rows"]({**manifest(), "status": "failed"}, CHECKPOINT)
    bad = manifest()
    bad["contexts"][0]["rollout_log_probs"][1] = -0.1  # an observation token with a probability
    with pytest.raises(ValueError, match="Observation tokens"):
        replay["validated_rows"](bad, CHECKPOINT)
    mixed = manifest()
    mixed["contexts"][1]["weight_versions"] = ["frozen-checkpoint-smoke", "1"]
    with pytest.raises(ValueError, match="provenance"):
        replay["validated_rows"](mixed, CHECKPOINT)


def test_pithtrain_microbatch_scores_each_response_token(replay):
    torch = pytest.importorskip("torch")
    pytest.importorskip("pithtrain")
    from types import SimpleNamespace

    from slime.backends.pithtrain_utils.data import get_microbatches

    rows = replay["validated_rows"](manifest(), CHECKPOINT)
    batch, _ = replay["build_batch"](rows, manifest())
    args = SimpleNamespace(pithtrain=SimpleNamespace(training=SimpleNamespace(sequence_length=32, fp8=False)))
    for index, context in enumerate(manifest()["contexts"]):
        data = replay["rollout_data_for"](batch, index, torch.device("cpu"))
        (microbatch,) = get_microbatches(args, data, [[0]], torch.device("cpu"))
        (start, length), = microbatch.objective_inputs.response_spans
        tokens, prompt = context["tokens"], len(context["tokens"]) - context["response_length"]
        assert length == context["response_length"]
        # logits at start + j score response token j, i.e. tokens[prompt + j]
        assert microbatch.objective_inputs.targets[start:start + length].tolist() == tokens[prompt:]
        assert microbatch.model_inputs[0].tolist() == [tokens]
        assert json.dumps(microbatch.cu_seqlens.tolist()) == json.dumps([0, len(tokens)])
