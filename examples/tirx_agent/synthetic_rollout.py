"""Synthetic rollouts for memory and time probes of the PithTrain RL step (pithtrain_rl_longctx.py).

write() saves --samples episodes of one prompt as slime's debug rollout data
(--load-debug-rollout-data), which skips SGLang and trains on them through the real actor: GRPO
advantages, the trainer's no-grad replay, the policy loss with slime's rollout correction and one
AdamW step. Tokens are random, the first --prompt tokens of each episode are its prompt, half of the
response tokens are trained (tool output is masked in real episodes), rewards alternate 0 and 1, and
the rollout log-probs are a constant. What is measured does not depend on the values.
"""
import torch

from slime.utils.types import Sample

VOCAB = 248000
"""
Token ids drawn from [1, VOCAB), inside Qwen3.8's 248,320-token vocabulary.
"""


def write(path, samples: int, length: int, prompt: int, seed: int = 0) -> None:
    """
    Save samples episodes of length tokens (prompt of them the prompt) to path.
    """
    generator = torch.Generator().manual_seed(seed)
    response = length - prompt
    data = []
    for index in range(samples):
        sample = Sample(group_index=0, index=index, prompt="synthetic", status=Sample.Status.COMPLETED)
        sample.tokens = torch.randint(1, VOCAB, (length,), generator=generator).tolist()
        sample.response_length = response
        sample.loss_mask = (torch.rand(response, generator=generator) < 0.5).int().tolist()
        sample.rollout_log_probs = [-1.0] * response
        sample.reward = float(index % 2)
        data.append(sample.to_dict())
    torch.save({"rollout_id": 0, "samples": data}, path)


def keep_batch(args, rollout_id, data) -> None:
    """
    A --rollout-data-postprocess-path that accepts every batch. Setting one makes the PithTrain actor
    run its no-grad replay before training, as the TIRx guard does in real runs.
    """
