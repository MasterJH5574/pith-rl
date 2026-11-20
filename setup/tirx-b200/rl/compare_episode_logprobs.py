"""Compare frozen per-token log-probabilities of one rollout across backends (diagnostic).

usage: compare_episode_logprobs.py <sglang.json> <name>=<logprobs.json> [...]

<sglang.json> holds the episode "tokens", "prompt_length", response "loss_mask" and the
behavior "rollout_log_probs". Each backend file holds per-position log p(tokens[i+1]) as
"logprobs" (Megatron) or "production"/"eager" (PithTrain); every array becomes a source.
Action tokens (loss_mask == 1) are scored against SGLang and against megatron with the
bounded-one-update-v1 policy; all positions are summarized against megatron.
"""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.probability_alignment import alignment_report


def load_sources(arguments, n):
    sources = {}
    for argument in arguments:
        name, path = argument.split('=', 1)
        data = json.loads(Path(path).read_text())
        for key in ('logprobs', 'production', 'eager'):
            if key in data:
                label = name if key == 'logprobs' else f'{name}-{key}'
                values = data[key]
                if len(values) != n:
                    raise ValueError(f'{label}: {len(values)} positions, expected {n}')
                sources[label] = values
    return sources


def summary(report):
    keys = ('status', 'failures', 'action_tokens', 'mean_absolute_ratio_error', 'outside_20_percent_fraction',
            'ratio_min', 'ratio_max')
    return {k: report[k] for k in keys}


def main():
    episode = json.loads(Path(sys.argv[1]).read_text())
    tokens, prompt = episode['tokens'], episode['prompt_length']
    n = len(tokens) - 1
    sources = load_sources(sys.argv[2:], n)
    actions = [prompt + j - 1 for j, m in enumerate(episode['loss_mask']) if m]
    behavior = [episode['rollout_log_probs'][j] for j, m in enumerate(episode['loss_mask']) if m]
    result = {'episode': episode.get('source'), 'positions': n, 'action_tokens': len(actions), 'vs_sglang': {},
              'vs_megatron_actions': {}, 'vs_megatron_all_positions': {}}
    for label, values in sources.items():
        result['vs_sglang'][label] = summary(alignment_report([values[i] for i in actions], behavior))
        result[f'mean_nll_{label}'] = -math.fsum(values) / n
    reference = sources.get('megatron')
    if reference:
        for label, values in sources.items():
            if label == 'megatron':
                continue
            result['vs_megatron_actions'][label] = summary(
                alignment_report([values[i] for i in actions], [reference[i] for i in actions]))
            diffs = [abs(a - b) for a, b in zip(values, reference)]
            blocks = [round(math.fsum(diffs[i:i + 1024]) / len(diffs[i:i + 1024]), 4) for i in range(0, n, 1024)]
            result['vs_megatron_all_positions'][label] = {
                **summary(alignment_report(values, reference)), 'mean_abs_logprob_diff_by_1024': blocks}
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
