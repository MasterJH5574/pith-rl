"""Trainer-replay alignment of a whole rollout group under a candidate inference recipe (diagnostic).

  export <run dir> <contexts.json> [--recipe JSON]
      Every trainable context of every episode in <run dir>/train (closed compaction segments and
      the final execution context) becomes one context of a pithtrain_context_replay.py /
      megatron_context_replay.py input. Requires one frozen policy version per episode; it is
      relabelled to the replay scripts' frozen label. The manifest is diagnostic only: never train.
  summarize <contexts.json> <replay output dir>
      Per-episode and group batch health from the replay's per-context ratios, as the one-step
      guard reports it: mean |r-1|, fraction outside [0.8, 1.2], tokens outside [0.5, 2].
"""
import argparse
import json
import math
from pathlib import Path


def export(run, destination, recipe):
    contexts, owners, versions = [], [], set()
    episodes = sorted(Path(run, 'train').glob('group-*-episode-*'), key=lambda p: int(p.name.rsplit('-', 1)[1]))
    for directory in episodes:
        sample = json.loads((directory / 'episode.json').read_text())
        metadata = sample.get('metadata') or {}
        segments = list(metadata.get('tirx_closed_segments', [])) + [{
            'kind': 'execution', 'tokens': sample['tokens'], 'response_length': sample['response_length'],
            'loss_mask': sample['loss_mask'], 'rollout_log_probs': sample['rollout_log_probs'],
            'weight_versions': sample['weight_versions']}]
        for segment in segments:
            if not segment.get('loss_mask') or not any(segment['loss_mask']):
                continue
            seen = set(segment['weight_versions'])
            if len(seen) != 1:
                raise ValueError(f'{directory.name}: mixed or missing policy versions {seen}')
            versions |= seen
            contexts.append({k: segment[k] for k in ('kind', 'tokens', 'response_length', 'loss_mask', 'rollout_log_probs')}
                            | {'weight_versions': ['frozen-checkpoint-smoke'] * len(segment['weight_versions'])})
            owners.append(directory.name)
    if len(versions) != 1:
        raise ValueError(f'The group crossed policy versions: {versions}')
    parsed = json.loads(Path(run, 'parsed-args.json').read_text())
    manifest = {'checkpoint': parsed['hf_checkpoint'], 'status': 'passed',
        'purpose': 'diagnostic only; ungraded, never train', 'source_run': str(Path(run).resolve()),
        'recipe': recipe, 'original_weight_version': versions.pop(),
        'deterministic_inference': bool(parsed.get('sglang_enable_deterministic_inference')),
        'disable_radix_cache': bool(parsed.get('sglang_disable_radix_cache')),
        'infrastructure_error': None,
        'episode_interrupted': False, 'contexts': contexts, 'episode_of_context': owners,
        'generated_tokens': sum(sum(c['loss_mask']) for c in contexts)}
    Path(destination).write_text(json.dumps(manifest))
    print(json.dumps({'contexts': len(contexts), 'episodes': len(set(owners)),
                      'generated_tokens': manifest['generated_tokens']}))


def health(ratios):
    n = len(ratios)
    return {'actions': n, 'mean_abs_ratio_minus_1': sum(abs(r - 1) for r in ratios) / n,
            'outside_0_8_1_2': sum(not 0.8 <= r <= 1.2 for r in ratios) / n,
            'outside_0_5_2': sum(not 0.5 <= r <= 2 for r in ratios) / n,
            'extreme_count': sum(not 0.5 <= r <= 2 for r in ratios),
            'mean_abs_log_ratio': sum(abs(math.log(r)) for r in ratios) / n}


def summarize(contexts_path, replay):
    manifest = json.loads(Path(contexts_path).read_text())
    per_episode, group = {}, []
    for index, owner in enumerate(manifest['episode_of_context']):
        ratios = json.loads(Path(replay, 'trainer', f'context-{index}.json').read_text())['action_ratios']
        per_episode.setdefault(owner, []).extend(ratios)
        group.extend(ratios)
    episodes = {name: health(r) for name, r in per_episode.items()}
    means = sorted(e['mean_abs_ratio_minus_1'] for e in episodes.values())
    result = {'recipe': manifest.get('recipe'), 'group': health(group),
              'episode_mean_abs_ratio_minus_1_range': [means[0], means[-1]],
              'episode_mean_abs_ratio_minus_1_median': means[len(means) // 2], 'episodes': episodes}
    Path(replay, 'group-alignment.json').write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != 'episodes'}, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export')
    e.add_argument('run'); e.add_argument('destination'); e.add_argument('--recipe', default='{}')
    s = sub.add_parser('summarize')
    s.add_argument('contexts'); s.add_argument('replay')
    args = parser.parse_args()
    if args.command == 'export':
        export(args.run, args.destination, json.loads(args.recipe))
    else:
        summarize(args.contexts, args.replay)
