"""Rollout sampling of the TIRx controller (generate.py).

By default every request samples at temperature 1 from the full distribution. "rollout_sampling" in
TIRX_RL_CONFIG, e.g. {"top_p": 0.95, "top_k": 20}, selects a truncated rollout-only arm: the launch
flags come from it (run_rollout_bench.sh asks `python -m examples.tirx_agent.sampling flags`), and
generate.py checks every SGLang request against it. Training refuses it: the trainer's log-probs are
full-softmax ones, and correcting truncated behaviour log-probs is not supported yet.
"""
import json
from pathlib import Path
import sys

FULL_SUPPORT = {'temperature': 1, 'top_p': 1, 'top_k': -1}
# Every other sampler setting stays at SGLang's neutral value.
NEUTRAL = {'min_p': 0, 'frequency_penalty': 0, 'presence_penalty': 0, 'repetition_penalty': 1}
TRAINING_REFUSAL = ('Training with truncated rollout sampling ("rollout_sampling" in TIRX_RL_CONFIG) is not '
                    'supported yet; it is a rollout-only arm (run_rollout_bench.sh)')


def configured(config):
    """The config's validated rollout_sampling ({'top_p', 'top_k'}), or None for full support."""
    sampling = config.get('rollout_sampling')
    if sampling is None:
        return None
    if not isinstance(sampling, dict) or set(sampling) != {'top_p', 'top_k'}:
        raise ValueError('rollout_sampling must name exactly top_p and top_k')
    top_p, top_k = sampling['top_p'], sampling['top_k']
    if isinstance(top_p, bool) or not isinstance(top_p, (int, float)) or not 0 < top_p <= 1:
        raise ValueError(f'rollout_sampling top_p must be in (0, 1], got {top_p!r}')
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not (top_k == -1 or top_k >= 1):
        raise ValueError(f'rollout_sampling top_k must be -1 or a positive integer, got {top_k!r}')
    if (top_p, top_k) == (1, -1):
        raise ValueError('rollout_sampling must truncate; omit it for full-support sampling')
    return {'top_p': top_p, 'top_k': top_k}


def effective(sampling):
    """The sampler settings every request of the episode must carry."""
    return {**FULL_SUPPORT, **(sampling or {}), **NEUTRAL}


def validate(params, sampling=None):
    """Raise unless the slime-built sampling params are the configured ones exactly."""
    expected = effective(sampling)
    top_k = params.get('top_k', -1)
    if sampling is None:
        if (params.get('temperature', 1) != 1 or params.get('top_p', 1) != 1 or top_k not in (-1, 0)
                or any(params.get(key, value) != value for key, value in NEUTRAL.items())):
            raise ValueError('Initial RL requires temperature=1 and unmodified full-support sampling')
        return
    actual = {key: params.get(key, value) for key, value in {**FULL_SUPPORT, **NEUTRAL}.items()}
    if expected['top_k'] == -1 and top_k == 0:
        actual['top_k'] = -1
    if actual != expected:
        raise ValueError(f'Rollout sampling {actual} differs from the configured rollout_sampling {expected}; '
                         'launch with the flags `python -m examples.tirx_agent.sampling flags` prints')


def request_params(params, sampling, max_new_tokens):
    """The SGLang request's sampling params. Full support forces top_k -1 as before; the truncated arm
    keeps the configured top_p/top_k and drops slime's return_top_p_token_ids request (nothing here
    consumes the nucleus ids)."""
    if sampling is None:
        return {**params, 'max_new_tokens': max_new_tokens, 'top_k': -1}
    request = {key: value for key, value in params.items() if key != 'custom_params'}
    return {**request, 'max_new_tokens': max_new_tokens, 'top_k': sampling['top_k']}


def refuse_training(config):
    """Raise when a training launch's config selects truncated rollout sampling."""
    if configured(config) is not None:
        raise RuntimeError(TRAINING_REFUSAL)


def load(path):
    return json.loads(Path(path).read_text()) if path else {}


def flags(config):
    """slime's rollout sampling flags for the config."""
    params = effective(configured(config))
    return ['--rollout-temperature', str(params['temperature']), '--rollout-top-p', str(params['top_p']),
            '--rollout-top-k', str(params['top_k'])]


if __name__ == '__main__':
    # flags [config]: one flag or value per line, for the launch scripts.
    if len(sys.argv) not in (2, 3) or sys.argv[1] != 'flags':
        raise SystemExit('usage: python -m examples.tirx_agent.sampling flags [config.json]')
    print('\n'.join(flags(load(sys.argv[2] if len(sys.argv) == 3 else None))))
