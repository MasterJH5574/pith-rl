"""When the trainer's probabilities are too far from the engine's to train on a batch: the named policies, the
options that change them for one run, and the check of measured values against them. No torch here: the launcher, the
driver, the monitor and the trainer all read it.

The measured distance of a batch, over its action tokens, with ratio = exp(trainer log-prob - engine log-prob):
  k3_kl         mean of ratio - 1 - log(ratio), a KL estimate that is never negative ("K3" in Schulman's note);
  extreme       share of tokens with a ratio outside extreme_band;
  outside 20%   share of tokens with a ratio outside 0.8 .. 1.2.
Healthy batches (five replays, 14.6M tokens): k3_kl 0.00078-0.00088, extreme 0.005%, outside 20% 0.39-0.43%; the worst
episode had k3_kl 0.00097. With every token's error multiplied by k, for the five tasks:
  k         x1.1            x1.25           x1.5            x2
  outside   0.53-0.59%      0.77-0.87%      1.43-1.65%      4.4-5.0%
  k3_kl     0.0009-0.0011   0.0012-0.0014   0.0017-0.0020   0.0031-0.0035

Options of a run (all optional; recorded with every report):
  TIRX_ALIGNMENT_POLICY        a name in POLICIES (default DEFAULT_POLICY)
  TIRX_ALIGNMENT_LIMITS        JSON object that replaces some of its numbers, e.g. {"group_k3_kl_max": 0.004}
  TIRX_ALIGNMENT_WAIT_MINUTES  how long a held batch waits for a decision (alignment_hold.py; default 30)
  TIRX_ALIGNMENT_NO_ANSWER     then: "stop" (default: save the weights and end the run) or "skip" (go on without it)
"""
import json
import math
import os

POLICIES = {
    # The rule of the runs before: a batch stops on its share outside 20% or its extreme tokens.
    'alignment-batch-gate-v2': {
        'group_k3_kl_max': None,
        'group_extreme_fraction_max': 1e-3,
        'group_outside_20_percent_fraction_max': 0.005,
        'episode_k3_kl_max': None,
        'dropped_episode_fraction_max': 0.,
        'stop_on_version_mismatch': False,
        'extreme_band': [0.5, 2.0],
        'group_k3_kl_warn': None,
        'group_outside_20_percent_fraction_warn': None,
        'episode_mean_absolute_ratio_error_warn': 0.02,
        'episode_outside_20_percent_fraction_warn': 0.01,
    },
    'alignment-k3-gate-v3': {
        # Stop the batch. k3_kl reaches 0.003 at x1.84-1.96 of the healthy error.
        'group_k3_kl_max': 0.003,
        'group_extreme_fraction_max': 1e-3,
        'group_outside_20_percent_fraction_max': None,
        # Leave an episode out of the batch, unless that takes more than this share of the batch's episodes (2 of
        # 20): then the fault is not one episode's, and the batch stops.
        'episode_k3_kl_max': 0.005,
        'dropped_episode_fraction_max': 0.1,
        # Stop a batch with tokens of a policy the run does not allow: more versions behind the trainer than
        # async_steps.staleness_bound, newer than the trainer, or of no known version. False only reports them.
        'stop_on_version_mismatch': True,
        'extreme_band': [0.5, 2.0],
        # Warn. 1% outside 20% is x1.31-1.36 of the healthy error, and it is about 4% where k3_kl stops the batch;
        # k3_kl 0.0016 is twice its healthy value.
        'group_k3_kl_warn': 0.0016,
        'group_outside_20_percent_fraction_warn': 0.01,
        'episode_mean_absolute_ratio_error_warn': 0.02,
        'episode_outside_20_percent_fraction_warn': 0.01,
    },
}
DEFAULT_POLICY = 'alignment-k3-gate-v3'
# The batch's stops: limit -> the measured value it bounds.
STOPS = {'group_k3_kl_max': 'group_k3_kl', 'group_extreme_fraction_max': 'group_extreme_fraction',
         'group_outside_20_percent_fraction_max': 'group_outside_20_percent_fraction'}
WARNINGS = {'group_k3_kl_warn': 'group_k3_kl',
            'group_outside_20_percent_fraction_warn': 'group_outside_20_percent_fraction'}
NEVER_NULL = ('extreme_band', 'dropped_episode_fraction_max', 'stop_on_version_mismatch')
NO_ANSWER = ('stop', 'skip')


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def change(limits, changes):
    """`limits` (a policy record) with some of its numbers replaced; ValueError names what is wrong with them."""
    if not isinstance(changes, dict):
        raise ValueError(f'Alignment limits must be a JSON object, not {changes!r}')
    result = {**limits, 'extreme_band': list(limits['extreme_band'])}
    for name, value in changes.items():
        if name not in POLICIES[DEFAULT_POLICY]:
            raise ValueError(f'Unknown alignment limit {name!r}; known: {", ".join(POLICIES[DEFAULT_POLICY])}')
        if name == 'extreme_band':
            valid = (isinstance(value, (list, tuple)) and len(value) == 2 and all(map(_number, value))
                     and 0 < value[0] < 1 < value[1])
        elif name == 'stop_on_version_mismatch':
            valid = type(value) is bool
        elif value is None:
            valid = name not in NEVER_NULL
        else:
            valid = _number(value) and ('fraction' not in name or value <= 1)
        if not valid:
            raise ValueError(f'Alignment limit {name} cannot be {value!r}')
        result[name] = list(value) if name == 'extreme_band' else value
    if all(result[name] is None for name in STOPS):
        raise ValueError(f'At least one of {", ".join(STOPS)} must stay set')
    base = POLICIES[result['version']]
    result['changed'] = sorted(name for name in base if result[name] != base[name])
    return result


def policy(name=DEFAULT_POLICY, changes=None):
    """A policy as every report records it: its numbers, `version` (its name) and `changed` (the numbers that differ
    from that version)."""
    if name not in POLICIES:
        raise ValueError(f'Unknown alignment policy {name!r}; known: {", ".join(POLICIES)}')
    return change({**POLICIES[name], 'version': name}, {} if changes is None else changes)


def run_policy(environment=os.environ):
    """The policy of this run, from its options."""
    text = environment.get('TIRX_ALIGNMENT_LIMITS') or '{}'
    try:
        changes = json.loads(text)
    except ValueError as error:
        raise ValueError(f'TIRX_ALIGNMENT_LIMITS is not JSON: {text!r}') from error
    return policy(environment.get('TIRX_ALIGNMENT_POLICY') or DEFAULT_POLICY, changes)


def hold_options(environment=os.environ):
    """(seconds a held batch waits for a decision, what happens without one)."""
    text = environment.get('TIRX_ALIGNMENT_WAIT_MINUTES') or '30'
    try:
        minutes = float(text)
    except ValueError:
        minutes = math.nan
    if not (math.isfinite(minutes) and minutes >= 0):
        raise ValueError(f'TIRX_ALIGNMENT_WAIT_MINUTES cannot be {text!r}')
    answer = environment.get('TIRX_ALIGNMENT_NO_ANSWER') or 'stop'
    if answer not in NO_ANSWER:
        raise ValueError(f'TIRX_ALIGNMENT_NO_ANSWER is {answer!r}, not one of {", ".join(NO_ANSWER)}')
    return minutes * 60, answer


def over(measured, limits, bounds):
    """The texts of the limits in `bounds` that the measured values pass. A value that is missing or not a number
    passes every limit."""
    found = []
    for name, key in bounds.items():
        value = measured.get(key)
        if limits[name] is not None and not (_number(value) and value <= limits[name]):
            found.append(f'{key} {value if value is None else format(value, ".6f")} above {name} {limits[name]}')
    return found


def measure_ratios(ratios, extreme_band):
    """The batch values of a list of ratios (the per-token evidence of a replay)."""
    n = len(ratios)
    if not n or not all(_number(r) and r > 0 for r in ratios):
        raise ValueError('Replay ratios must be finite and positive')
    low, high = extreme_band
    return {'actions': n, 'group_k3_kl': math.fsum(r - 1 - math.log(r) for r in ratios) / n,
            'group_extreme_fraction': sum(not low <= r <= high for r in ratios) / n,
            'group_outside_20_percent_fraction': sum(not .8 <= r <= 1.2 for r in ratios) / n}
