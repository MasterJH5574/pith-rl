"""Credit assignment inside one TIRx episode: where its training segments start and what each earns.

credit_mode (TIRX_RL_CONFIG 'credit_mode'):
- 'episode' (default): one reward per episode, its graded kernel's, shared by every token. This
  module is not used; training.export_episode and post_process_rewards behave as before.
- 'two_phase': the episode is cut at the end of the turn that produced its first verified-correct
  kernel. The acquisition segment (start to that cut) keeps the episode reward and today's group
  normalization. The optimization segment (after the cut) earns
      r_opt = clip(log(incumbent_latency / best_latency), 0, clip)   if the ratio exceeds threshold
      r_opt = 0                                                      otherwise
  where the incumbent is the first-correct kernel, its speedup floored at floor_speedup (1.0 = the
  task's reference latency), and best is the graded kernel. Optimization advantages are
  leave-one-episode-out over the group's episodes that reached a correct kernel and have
  optimization tokens: A = r - mean(r of the others), no std division; 0 with fewer than two.
- 'stairs': as two_phase, and also cut after each later verified kernel that beats the current
  stair by more than threshold. Each optimization segment earns its own improvement d_j plus the
  discounted later ones, R_j = sum_{k>=j} gamma^(k-j) d_k, and the d_k telescope to the
  two-phase total (clipped as a cumulative sum). All optimization segments of a group share one
  pool; each training sample's advantage is scaled so that the loss averages per segment and then
  per rollout (Ascend-style) under slime's per-rollout token mean.

Segment boundaries are logical: a cut is (context index, response offset) and may fall inside one
attention context (context = closed segment or the current execution, as in export_episode). Every
sampled token still trains exactly once with its own log-prob: a cut context is exported as one
sample per piece, each piece's prompt being the context's tokens before it.

Torch-free, so it is tested with test_core-sized tests.
"""
import math

from .performance_reward import CALIBRATION

MODES = ('episode', 'two_phase', 'stairs')
DEFAULTS = {
    'threshold': 1.05,          # an improvement counts only when the speed ratio exceeds this
    'clip': math.log(3.),       # cap on the total log improvement (Dr. Kernel clips speedup at 3)
    'floor_speedup': 1.0,       # incumbent speedup floor, in reference_ms / latency units
    'gamma': 0.4,               # stairs: discount on later improvements (Kevin-32B's value)
    'segment_mean_loss': None,  # loss per segment, then per rollout; None = on for stairs only
}


def resolve(mode, options=None):
    """The validated mode and full option set."""
    if mode not in MODES:
        raise ValueError(f'Unknown credit_mode {mode!r}; expected one of {MODES}')
    unknown = set(options or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown credit options {sorted(unknown)}')
    resolved = {**DEFAULTS, **(options or {})}
    if resolved['segment_mean_loss'] is None:
        resolved['segment_mean_loss'] = mode == 'stairs'
    if not (resolved['threshold'] >= 1 and resolved['clip'] > 0 and resolved['floor_speedup'] > 0
            and 0 <= resolved['gamma'] <= 1):
        raise ValueError(f'Invalid credit options {resolved}')
    return mode, resolved


def _correct(report):
    return bool(report.get('correct')) and report.get('eligible', True)


def _reference_ms(score):
    reference = score.get('reference_ms')
    if reference is None and score.get('task_id') in CALIBRATION:
        reference = CALIBRATION[score['task_id']][0]
    if not (isinstance(reference, (int, float)) and math.isfinite(reference) and reference > 0):
        raise ValueError('Credit assignment needs the task reference latency')
    return reference


def _latency(meta, candidate):
    """A candidate's latency in the reward's own terms: the median of a complete three-fold recheck of
    its bytes when this episode has one (the final grade or the acquisition's recheck), otherwise the
    single evaluate's latency."""
    digest = candidate['sha256']
    score = meta.get('tirx_performance_score') or {}
    if score.get('sha256') == digest and score.get('median_latency_ms') and (score.get('reward') or -1) > 0:
        return float(score['median_latency_ms'])
    for record in meta.get('tirx_rechecks', []):
        checked = ((record.get('report') or {}).get('performance_score') or {})
        if (record.get('sha256') == digest and checked.get('median_latency_ms')
                and (checked.get('reward') or -1) > 0):
            return float(checked['median_latency_ms'])
    return float(candidate['report']['latency_ms'])


def plan(meta, mode, options):
    """The episode's logical segments: their cuts and rewards.

    Returns {'cuts': [(context, offset), ...] in episode order, 'segments': [{'phase', 'reward'}, ...]
    (len(cuts) + 1 of them; the acquisition reward is None: it is the episode reward), 'summary'}.
    """
    score = meta['tirx_performance_score']
    candidates = meta.get('tirx_candidates', [])
    first = next((c for c in candidates if _correct(c['report'])), None)
    summary = {'first_correct': first is not None, 'first_speedup': None, 'incumbent_speedup': None,
               'best_speedup': None, 'improvement': 0., 'stairs': 0}
    if first is None:
        return {'cuts': [], 'segments': [{'phase': 'acquisition', 'reward': None}], 'summary': summary}
    reference = _reference_ms(score)
    first_latency = _latency(meta, first)
    # Anti-sandbagging: a first kernel slower than the floor is credited from the floor.
    incumbent = min(first_latency, reference / options['floor_speedup'])
    summary.update(first_speedup=reference / first_latency, incumbent_speedup=reference / incumbent)
    cuts = [(first['costs']['context_segment'], first['response_end'])]
    graded = score.get('reward') is not None and score['reward'] > 0 and score.get('median_latency_ms')
    improvements = []
    if graded:
        best_latency = float(score['median_latency_ms'])
        summary['best_speedup'] = reference / best_latency
        if mode == 'two_phase':
            ratio = incumbent / best_latency
            improvements = [min(math.log(ratio), options['clip']) if ratio > options['threshold'] else 0.]
        else:
            stair, total = incumbent, 0.
            for candidate in candidates[candidates.index(first) + 1:]:
                if not _correct(candidate['report']):
                    continue
                latency = _latency(meta, candidate)
                if stair / latency <= options['threshold']:
                    continue
                stair = latency
                cumulative = min(math.log(incumbent / latency), options['clip'])
                improvements.append(cumulative - total)
                total = cumulative
                cuts.append((candidate['costs']['context_segment'], candidate['response_end']))
            summary['stairs'] = len(improvements)
            improvements.append(0.)  # after the last stair, nothing more was produced
    else:
        improvements = [0.]  # no verified final grade: nothing after the first kernel counts
    if mode == 'two_phase' and len(improvements) != 1:
        raise AssertionError('two_phase has exactly one optimization segment')
    summary['improvement'] = sum(improvements)
    gamma = options['gamma'] if mode == 'stairs' else 1.
    rewards = [sum(gamma ** (k - j) * improvements[k] for k in range(j, len(improvements)))
               for j in range(len(improvements))]
    segments = [{'phase': 'acquisition', 'reward': None}]
    segments += [{'phase': 'optimization', 'reward': r} for r in rewards]
    return {'cuts': cuts, 'segments': segments, 'summary': summary}


def pieces(contexts, cuts):
    """Split contexts at the cuts. Yields (context number, start, end, logical segment) over each
    context's response offsets, in episode order; together they cover every response position once."""
    cuts = [tuple(c) for c in cuts]
    if cuts != sorted(cuts):
        raise ValueError('Credit cuts are out of episode order')
    if any(not (0 <= c < len(contexts)) or not 0 <= o <= contexts[c]['response_length'] for c, o in cuts):
        raise ValueError('A credit cut lies outside its context')
    for number, context in enumerate(contexts):
        length = context['response_length']
        inside = [o for c, o in cuts if c == number]
        before = sum(1 for c, _ in cuts if c < number)
        bounds = sorted({0, length, *inside})
        for start, end in zip(bounds, bounds[1:]):
            # A cut at offset o starts the next segment at o (two cuts at one offset leave an
            # empty segment between them).
            yield number, start, end, before + sum(1 for o in inside if o <= start)


def loss_scales(masks_by_segment):
    """Per-segment advantage scales that make slime's per-rollout token mean (each token weighted
    1/M_r) average the loss per segment and then per rollout: M_r / (n_r * M_rj). Exact for the
    clipped policy loss, which is linear in a positive advantage scale (kl and entropy terms are 0)."""
    total = sum(masks_by_segment.values())
    trained = {s: m for s, m in masks_by_segment.items() if m}
    return {s: total / (len(trained) * m) for s, m in trained.items()}


def optimization_advantages(entries):
    """Leave-one-episode-out advantages for one group's optimization pool, without std division.

    entries: [(episode id, reward)], one per optimization segment. A segment's baseline is the mean
    reward of the other episodes' segments. With fewer than two episodes, every advantage is 0."""
    episodes = {e for e, _ in entries}
    if len(episodes) < 2:
        return [0.] * len(entries)
    result = []
    for episode, reward in entries:
        others = [r for e, r in entries if e != episode]
        result.append(reward - sum(others) / len(others))
    return result


def metrics(episodes):
    """Per-step credit metrics from each graded episode's tirx_credit record (one per episode)."""
    episodes = [e for e in episodes if e]
    if not episodes:
        return {}
    first = [e for e in episodes if e['summary']['first_correct']]
    optimized = [e for e in first if e['optimization_segments']]
    rewards = [r for e in optimized for r in e['optimization_rewards']]
    result = {
        'credit/episodes': len(episodes),
        'credit/acquisition_segments': sum(e['acquisition_segments'] for e in episodes),
        'credit/optimization_segments': sum(e['optimization_segments'] for e in episodes),
        'credit/first_correct_episodes': len(first),
        'credit/optimization_episodes': len(optimized),
        'credit/stairs': sum(e['summary']['stairs'] for e in episodes),
    }
    if first:
        result['credit/first_speedup_mean'] = sum(e['summary']['first_speedup'] for e in first) / len(first)
    if optimized:
        result['credit/optimization_improvement_rate'] = (
            sum(e['summary']['improvement'] > 0 for e in optimized) / len(optimized))
        result['credit/optimization_improvement_mean'] = (
            sum(e['summary']['improvement'] for e in optimized) / len(optimized))
    if rewards:
        result['credit/optimization_reward_mean'] = sum(rewards) / len(rewards)
    return result
