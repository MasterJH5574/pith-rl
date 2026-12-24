"""Versioned final scoring for the calibrated B200 judge. No training dependencies."""
import math
import json
from pathlib import Path
from statistics import median, pstdev, mean

# Part of every score, so scores of another rule are never normalized or compared with these: until v6 the
# latency was the median of three further requests (rechecks) of the winner; until v7 an episode without a
# correct kernel was -1 when any of its kernels failed; until v8 it was when its last one had, though another
# never got a verdict, which now leaves it ungraded (no_incumbent_score); until v8, too, a kernel whose own
# tensor map was refused at run time had no verdict (kcoral_evaluator.refused_tensor_map); until v9 every timed
# launch had the same buffers (gpu_timing.Copies).
VERSION = 'b200-log1p-evaluation-v10'
_SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
# The judge's physical B200 and the TIRx version it reports. Our sandbox image builds the kernels the
# judge loads, so its compiler (rl/release.json) must be the judge's exactly.
DEVICE = json.loads((_SETUP / 'machine.json').read_text())['evaluation_gpu_uuid']
COMPILER = json.loads((_SETUP / 'rl/release.json').read_text())['compiler']
# One common reference per task so variations in the Torch/Python reference
# timing cannot reverse two candidates' relative order. Calibration provenance:
# artifacts/tirx-b200/reward-validation-20261103/replay.json (legacy even SHA partition).
# rc0 calibration: artifacts/tirx-b200/rc0-20261110/calibration.json.
CALIBRATION = {
    'gemm_bf16_b200_open_nt_128_v4': (
        .038950555, 'b200_worker.py', '703cfcb2f09c1fc2473214c0b26041591eb03d14caa9dc53c8c70476d3e1f211',
        '3aa3c1f8bcd34b4635d99982752ae4ffd64e183b1c9d9c3917a93a76445154d3'),
    'attention_bf16_b200_causal_window_128_64_17_v1': (
        .07035040259361267, 'attention_worker.py', '51824c784c69ed229be2c075c728db15ecf82df0e64595a3c72996631b77c729',
        '6a8141ca8bc1554aa803582a881ddbeef322082bd21375a37fae0859d38a4bbb'),
    'gemm_bf16_b200_open_nt_128_rc0_v5': (
        0.03903743982315064, 'b200_worker.py', 'b8c78ab9028659fdf1c249c140505207558553e44d3c83e8309f3a74f420fc53',
        '8a22e9deb4bcf537038b090d7f494817df572697244c158773b64203273ed7ce'),
    'attention_bf16_b200_causal_window_128_64_17_rc0_v2': (
        0.07753599882125854, 'attention_worker.py', 'ae66a34e6021cb38b7cf9baaf7201b8e0b356362dc4e638228e6ad71bfebb5ee',
        'f9b22ceb28545d301e3f1757be86cfe89a339ddaf41f6420049957139fce6150'),
}
CALIBRATION.update({'gemm_bf16_b200_open_nt_128_rc2_v6': (0.03903743982315064, 'b200_worker.py', 'b8c78ab9028659fdf1c249c140505207558553e44d3c83e8309f3a74f420fc53', '8a22e9deb4bcf537038b090d7f494817df572697244c158773b64203273ed7ce'), 'attention_bf16_b200_causal_window_128_64_17_rc2_v3': (0.07753599882125854, 'attention_worker.py', 'ae66a34e6021cb38b7cf9baaf7201b8e0b356362dc4e638228e6ad71bfebb5ee', '6d77d39119cb62e5ac787c8f4e654ddfb395a9a9f37bf54c0b5f05a39d433b5d')})
# Stable migration retains fixed normalization constants; distinct source/task identities.
CALIBRATION.update({'gemm_bf16_b200_open_nt_128_stable_v7': (0.03903743982315064, 'b200_worker.py', 'b8c78ab9028659fdf1c249c140505207558553e44d3c83e8309f3a74f420fc53', '8a22e9deb4bcf537038b090d7f494817df572697244c158773b64203273ed7ce'), 'attention_bf16_b200_causal_window_128_64_17_stable_v4': (0.07753599882125854, 'attention_worker.py', 'ae66a34e6021cb38b7cf9baaf7201b8e0b356362dc4e638228e6ad71bfebb5ee', 'f9d5b64267b63d48f99925095d32c631da51ddd390e90ea092cef122d4902b17')})
# rc0 uses a separate, calibrated timing path; historical task IDs keep their pins.
RC0_TIMER_SHA256 = '7f0293ca8ced13f2a43309d0f0417573be3125974fdf01966a298e470fa5c69b'
HARNESS_CALIBRATION = json.loads((Path(__file__).resolve().parents[2] /
    'setup/tirx-b200/harness-calibration.json').read_text())
# Only measured entries under 'tasks' score; placeholders for new registry tasks live under
# 'pending' and are never read here (task_registry.calibration refuses them).
for task, calibration in HARNESS_CALIBRATION['tasks'].items():
    if not (isinstance(calibration['reference_ms'], (int, float)) and math.isfinite(calibration['reference_ms'])
            and calibration['reference_ms'] > 0):
        raise ValueError(f'{task}: harness calibration needs a measured positive reference_ms')
    CALIBRATION[task] = (calibration['reference_ms'], calibration['worker'],
                         calibration['worker_sha256'], calibration['reference_sha256'])

# The stored PyTorch time of each task, which the judge does not time in an evaluation. Shown to the model as
# torch_ms and never part of a reward. rl/baseline_times.py derives it.
BASELINE_TIMES = json.loads((_SETUP / 'baseline-times.json').read_text())['tasks']


def baseline_ms(report):
    """The reference's time for this report: its own, when its request timed one (calibration, and every
    evaluation before 2026-12-23), else its task's stored one; None for a task without one."""
    return report.get('baseline_ms') or BASELINE_TIMES.get(report.get('task_id'), {}).get('baseline_ms')


# Not here: cpu_check_memory_exceeded, the trusted CPU analysis out of its memory on these
# bytes. That is the checker's limit, not evidence against the kernel (a kernel that hit it
# was its group's fastest on the B200), so it is not graded either (training.exclusion_causes).
# Not here: cpu_check_budget_exceeded, the analysis over its time budget on these bytes.
# That time is the checker's own cost (trace-time unrolled loops the re-roll misses, then NumSim's
# frontend emit and rustc, super-linear in program size; the simulation itself takes seconds), not
# evidence against the kernel, so it is unknown like a single cpu_check_timeout: the candidate is
# not graded (training.exclusion_causes), until the checker no longer pays that cost.
# gpu_execution_error: a CUDA error the kernel causes while it runs (kcoral_evaluator.execution_kind), or its
# own tensor map refused by the encode call (refused_tensor_map).
# runtime_crash: the measure crashed by a signal while the candidate's code ran (remote_executor
# phase lines), e.g. its host code writing through a GPU pointer.
# kernel_timeout: the measure reached its CPU-time or wall limit while the candidate's kernel ran or
# was timed (its phase line), in two attempts (kcoral_evaluator.hang_phase); or a test launch ran past
# its launch deadline on a GPU that then passed its check (kcoral_evaluator.deadline_confirmed; an
# unconfirmed one, kernel_deadline, is not graded). The same limits reached
# during our own work (test cases, reference, copies, checks, Torch timing) or in an unknown phase
# stay gpu_worker_cpu_limit or gpu_timeout: not graded.
INVALID = {'source_contract', 'trace_error', 'compile_error', 'correctness',
           'gpu_runtime_error', 'gpu_execution_error', 'checker_findings', 'numerical_mismatch', 'runtime_crash',
           'kernel_timeout'}

def failure_credit(report):
    """None = unknown; withholding is different from a demonstrated failure."""
    return -1. if report.get('failure_kind') in INVALID else None

class UnverifiedEvaluation(ValueError):
    """A passing evaluation this calibration cannot verify as its own: a compiler, timer, device, task,
    source, reference or worker identity other than the pinned one, or an invalid timing. Ours to fix,
    never the candidate's: final_score leaves the episode ungraded."""


def pinned_backends(task, r):
    """The timer backends the calibration pins for this report: its requests timed the kernel and then the
    reference, with the same number of samples each; a report without a baseline timed the kernel alone."""
    pinned = HARNESS_CALIBRATION['tasks'][task]['timing_backends']
    return pinned if 'baseline_ms' in r else pinned[:len(pinned) // 2]


def score_evaluation(task, digest, r):
    """The score of a correct kernel from its own evaluation r, once r is verified as this calibration's.
    median_latency_ms is the evaluation's latency_ms, the median of its timed samples."""
    reference, worker, worker_hash, oracle = CALIBRATION[task]
    if task in HARNESS_CALIBRATION['tasks']:
        if (r.get('compiler_version') != COMPILER
                or r.get('timer_id') != HARNESS_CALIBRATION['timer_id']
                or any(r.get('trusted_source_hashes', {}).get(name) != pinned
                       for name, pinned in HARNESS_CALIBRATION['timing_sha256'].items())
                or r.get('timing_backends') != pinned_backends(task, r)):
            raise UnverifiedEvaluation('Unverified harness timing identity or backend')
    elif ('_rc0_' in task or '_rc2_' in task or '_stable_' in task) and (r.get('compiler_version') != ('0.1.0' if '_stable_' in task else '0.1.0rc2' if '_rc2_' in task else '0.1.0rc0')
            or r.get('timer_id') != 'cuda-event-batch-rc0-v1'
            or r.get('trusted_source_hashes', {}).get('gpu_timing.py') != RC0_TIMER_SHA256):
        raise UnverifiedEvaluation('Unverified compiler or timer identity')
    wrong = [name for name, ok in (
        ('sha256', r.get('sha256') == digest), ('device_uuid', r.get('device_uuid') == DEVICE),
        ('task_id', r.get('task_id') == task), ('reference_sha256', r.get('reference_sha256') == oracle),
        (f'{worker} sha256', r.get('trusted_source_hashes', {}).get(worker) == worker_hash),
        ('correct', r.get('correct')), ('eligible', r.get('eligible')),
        ('numerically_correct', r.get('numerically_correct')),
        ('service request', r.get('service_instance_id') and r.get('service_request_id'))) if not ok]
    if wrong:
        raise UnverifiedEvaluation('Unverified source, task, device, correctness or benchmark version: '
                                   + ', '.join(wrong))
    for field in ('latency_ms', *(('baseline_ms',) if 'baseline_ms' in r else ())):
        value = r.get(field)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise UnverifiedEvaluation('Invalid timing')
    t = r['latency_ms']
    return {'version':VERSION,'task_id':task,'sha256':digest,'median_latency_ms':t,
            'reference_ms':reference,'reward':math.log1p(reference/t),'failure_kind':None,
            'request':[r['service_instance_id'],r['service_request_id']]}


def final_score(task, digest, report):
    """The final report of the best kernel: its own correct evaluation in this episode with its
    performance_score, no new judge request. An uncalibrated task's report is unchanged (legacy scoring).
    An evaluation this calibration cannot verify is neither confirmed nor refuted, and ours, so its score has
    no reward and the episode is excluded (training.exclusion_causes), never scored on it nor -1."""
    if task not in CALIBRATION:
        return report
    try:
        score = score_evaluation(task, digest, report)
    except UnverifiedEvaluation as error:
        kind = 'unverified_evaluation'
        return {**report,'failure_kind':kind,'error':str(error),
                'performance_score':{'task_id':task,'version':VERSION,'reward':None,'failure_kind':kind,
                                     'error':str(error)}}
    return {**report,'performance_score':score}


# The terminal reward of a correct kernel (TIRX_RL_CONFIG 'reward_formula', 'reward_options').
# 'gate_log' (default): max(f, c + ln(ref / t)). From scratch, ref is the task's reference_ms (scratch_c, scratch_f).
# On a start-kernel variant (start_kernel.py), ref is the variant's recorded start latency (start_c, start_f),
# or the group's own timing of the start kernel when that is off the recorded one (start_grade.reward_reference):
# one constant for all twenty siblings, as reference_ms is, so timing noise of one measure cannot reorder
# them. 'log1p' (legacy, named explicitly): log1p(reference_ms / t), the score score_evaluation records.
# An incorrect kernel is -1 and an ungraded one is excluded under both; f > -1 keeps a correct kernel
# above an incorrect one. On a start-kernel variant, a correct kernel at most start_min_speedup faster
# than the start (ref / t <= 1 + start_min_speedup: unchanged, slower, or within timing noise) scores
# start_f (more than 2% faster earns ln(t_start / t), 5% before 2026-12-23: repeated timings of
# the 15 start kernels were within 0.9% of the recorded latency); 0 turns it off. An episode that ends
# without a verified kernel scores as the start kernel, unless kernel.py is gone (start_kernel_score). One in
# which no kernel beat the start and a candidate got no verdict is not graded (withhold_unjudged).
REWARD_FORMULAS = ('gate_log', 'log1p')
REWARD_DEFAULTS = {'scratch_c': 2., 'scratch_f': -.5, 'start_c': 0., 'start_f': 0., 'start_min_speedup': .02}


def resolve_reward(formula='gate_log', options=None):
    """The validated gate_log options (the default), or None for the legacy log1p reward."""
    if formula not in REWARD_FORMULAS:
        raise ValueError(f'Unknown reward_formula {formula!r}; expected one of {REWARD_FORMULAS}')
    if formula == 'log1p':
        if options:
            raise ValueError('reward_options apply only to reward_formula gate_log')
        return None
    unknown = set(options or {}) - set(REWARD_DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown reward options {sorted(unknown)}')
    resolved = {**REWARD_DEFAULTS, **(options or {})}
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
               for v in resolved.values()) or min(resolved['scratch_f'], resolved['start_f']) <= -1:
        raise ValueError(f'Invalid reward options {resolved}: finite numbers, f > -1')
    if resolved['start_min_speedup'] < 0:
        raise ValueError(f'Invalid reward options {resolved}: start_min_speedup >= 0')
    return {k: float(v) for k, v in resolved.items()}


def reward_terms(options, metadata):
    """The gate_log terms of one episode: its c, f and ref. metadata is the sample's."""
    task = metadata['task_id']
    start = metadata.get('tirx_start_kernel')
    if start is None:
        return {'formula': 'gate_log', 'c': options['scratch_c'], 'f': options['scratch_f'],
                'reference_ms': CALIBRATION[task][0], 'reference': 'task'}
    used = metadata.get('tirx_start_reference') or {'source': 'recorded', **start}
    reference = used['latency_ms']
    if (start.get('variant') != metadata.get('start_kernel') or not isinstance(reference, (int, float))
            or not math.isfinite(reference) or reference <= 0):
        raise ValueError('A start-kernel episode needs its variant and start latency')
    return {'formula': 'gate_log', 'c': options['start_c'], 'f': options['start_f'],
            'reference_ms': float(reference), 'reference': start['variant'],
            'min_speedup': options['start_min_speedup'],
            # In the terms, so that siblings graded with and without it never share a group.
            **({'start_correct': True} if (metadata.get('tirx_start_correct') or {}).get('enabled') else {}),
            **({'reference_source': 'fresh'} if used['source'] == 'fresh' else {})}


def gate_log(terms, latency):
    """max(f, c + ln(ref / t)); f when the terms set a min_speedup (start-kernel episodes) that ref / t
    does not exceed."""
    ratio = terms['reference_ms'] / latency
    if terms.get('min_speedup') and ratio <= 1 + terms['min_speedup']:
        return terms['f']
    return max(terms['f'], terms['c'] + math.log(ratio))


def apply_reward_formula(score, terms):
    """The terminal score under gate_log terms: a correct kernel's reward recomputed from its
    latency (the log1p one kept as log1p_reward), -1 kept; every graded score carries the terms
    (reward_formula), so a group can check its siblings share them. An ungraded score is unchanged."""
    if score.get('reward') is None:
        return score
    out = {**score, 'reward_formula': dict(terms)}
    if score['reward'] != -1.:
        out['log1p_reward'], out['reward'] = score['reward'], gate_log(terms, score['median_latency_ms'])
    return out


def group_advantages(outcomes, excluded=0):
    """One matched task/policy/budget group, supplied by caller; None withholds group.

    excluded: siblings left out as ungraded (training.excluded_episode). The outcomes are the other
    20 - excluded, and the group normalizes over them alone.

    Canonicalize identical sources first. At the declared 5% resolution, group
    nearby speeds using total bin width (no transitive chain of near-neighbors).
    This can separate borderline pairs in mixed groups, but never produces a
    reward gradient in an all-equivalent group. Raw latency remains available.

    Scores of the gate_log formula (reward_formula) value a bucket with gate_log on its terms,
    which all siblings must share. On a start-kernel variant only the sources past start_min_speedup are
    bucketed: the bar is narrower than a bucket, whose median would pay an unchanged kernel or nobody.
    """
    if excluded<0 or len(outcomes)+excluded!=20 or len(outcomes)<2:
        raise ValueError('Expected 20 siblings, graded or excluded')
    if len({(r['task_id'],r['version']) for r in outcomes})!=1 or outcomes[0]['version']!=VERSION:
        raise ValueError('Mixed task or reward version')
    if any(r['reward'] is None for r in outcomes):return None
    terms=outcomes[0].get('reward_formula')
    if any(r.get('reward_formula')!=terms for r in outcomes):
        raise ValueError('Mixed reward formula')
    sources={}
    for row in outcomes:
        if row['reward'] == -1.:continue
        t=row['median_latency_ms']
        if (not math.isfinite(t) or t<=0 or not math.isfinite(row['reward'])
                or (row['reward']<=0 if terms is None else row['reward']<terms['f'])):
            raise ValueError('Invalid verified score or latency')
        sources.setdefault(row['sha256'],[]).append(t)
    times=sorted((median(x),h) for h,x in sources.items())
    reference=CALIBRATION[outcomes[0]['task_id']][0]
    credits={}
    if terms is not None and terms.get('min_speedup'):
        # A start kernel not made faster than the bar earns f, also when it is within 5% of one that was.
        paid=[(t,h) for t,h in times if terms['reference_ms']/t>1+terms['min_speedup']]
        credits={h:terms['f'] for _,h in times}
        times=paid
    while times:
        first=times[0][0]
        end=next((i for i,(t,_) in enumerate(times) if t>first*1.05),len(times))
        bucket,times=times[:end],times[end:]
        value=(math.log1p(reference/median(t for t,_ in bucket)) if terms is None
               else gate_log(terms,median(t for t,_ in bucket)))
        credits.update({h:value for _,h in bucket})
    rewards=[-1. if r['reward']==-1. else credits[r['sha256']] for r in outcomes]
    mu,sigma=mean(rewards),pstdev(rewards)
    return [(r-mu)/(sigma+1e-6) for r in rewards]

def unjudged_candidates(candidates, start=None):
    """The candidates whose bytes no evaluation of the episode gave a verdict, for a failure of ours: any of them
    may be correct. start is the sha256 of a start kernel that counts as correct: what its own bytes earn is
    known, so they are not among them."""
    def judged(report):
        return failure_credit(report) is not None or bool(report.get('correct') and report.get('eligible', True))
    settled = {start} | {c['sha256'] for c in candidates if judged(c['report'])}
    return [c for c in candidates if c['sha256'] not in settled]


def unjudged_score(task, ids):
    """The score of an episode that is not graded because of these candidates."""
    return {'version': VERSION, 'task_id': task, 'reward': None, 'failure_kind': 'ungraded',
            'unjudged_candidates': ids}


def no_incumbent_score(task, candidates, final=None, start=None):
    """The score of an episode that verified no kernel: -1 only when that is certain.

    final is the sha256 of kernel.py at the episode's end. Not graded (reward None, 'ungraded') when the
    bytes of any candidate never got a verdict (unjudged_candidates; start as there), also when the last
    kernel certainly failed: the other one may have been correct. -1 when every candidate failed with a
    verdict or there was none, and without a final kernel (None: no usable file, or the untouched stub), a
    certain failure whatever was evaluated before: otherwise removing the file, or not evaluating, would be
    a way to avoid the -1. (core.py excludes the other case that is ours: our waits took the episode's time
    before it had a candidate, wait_cap_no_candidate.)
    """
    unjudged = unjudged_candidates(candidates, start) if final is not None else []
    if unjudged:
        return unjudged_score(task, [c.get('id') for c in unjudged])
    ungraded = sum(failure_credit(c['report']) is None for c in candidates)
    return {'version': VERSION, 'task_id': task, 'reward': -1., 'failure_kind': 'no_verified_kernel',
            **({'ungraded_candidates': ungraded} if ungraded else {})}


def start_kernel_score(score, digest, timing):
    """The score of a start-kernel episode that verified no kernel, when its start kernel counts as correct from
    the beginning (generate.py "start_kernel_correct"): the start kernel's, as if the episode had evaluated
    it in its first turn. score is no_incumbent_score's -1 (an ungraded one is not passed here), digest the start kernel's sha256 and timing start_grade.reward_reference's.

    The latency is the one the reward compares with (tirx_start_reference), so the speedup is exactly 1 and the
    episode earns start_f whatever start_min_speedup is; the judge is asked for nothing. failure_kind is
    still no_verified_kernel, so that a count of verified kernels does not include the episode, and
    start_kernel_unevaluated says where the latency is from: the group's timing of the start kernel when that is
    off the recorded one, else the recorded one."""
    latency, reference = timing['latency_ms'], CALIBRATION[score['task_id']][0]
    if score['reward'] != -1.:
        raise ValueError("Only a graded failure can take the start kernel's score")
    return {**score, 'sha256': digest, 'median_latency_ms': latency,
            'reference_ms': reference, 'reward': math.log1p(reference / latency),
            'start_kernel_unevaluated': {'latency_from': 'timing' if timing['source'] == 'fresh' else 'recorded'}}


def withhold_unjudged(score, terms, metadata, start):
    """The score of a start-kernel episode, not graded when its fastest verified kernel did not beat the
    start kernel (gate_log's bar, start_min_speedup) and some candidate is unjudged: that one might have. With
    a kernel that beat the start the episode is graded on it, as a scratch episode is, whatever else is
    unjudged. Only when the start kernel counts as correct (terms' start_correct). The candidates with a
    deferred verdict have it (deferred_report). start is the start kernel's sha256."""
    if (not terms.get('start_correct') or score.get('reward') is None or score['reward'] == -1.
            or terms['reference_ms'] / score['median_latency_ms'] > 1 + terms['min_speedup']):
        return score
    ids = [c['id'] for c in unjudged_candidates(
        [{**c, 'report': c.get('deferred_report', c['report'])} for c in metadata.get('tirx_candidates', [])], start)]
    if metadata.get('tirx_terminal_unjudged'):
        ids.append(None)  # the last kernel.py, which no sandbox was left to evaluate (core.finalize)
    return unjudged_score(score['task_id'], ids) if ids else score
