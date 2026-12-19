"""Versioned final scoring for the calibrated B200 judge. No training dependencies."""
import contextvars
import math
import json
from pathlib import Path
from statistics import median, pstdev, mean

VERSION = 'b200-log1p-median3-v6-bottom-lines'
_SETUP = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'


def judge_devices(machine):
    """(the judge's GPUs, reward GPU first; the reward GPU) of a machine.json.

    Each judge GPU has its own kcoral server, serving that GPU alone (evaluation_gpus: uuid and
    judge_url): a request cannot choose a GPU of a server that has several, so a recheck could not be
    kept on the reward GPU. In the order returned (reward GPU first, then as listed) server i listens
    on the reward server's port + i, and with_kcoral_tunnel.sh forwards local port + i to it.
    An evaluation may run on any listed GPU; rechecks and calibration only on the reward GPU, the one
    every reference_ms was timed on (harness-calibration.json reward_gpu_uuid).
    """
    from urllib.parse import urlsplit
    entries, reward = machine['evaluation_gpus'], machine['reward_gpu_uuid']
    if not isinstance(entries, list) or not entries or not all(
            isinstance(e, dict) and set(e) == {'uuid', 'judge_url'} for e in entries):
        raise ValueError(f'evaluation_gpus must list {{uuid, judge_url}} per judge GPU: {entries!r}')
    devices = [e['uuid'] for e in entries]
    if len(set(devices)) != len(devices) or not all(
            isinstance(d, str) and d and d == d.strip().lower() and not d.startswith('gpu-') for d in devices):
        raise ValueError(f'evaluation_gpus must list distinct GPU UUIDs as torch spells them: {devices!r}')
    if reward not in devices or machine.get('evaluation_gpu_uuid') != reward:
        raise ValueError('reward_gpu_uuid must be one of evaluation_gpus and equal evaluation_gpu_uuid')
    ordered = sorted(entries, key=lambda e: e['uuid'] != reward)  # stable: reward first, then as listed
    first = urlsplit(ordered[0]['judge_url'])
    for i, entry in enumerate(ordered):
        url = urlsplit(entry['judge_url'])
        if (url.scheme, url.hostname, url.path, url.port) != (first.scheme, first.hostname, '', first.port + i):
            raise ValueError('Judge server i (reward GPU first) must be at the reward server\'s host and '
                             f'port + i: {[e["judge_url"] for e in ordered]}')
    if ordered[0]['judge_url'] != machine.get('kcoral_url'):
        raise ValueError('The reward GPU\'s judge_url must be kcoral_url')
    return tuple(e['uuid'] for e in ordered), reward


def calibrated_on(record, name):
    """A calibration record's reward GPU (its reward_gpu_uuid), refused unless it is DEVICE: editing
    machine.json's reward GPU must come with a recalibration, never silently rescale rewards."""
    if record.get('reward_gpu_uuid') != DEVICE:
        raise ValueError(f'{name} was calibrated for reward GPU {record.get("reward_gpu_uuid")!r}, '
                         f'not machine.json reward_gpu_uuid {DEVICE!r}: recalibrate it')
    return DEVICE


# The judge's physical B200s and the TIRx version it reports. DEVICES: every GPU the judge may measure
# on, one kcoral server each, the reward GPU's first. DEVICE: the calibrated reward GPU (machine.json
# reward_gpu_uuid). Our sandbox image builds the kernels the judge loads, so its compiler
# (rl/release.json) must be the judge's exactly.
DEVICES, DEVICE = judge_devices(json.loads((_SETUP / 'machine.json').read_text()))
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
# Every reference here (the constants above included) scores rechecks on this reward GPU alone.
calibrated_on(HARNESS_CALIBRATION, 'harness-calibration.json')
# Only measured entries under 'tasks' score; placeholders for new registry tasks live under
# 'pending' and are never read here (task_registry.calibration refuses them).
for task, calibration in HARNESS_CALIBRATION['tasks'].items():
    if not (isinstance(calibration['reference_ms'], (int, float)) and math.isfinite(calibration['reference_ms'])
            and calibration['reference_ms'] > 0):
        raise ValueError(f'{task}: harness calibration needs a measured positive reference_ms')
    CALIBRATION[task] = (calibration['reference_ms'], calibration['worker'],
                         calibration['worker_sha256'], calibration['reference_sha256'])

# A recheck of an already-correct winner killed by the worker CPU-time limit, or discarded by
# the judge at its worker teardown, carries no numerical verdict. Repeat that slot; never retry
# on speed or verdict.
INFRA_RETRY = {'gpu_worker_cpu_limit', 'gpu_worker_killed', 'gpu_worker_teardown', 'gpu_worker_timeout'}
INFRA_RETRY_LIMIT = 2
# A recheck slot whose measure ran out of its wall budget (gpu_timeout) is repeated once. Only a
# winner that already passed on the GPU is rechecked, and the same bytes' measures vary by up to
# 8.5x on the shared judge host (139 kernels, 2026-12-11/12), so one timeout does not establish a
# hang; one repeat costs at most another measure budget (120 s) of the lease. A second timeout
# leaves the slot without a verdict, and the reward still needs three measured correct checks.
RECHECK_TIMEOUT_RETRIES = 1
# True while final_evaluation repeats a recheck slot: the judge client puts that request at the front
# of its queue as a retry (kcoral_evaluator.queue_key).
RECHECK_RETRY = contextvars.ContextVar('recheck_retry', default=False)
# True while final_evaluation measures a recheck (and while a calibration measures): the judge client
# sends that request to the reward GPU's server only (kcoral_evaluator.judge_slot).
REWARD_MEASURE = contextvars.ContextVar('reward_measure', default=False)

# Not here: cpu_check_memory_exceeded, the trusted CPU analysis out of its memory twice on the
# same bytes. That is the checker's limit, not evidence against the kernel (a kernel that hit it
# was its group's fastest on the B200), so it is not graded either (training.exclusion_causes).
# Not here: cpu_check_budget_exceeded, the analysis over its time budget on these bytes.
# That time is the checker's own cost (trace-time unrolled loops the re-roll misses, then NumSim's
# frontend emit and rustc, super-linear in program size; the simulation itself takes seconds), not
# evidence against the kernel, so it is unknown like a single cpu_check_timeout: the candidate is
# not graded (training.exclusion_causes), until the checker no longer pays that cost.
# gpu_execution_error: a CUDA error the kernel causes while it runs (kcoral_evaluator.execution_kind).
# runtime_crash: the measure crashed by a signal while the candidate's code ran (remote_executor
# phase lines), e.g. its host code writing through a GPU pointer.
# kernel_timeout: the measure reached its CPU-time or wall limit while the candidate's kernel ran or
# was timed (its phase line), in two attempts (kcoral_evaluator.hang_phase). The same limits reached
# during our own work (test cases, reference, copies, checks, Torch timing) or in an unknown phase
# stay gpu_worker_cpu_limit or gpu_timeout: not graded.
INVALID = {'source_contract', 'trace_error', 'compile_error', 'correctness',
           'gpu_runtime_error', 'gpu_execution_error', 'checker_findings', 'numerical_mismatch', 'runtime_crash',
           'kernel_timeout'}

def failure_credit(report):
    """None = unknown; withholding is different from a demonstrated failure."""
    return -1. if report.get('failure_kind') in INVALID else None

class UnverifiedRecheck(ValueError):
    """Three passing checks this calibration cannot verify as its own: a compiler, timer, device,
    task, source, reference or worker identity other than the pinned one, dependent requests or an
    invalid timing. Ours to fix, never the candidate's: final_evaluation leaves the episode ungraded."""


def score_rechecks(task, digest, reports):
    reference, worker, worker_hash, oracle = CALIBRATION[task]
    if len(reports) != 3: raise ValueError('Need three fresh checks of the same winner')
    latencies, requests = [], set()
    for r in reports:
        if task in HARNESS_CALIBRATION['tasks']:
            if (r.get('compiler_version') != COMPILER
                    or r.get('timer_id') != HARNESS_CALIBRATION['timer_id']
                    or any(r.get('trusted_source_hashes', {}).get(name) != digest
                           for name, digest in HARNESS_CALIBRATION['timing_sha256'].items())
                    or r.get('timing_backends') != HARNESS_CALIBRATION['tasks'][task]['timing_backends']):
                raise UnverifiedRecheck('Unverified harness timing identity or backend')
        elif ('_rc0_' in task or '_rc2_' in task or '_stable_' in task) and (r.get('compiler_version') != ('0.1.0' if '_stable_' in task else '0.1.0rc2' if '_rc2_' in task else '0.1.0rc0')
                or r.get('timer_id') != 'cuda-event-batch-rc0-v1'
                or r.get('trusted_source_hashes', {}).get('gpu_timing.py') != RC0_TIMER_SHA256):
            raise UnverifiedRecheck('Unverified compiler or timer identity')
        wrong = [name for name, ok in (
            ('sha256', r.get('sha256') == digest), ('device_uuid', r.get('device_uuid') == DEVICE),
            ('task_id', r.get('task_id') == task), ('reference_sha256', r.get('reference_sha256') == oracle),
            (f'{worker} sha256', r.get('trusted_source_hashes', {}).get(worker) == worker_hash),
            ('correct', r.get('correct')), ('eligible', r.get('eligible')),
            ('numerically_correct', r.get('numerically_correct'))) if not ok]
        if wrong:
            raise UnverifiedRecheck('Unverified source, task, device, correctness or benchmark version: '
                                    + ', '.join(wrong))
        req=(r['service_instance_id'],r['service_request_id'])
        if not all(req) or req in requests: raise UnverifiedRecheck('Checks must be independent requests')
        requests.add(req)
        for field in ('latency_ms','baseline_ms'):
            if not math.isfinite(r[field]) or r[field]<=0: raise UnverifiedRecheck('Invalid timing')
        latencies.append(r['latency_ms'])
    t=median(latencies)
    lo,mid,hi=sorted(latencies)
    stable=min(mid/lo,hi/mid)<=1.05
    return {'version':VERSION,'task_id':task,'sha256':digest,'median_latency_ms':t,
            'reference_ms':reference,'latencies_ms':latencies,'reward':math.log1p(reference/t),
            'failure_kind':None, 'timing_consistent_within_5_percent':stable,
            'timing_warning':None if stable else 'variable_timing',
            'timing_range_ms':[lo,hi], 'timing_spread_relative':(hi-lo)/t,
            'requests':[list(x) for x in sorted(requests)],
            'device_uuids':[r['device_uuid'] for r in reports]}

# The terminal reward of a correct kernel (TIRX_RL_CONFIG 'reward_formula', 'reward_options').
# 'gate_log' (default): max(f, c + ln(ref / t)). From scratch, ref is the task's reference_ms (scratch_c, scratch_f).
# On a start-kernel variant (start_kernel.py), ref is the variant's recorded start latency (start_c, start_f):
# one constant for all twenty siblings, as reference_ms is, so timing noise of one measure cannot reorder
# them. 'log1p' (legacy, named explicitly): log1p(reference_ms / t), the score score_rechecks records.
# An incorrect kernel is -1 and an ungraded one is excluded under both; f > -1 keeps a correct kernel
# above an incorrect one. On a start-kernel variant, a correct kernel at most start_min_speedup faster
# than the start (ref / t <= 1 + start_min_speedup: unchanged, slower, or within timing noise) scores
# start_f (user decision 2026-12-15: more than 5% faster earns ln(t_start / t)); 0 turns it off.
REWARD_FORMULAS = ('gate_log', 'log1p')
REWARD_DEFAULTS = {'scratch_c': 2., 'scratch_f': -.5, 'start_c': 0., 'start_f': 0., 'start_min_speedup': .05}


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
    reference = start['latency_ms']
    if (start.get('variant') != metadata.get('start_kernel') or not isinstance(reference, (int, float))
            or not math.isfinite(reference) or reference <= 0):
        raise ValueError('A start-kernel episode needs its variant and recorded start latency')
    return {'formula': 'gate_log', 'c': options['start_c'], 'f': options['start_f'],
            'reference_ms': float(reference), 'reference': start['variant'],
            'min_speedup': options['start_min_speedup']}


def gate_log(terms, latency):
    """max(f, c + ln(ref / t)); f when the terms set a min_speedup (start-kernel episodes) that ref / t
    does not exceed."""
    ratio = terms['reference_ms'] / latency
    if terms.get('min_speedup') and ratio <= 1 + terms['min_speedup']:
        return terms['f']
    return max(terms['f'], terms['c'] + math.log(ratio))


def apply_reward_formula(score, terms):
    """The terminal score under gate_log terms: a correct kernel's reward recomputed from its median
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
    which all siblings must share.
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

def calibration_identity(task):
    """Everything score_rechecks pins for one task: two triples with the same identity are comparable."""
    from hashlib import sha256
    harness = HARNESS_CALIBRATION['tasks'].get(task)
    pins = [VERSION, task, list(CALIBRATION[task]), RC0_TIMER_SHA256, harness,
            HARNESS_CALIBRATION['timer_id'] if harness else None,
            HARNESS_CALIBRATION['timing_sha256'] if harness else None]
    return sha256(json.dumps(pins, sort_keys=True).encode()).hexdigest()


def recheck_record(task, digest, report, origin):
    """One episode's final evaluation, kept so a later one of the same bytes can reuse it."""
    from copy import deepcopy
    return {'origin': deepcopy(origin), 'task_id': task, 'sha256': digest,
            'calibration': calibration_identity(task) if task in CALIBRATION else None,
            'report': deepcopy(report)}


def reusable_recheck(record, task, digest):
    """True only for a complete, valid triple of these exact bytes under this task and calibration.

    A failed, unknown (infrastructure) or incomplete earlier evaluation is never reused.
    The score must be exactly what score_rechecks returns for its three latencies, and its checks
    must have run on the reward GPU (DEVICE): every one of its device_uuids, or, for a record
    from before they were kept, the last check's device_uuid, the scorer having required all three to match.
    """
    if (task not in CALIBRATION or record.get('task_id') != task or record.get('sha256') != digest
            or record.get('calibration') != calibration_identity(task)):
        return False
    report = record.get('report') or {}
    score = report.get('performance_score') or {}
    devices = score['device_uuids'] if 'device_uuids' in score else [report.get('device_uuid')] * 3
    if not isinstance(devices, list) or len(devices) != 3 or any(d != DEVICE for d in devices):
        return False
    latencies, requests = score.get('latencies_ms'), score.get('requests')
    if (not report.get('correct') or not report.get('eligible') or report.get('sha256') != digest
            or score.get('version') != VERSION or score.get('task_id') != task
            or score.get('sha256') != digest or score.get('failure_kind') is not None
            or score.get('rechecks_reused_from') is not None
            or not isinstance(latencies, list) or len(latencies) != 3
            or not isinstance(requests, list) or len(requests) != 3
            or not all(isinstance(r, list) and len(r) == 2 and all(r) for r in requests)
            or len({tuple(r) for r in requests}) != 3
            or not all(isinstance(t, (int, float)) and math.isfinite(t) and t > 0 for t in latencies)):
        return False
    lo, mid, hi = sorted(latencies)
    reference = CALIBRATION[task][0]
    stable = min(mid/lo, hi/mid) <= 1.05
    return (score.get('reference_ms') == reference and score.get('median_latency_ms') == mid
            and score.get('reward') == math.log1p(reference/mid)
            and score.get('timing_consistent_within_5_percent') == stable
            and score.get('timing_range_ms') == [lo, hi])


async def final_evaluation(evaluate, source, metadata, earlier=(), deferral=None):
    """Re-evaluate the immutable incumbent; leave uncalibrated tasks on legacy scoring.

    ``earlier``: this episode's previous final evaluations (recheck_record). When one of them
    is a complete, valid triple of the same bytes under the same task and calibration, its
    three independent requests are the recheck: no new request is sent, the score is the
    same, and ``rechecks_reused_from`` names where it came from.

    ``deferral`` (deferred_remeasure.Deferral): a slot still without a verdict for one of our reasons
    after its quick retries is measured again later, with backoff, within the episode's horizon.
    """
    from copy import deepcopy
    from hashlib import sha256
    task=metadata.get('task_id')
    digest=sha256(source.encode()).hexdigest()
    for record in earlier:
        if reusable_recheck(record, task, digest):
            report=deepcopy(record['report'])
            report['performance_score']={**report['performance_score'],
                'rechecks_reused_from':{**deepcopy(record['origin']),
                                        'requests':deepcopy(report['performance_score']['requests'])}}
            return report
    reports,retried=[],[]

    def off_reward_device(report):
        # A report measured on another listed judge GPU (DEVICES) than the calibrated one: the judge
        # client sends rechecks to the reward GPU's server and refuses a measure from another GPU there,
        # so this is a safety net. Reports without a device reached no GPU measure (a build verdict, a
        # timeout) and stand as they are; an unlisted device is refused by score_rechecks as before.
        return task in CALIBRATION and report.get('device_uuid') in DEVICES and report['device_uuid'] != DEVICE

    async def measure(retry):
        """One check of this slot, sent to the reward GPU (REWARD_MEASURE). A check measured anywhere
        else is set aside: its judge time is left out of the model's clock (episode_clock)."""
        from . import episode_clock
        clock=episode_clock.CLOCK.get()
        mark=clock.mark() if clock is not None else None
        token,reward=RECHECK_RETRY.set(retry),REWARD_MEASURE.set(True)
        try:
            report=await evaluate(source,deepcopy(metadata))
        finally:
            RECHECK_RETRY.reset(token)
            REWARD_MEASURE.reset(reward)
        if off_reward_device(report) and clock is not None:
            clock.exclude_since('judge_set_aside',mark)
        return report

    for _ in range(3 if task in CALIBRATION else 1):
        timeouts=0
        for attempt in range(INFRA_RETRY_LIMIT+1):
            report=await measure(attempt>0)
            if task not in CALIBRATION:return report
            if off_reward_device(report):
                break
            kind=report.get('failure_kind')
            # Proven bytes were already repeated until a verdict or the episode's proven allowance
            # ran out (kcoral_evaluator.PROVEN_K); this slot does not repeat them again.
            repeat=('proven_budget' not in report
                    and (kind in INFRA_RETRY or (kind=='gpu_timeout' and timeouts<RECHECK_TIMEOUT_RETRIES)))
            if not repeat or report.get('numerically_correct') is not None or attempt==INFRA_RETRY_LIMIT:
                break
            timeouts+=kind=='gpu_timeout'
            retried.append({'slot':len(reports),'failure_kind':report['failure_kind'],
                            'exit_code':report.get('exit_code')})
        if (deferral is not None and not off_reward_device(report)
                and not (report.get('correct') and report.get('eligible'))):
            from .deferred_remeasure import deferrable
            if deferrable(report):
                async def again():
                    began=deferral.clock()
                    later=await measure(True)  # a repeat of this slot: the front of our client queue
                    if off_reward_device(later):  # set aside: it uses none of the deferral's horizon
                        deferral.refund(deferral.clock()-began)
                    return later
                later=await deferral.repeat(again,f'recheck slot {len(reports)}')
                if later is not None:
                    retried.append({'slot':len(reports),'failure_kind':report['failure_kind'],
                                    'exit_code':report.get('exit_code'),'deferred':True})
                    report=later
        if off_reward_device(report):
            # Measured off the reward GPU: neither a verdict nor a time this calibration can use, and
            # ours, so the episode is excluded like any unverified recheck.
            kind='unverified_recheck'
            error=f"Recheck slot {len(reports)} ran on {report['device_uuid']}, not the reward GPU {DEVICE}"
            return {**report,'failure_kind':kind,'error':error,
                    'performance_score':{'task_id':task,'version':VERSION,'reward':None,'failure_kind':kind,
                                         'error':error,'infrastructure_retries':retried}}
        if not (report.get('correct') and report.get('eligible')):
            report={**report,'performance_score':{'task_id':task,'version':VERSION,
                    'reward':failure_credit(report),'failure_kind':report.get('failure_kind'),
                    'infrastructure_retries':retried}}
            return report
        reports.append(report)
    try:
        score=score_rechecks(task,digest,reports)
    except UnverifiedRecheck as error:
        # The judge passed the winner three times, but not as the identity this calibration pins
        # (a stale pin, another GPU or harness): neither confirmed nor refuted, and ours, so the
        # episode is excluded (training.exclusion_causes), never scored on these checks nor -1.
        kind='unverified_recheck'
        return {**report,'failure_kind':kind,'error':str(error),
                'performance_score':{'task_id':task,'version':VERSION,'reward':None,'failure_kind':kind,
                                     'error':str(error),'infrastructure_retries':retried}}
    return {**report,'performance_score':{**score,'infrastructure_retries':retried}}


def no_incumbent_score(task, candidates):
    """The score of an episode that verified no kernel.

    -1 when at least one candidate failed with a verdict (failure_credit -1), whatever the others
    reached: one candidate without a verdict does not void the episode. Not graded (reward None,
    'ungraded') only when there are candidates and none reached a verdict. An episode without any
    candidate is -1: the model never evaluated a kernel, and excluding it would make not
    evaluating a way to avoid the -1. (core.py excludes the one case that is ours: our waits took
    the episode's time before it had a candidate, wait_cap_no_candidate.)
    """
    ungraded = sum(failure_credit(c['report']) is None for c in candidates)
    excluded = bool(candidates) and ungraded == len(candidates)
    score = {'version':VERSION, 'task_id':task, 'reward':None if excluded else -1.,
             'failure_kind':'ungraded' if excluded else 'no_verified_kernel'}
    if ungraded and not excluded:
        score['ungraded_candidates'] = ungraded
    return score
