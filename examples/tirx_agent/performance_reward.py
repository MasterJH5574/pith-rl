"""Versioned final scoring for the calibrated B200 judge. No training dependencies."""
import math
import json
from pathlib import Path
from statistics import median, pstdev, mean

VERSION = 'b200-log1p-median3-v5-cpu-budget'
DEVICE = 'aff76307-71d5-37df-fd90-83fe611b5e73'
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

# Where the judge times the trusted reference kernel as its baseline in every passing request
# (GEMM: 'trusted TIRx native_reference.py'), that time is what reference_ms calibrated. When it
# moves from its calibration, the judge's timings are not comparable with reference_ms and must not
# be scored or shown (kcoral_evaluator.JUDGE_BASELINE_DRIFT). Rollouts refuse past 10%; calibration
# past 3%, the limit validate_lease_split.py holds two timing paths' baselines to. A Torch baseline
# is never guarded: its own jitter (tens of percent on small tasks) says nothing about the judge,
# and refusing on it would drop correct samples.
BASELINE_DRIFT_ROLLOUT = 0.10
BASELINE_DRIFT_CALIBRATION = 0.03


def trusted_baseline(report):
    """Whether this report's timed baseline is the trusted reference kernel, not Torch."""
    return str(report.get('baseline', '')).startswith('trusted')


def expected_baseline_ms(task, report):
    """The calibrated time of this report's baseline: reference_ms where the timed baseline is the
    trusted reference kernel itself; None otherwise (a Torch baseline, an uncalibrated task)."""
    if task in CALIBRATION and trusted_baseline(report):
        return CALIBRATION[task][0]
    return None


def calibration_spread(reports):
    """The largest relative distance of a calibration request's trusted reference timing
    (baseline_ms) from their median; None when the baseline is not the trusted reference kernel,
    whose spread calibration does not check. Past BASELINE_DRIFT_CALIBRATION calibration refuses."""
    if not reports or not all(trusted_baseline(r) for r in reports):
        return None
    middle = median(r['baseline_ms'] for r in reports)
    return max(abs(r['baseline_ms'] / middle - 1) for r in reports)


def baseline_drift(task, report, limit):
    """{baseline_ms, expected_ms, relative, limit, exceeded} for a passing report with a timed
    baseline and a pinned expectation (expected_baseline_ms); None otherwise."""
    measured = report.get('baseline_ms')
    if not report.get('correct') or not isinstance(measured, (int, float)) or isinstance(measured, bool):
        return None
    expected = expected_baseline_ms(task, report)
    if expected is None:
        return None
    relative = measured / expected - 1 if math.isfinite(measured) and measured > 0 else math.inf
    return {'baseline_ms': measured, 'expected_ms': expected, 'relative': relative, 'limit': limit,
            'exceeded': not abs(relative) <= limit}


# A recheck of an already-correct winner killed by the worker CPU-time limit
# carries no numerical verdict. Repeat that slot; never retry on speed or verdict.
INFRA_RETRY = {'gpu_worker_cpu_limit', 'gpu_worker_killed'}
INFRA_RETRY_LIMIT = 2

# Not here: cpu_check_memory_exceeded, the trusted CPU analysis out of its memory twice on the
# same bytes. That is the checker's limit, not evidence against the kernel (a kernel that hit it
# was its group's fastest on the B200), so it is not graded either (training.exclusion_causes).
# Not here: cpu_check_budget_exceeded, the analysis over its time budget on these bytes.
# That time is the checker's own cost (trace-time unrolled loops the re-roll misses, then NumSim's
# frontend emit and rustc, super-linear in program size; the simulation itself takes seconds), not
# evidence against the kernel, so it is unknown like a single cpu_check_timeout: the candidate is
# not graded (training.exclusion_causes), until the checker no longer pays that cost.
# gpu_execution_error: a CUDA error the kernel causes while it runs (kcoral_evaluator.execution_kind).
INVALID = {'source_contract', 'trace_error', 'compile_error', 'correctness',
           'gpu_runtime_error', 'gpu_execution_error', 'checker_findings', 'numerical_mismatch'}

def failure_credit(report):
    """None = unknown; withholding is different from a demonstrated failure."""
    return -1. if report.get('failure_kind') in INVALID else None

def score_rechecks(task, digest, reports):
    reference, worker, worker_hash, oracle = CALIBRATION[task]
    if len(reports) != 3: raise ValueError('Need three fresh checks of the same winner')
    latencies, requests = [], set()
    for r in reports:
        if task in HARNESS_CALIBRATION['tasks']:
            if (r.get('compiler_version') != '0.1.0'
                    or r.get('timer_id') != HARNESS_CALIBRATION['timer_id']
                    or any(r.get('trusted_source_hashes', {}).get(name) != digest
                           for name, digest in HARNESS_CALIBRATION['timing_sha256'].items())
                    or r.get('timing_backends') != HARNESS_CALIBRATION['tasks'][task]['timing_backends']):
                raise ValueError('Unverified harness timing identity or backend')
        elif ('_rc0_' in task or '_rc2_' in task or '_stable_' in task) and (r.get('compiler_version') != ('0.1.0' if '_stable_' in task else '0.1.0rc2' if '_rc2_' in task else '0.1.0rc0')
                or r.get('timer_id') != 'cuda-event-batch-rc0-v1'
                or r.get('trusted_source_hashes', {}).get('gpu_timing.py') != RC0_TIMER_SHA256):
            raise ValueError('Unverified compiler or timer identity')
        if (r.get('sha256') != digest or r.get('device_uuid') != DEVICE or
                r.get('task_id') != task or r.get('reference_sha256') != oracle or
                r.get('trusted_source_hashes', {}).get(worker) != worker_hash or
                not r.get('correct') or not r.get('eligible') or not r.get('numerically_correct')):
            raise ValueError('Unverified source, task, device, correctness or benchmark version')
        req=(r['service_instance_id'],r['service_request_id'])
        if not all(req) or req in requests: raise ValueError('Checks must be independent requests')
        requests.add(req)
        for field in ('latency_ms','baseline_ms'):
            if not math.isfinite(r[field]) or r[field]<=0: raise ValueError('Invalid timing')
        latencies.append(r['latency_ms'])
    t=median(latencies)
    lo,mid,hi=sorted(latencies)
    stable=min(mid/lo,hi/mid)<=1.05
    return {'version':VERSION,'task_id':task,'sha256':digest,'median_latency_ms':t,
            'reference_ms':reference,'latencies_ms':latencies,'reward':math.log1p(reference/t),
            'failure_kind':None, 'timing_consistent_within_5_percent':stable,
            'timing_warning':None if stable else 'variable_timing',
            'timing_range_ms':[lo,hi], 'timing_spread_relative':(hi-lo)/t,
            'requests':[list(x) for x in sorted(requests)]}

def group_advantages(outcomes, excluded=0):
    """One matched task/policy/budget group, supplied by caller; None withholds group.

    excluded: siblings left out as ungraded (training.excluded_episode). The outcomes are the other
    20 - excluded, and the group normalizes over them alone.

    Canonicalize identical sources first. At the declared 5% resolution, group
    nearby speeds using total bin width (no transitive chain of near-neighbors).
    This can separate borderline pairs in mixed groups, but never produces a
    reward gradient in an all-equivalent group. Raw latency remains available.
    """
    if excluded<0 or len(outcomes)+excluded!=20 or len(outcomes)<2:
        raise ValueError('Expected 20 siblings, graded or excluded')
    if len({(r['task_id'],r['version']) for r in outcomes})!=1 or outcomes[0]['version']!=VERSION:
        raise ValueError('Mixed task or reward version')
    if any(r['reward'] is None for r in outcomes):return None
    sources={}
    for row in outcomes:
        if row['reward'] == -1.:continue
        t=row['median_latency_ms']
        if not math.isfinite(t) or t<=0 or not math.isfinite(row['reward']) or row['reward']<=0:
            raise ValueError('Invalid verified score or latency')
        sources.setdefault(row['sha256'],[]).append(t)
    times=sorted((median(x),h) for h,x in sources.items())
    reference=CALIBRATION[outcomes[0]['task_id']][0]
    credits={}
    while times:
        first=times[0][0]
        end=next((i for i,(t,_) in enumerate(times) if t>first*1.05),len(times))
        bucket,times=times[:end],times[end:]
        value=math.log1p(reference/median(t for t,_ in bucket))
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
    The score must be exactly what score_rechecks returns for its three latencies.
    """
    if (task not in CALIBRATION or record.get('task_id') != task or record.get('sha256') != digest
            or record.get('calibration') != calibration_identity(task)):
        return False
    report = record.get('report') or {}
    score = report.get('performance_score') or {}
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


async def final_evaluation(evaluate, source, metadata, earlier=()):
    """Re-evaluate the immutable incumbent; leave uncalibrated tasks on legacy scoring.

    ``earlier``: this episode's previous final evaluations (recheck_record). When one of them
    is a complete, valid triple of the same bytes under the same task and calibration, its
    three independent requests are the recheck: no new request is sent, the score is the
    same, and ``rechecks_reused_from`` names where it came from.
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
    for _ in range(3 if task in CALIBRATION else 1):
        for attempt in range(INFRA_RETRY_LIMIT+1):
            report=await evaluate(source,deepcopy(metadata))
            if task not in CALIBRATION:return report
            if (report.get('failure_kind') not in INFRA_RETRY or report.get('numerically_correct') is not None
                    or attempt==INFRA_RETRY_LIMIT):
                break
            retried.append({'slot':len(reports),'failure_kind':report['failure_kind'],
                            'exit_code':report.get('exit_code')})
        if not (report.get('correct') and report.get('eligible')):
            report={**report,'performance_score':{'task_id':task,'version':VERSION,
                    'reward':failure_credit(report),'failure_kind':report.get('failure_kind'),
                    'infrastructure_retries':retried}}
            return report
        reports.append(report)
    score=score_rechecks(task,digest,reports)
    return {**report,'performance_score':{**score,'infrastructure_retries':retried}}


def no_incumbent_score(task, candidates):
    ungraded = any(failure_credit(c['report']) is None for c in candidates)
    return {'version':VERSION, 'task_id':task, 'reward':None if ungraded else -1.,
            'failure_kind':'ungraded' if ungraded else 'no_verified_kernel'}
