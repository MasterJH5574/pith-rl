"""A start kernel's grade, measured once before any episode and reused by every episode that starts from it.

The episodes of a start-kernel variant (start_kernel.py) all begin with the same correct bytes. Without
this, each one that evaluates them unchanged sends the judge an evaluate its nineteen siblings send too.
With "start_kernel_pregraded": true (generate.py; off by default), an episode reads
setup/tirx-b200/start-kernels/graded/<sha256>.json, which rl/grade_start_kernel.py wrote from one evaluate
through the production evaluator: an evaluate of exactly these bytes returns the stored report
(core.run_episode start_grade). Any other bytes go to the CPU gate and the judge as before. The start
kernel is still no incumbent until the model evaluates it, and the model is told nothing: it sees the
result an evaluate of its own shows.

The stored result stands for a new one only while the evaluator would be the same one, so load() refuses
the file, and the episode runs exactly as without it, unless
- the evaluate is a pass of the same bytes and task that this calibration scores
  (performance_reward.score_evaluation);
- the evaluator's identity (evaluator_identity) is unchanged. The reuse skips the CPU gate as well as the
  judge, which is sound only because the stored evaluate passed the same gate: the sandbox image (the
  checkers) and the pinned gate files. Every file the judge runs, the compiler and the judge's GPU are in
  it too, since the calibration pins only some of them.

Where a result came from stays visible to analysis: a candidate answered from the file carries
report['start_graded_from'], and metadata tirx_start_grade says whether the file was used and why not.
"""
from copy import deepcopy
import hashlib
import json

from .performance_reward import COMPILER, DEVICE, UnverifiedEvaluation, score_evaluation
from .start_kernel import DIRECTORY
from .task_registry import BASE, get_task, trusted_files

GRADED = DIRECTORY / 'graded'
SCHEMA = 1
# Run on the judge beside the task's trusted files (kcoral_evaluator).
JUDGE_FILES = ('remote_executor.py', 'measure_launcher.py', 'staged_measure.py')
PHASE = 'start_graded'  # the origin phase of a stored recheck triple in episodes before b200-log1p-evaluation-v7
MARKER = 'start_graded_from'  # the report field of an evaluate answered from the file
# What a stored report keeps: the verdict, the timing, its identity and what core.tool_result shows of a
# pass. Left out: the resources and waits of the grading run (worker CPU, GPU lease, client timing), which
# no episode spent, and free text that could name a path or a host.
KEPT = ('task_id', 'sha256', 'reference_sha256', 'compiled', 'correct', 'eligible', 'numerically_correct',
        'failure_kind', 'evaluated_by', 'timer_id', 'compiler_version', 'device_uuid', 'trusted_source_hashes',
        'timing_backends', 'baseline', 'latency_ms', 'baseline_ms', 'candidate_samples_ms', 'baseline_samples_ms',
        'service_request_id', 'service_instance_id', 'cpu_gate_time')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def evaluator_identity(task, image, runtime):
    """{part: digest} of what decides a verdict on a kernel of this task (default shape): the sandbox image,
    the executor's pinned CPU-gate files (runtime: environment.sandbox_runtime()), the files the judge
    runs, and the compiler and GPU. Digests only, so the file names no path."""
    files = {**trusted_files(task)[3], **{name: (BASE / name).read_text() for name in JUDGE_FILES}}
    return {'image': _digest(image),
            'gate_files': _digest({path: pin['sha256'] for path, pin in (runtime.get('gate_files') or {}).items()}),
            'judge_files': _digest(files),
            'judge': _digest([COMPILER, DEVICE])}


def stored_report(report):
    """The part of an evaluate report that is kept (KEPT), with each CPU check's outcome."""
    kept = {key: deepcopy(report[key]) for key in KEPT if key in report}
    kept['cpu_checks'] = {tool: {'status': check.get('status'), 'failure_kind': check.get('failure_kind'),
                                 'report': {k: check['report'][k] for k in ('verdict', 'findings_total')
                                            if k in check['report']} if check.get('report') else {}}
                          for tool, check in (report.get('cpu_checks') or {}).items()}
    return kept


def build(variant, evaluate, identity, graded_at):
    """The file's content for a variant: its evaluate report."""
    return {'schema': SCHEMA, 'sha256': variant.sha256, 'task_id': get_task(variant.task).shape().task_id,
            'graded_at': graded_at, 'evaluator': identity, 'evaluate': stored_report(evaluate)}


def problem(grade, variant, identity):
    """Why this content does not stand for a new evaluation of the variant's kernel, or None."""
    task_id = get_task(variant.task).shape().task_id
    if grade.get('schema') != SCHEMA:
        return 'schema'
    if grade.get('sha256') != variant.sha256 or grade.get('task_id') != task_id:
        return 'other bytes or task'
    changed = sorted(part for part in identity if (grade.get('evaluator') or {}).get(part) != identity[part])
    if changed:
        return 'evaluator changed: ' + ', '.join(changed)
    try:
        score_evaluation(task_id, variant.sha256, grade.get('evaluate') or {})
    except UnverifiedEvaluation:
        return 'the evaluate is not a pass of these bytes under this calibration'
    if not isinstance(grade['graded_at'], str):
        return 'graded_at'
    return None


def load(variant, identity, directory=GRADED):
    """(the variant's grade or None, why not or None)."""
    path = directory / f'{variant.sha256}.json'
    if not path.is_file():
        return None, 'no file'
    try:
        grade = json.loads(path.read_text())
        reason = problem(grade, variant, identity)
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
        return None, f'unreadable or malformed: {type(error).__name__}'
    return (None, reason) if reason else (grade, None)


def configure(config, variant, image, runtime, directory=GRADED):
    """(grade or None, the episode's tirx_start_grade record or None) for "start_kernel_pregraded" and the
    episode's start-kernel variant (None: not a start-kernel episode, so nothing to reuse)."""
    enabled = config.get('start_kernel_pregraded', False)
    if not isinstance(enabled, bool):
        raise ValueError('start_kernel_pregraded must be true or false')
    if not enabled or variant is None:
        return None, None
    grade, reason = load(variant, evaluator_identity(variant.task, image, runtime), directory)
    record = {'sha256': variant.sha256, 'used': grade is not None, 'reason': reason}
    if grade is not None:
        record.update(graded_at=grade['graded_at'], latency_ms=grade['evaluate']['latency_ms'])
    return grade, record


def evaluate_report(grade):
    """The stored evaluate report as a candidate's report, marked with where it came from."""
    return {**deepcopy(grade['evaluate']),
            MARKER: {'graded_at': grade['graded_at'], 'service_request_id': grade['evaluate'].get('service_request_id')}}


def requests_saved(metadata):
    """The judge requests an episode did not send because the file answered them: one for each evaluate
    answered from it and, before b200-log1p-evaluation-v7, three for its triple when a final evaluation used it."""
    evaluates = sum(MARKER in c['report'] and 'evaluation_reused_from' not in c['report']
                    for c in metadata.get('tirx_candidates') or [])
    triples = [r for r in metadata.get('tirx_rechecks') or [] if (r.get('origin') or {}).get('phase') == PHASE]
    return evaluates + sum(len(r['report']['performance_score']['requests']) for r in triples)
