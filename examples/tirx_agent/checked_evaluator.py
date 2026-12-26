"""Isolated CPU/GPU evaluation, also usable without a trainer or Slime Sample."""
import asyncio
import contextlib
import copy
import hashlib
import json
import re
import subprocess
import sys
import time
from . import episode_clock
from .core import cpu_limit_kill, memory_kill
from .kcoral_evaluator import DEADLINE_KIND, EvaluationInfrastructureError, KcoralEvaluator
from .performance_reward import INVALID, failure_credit
from .environment import SandboxInfrastructureError, make_environment, sandbox_runtime
from .task_registry import CPU_GATE_MEMORY, CPU_GATE_SECONDS, ESCALATION_SECONDS, sandbox_shape

# The gate sandbox's memory (its Slurm step's cgroup) is CPU_GATE_MEMORY. Racecheck keeps shadow state
# for every global byte a kernel touches, so its peak grows with the kernel's dynamic accesses, not its
# source size: clean add_rmsnorm candidates (1536 x 4160 x 2 BF16 rows) peaked at 12.7-24.9 GB and
# were OOM-killed at the former 16 GB (2026-11-25 measurements, gate-overruns.md). Slurm makes a gate
# wait when its node's memory is taken.
# A gate that runs out of it is not repeated: with the same memory a repeat finished 2 of 30 times. Of 22
# kernels that ran out at 32 GB, 10 fit in 64 GB and 11 did not; the six of those that were sampled were
# still growing by 10-44 GB a minute, so twice the memory may rescue none (2026-12-23).


# Stderr marks the Enroot worker's gate command prints (enroot_worker.GATE_COMMAND), and cpu_gate.py's at the start of
# each check (CHECK_MARKS, in the gate's order).
CHECK_MARKS = {'racecheck_start': 'racecheck', 'synccheck_start': 'synccheck', 'dump_start': None}
GATE_TIMING_LINE = re.compile(r'tirx-gate-timing (registry_copy_start|registry_copy_done|python_start|python_done|'
                              r'racecheck_start|synccheck_start|dump_start) '
                              r'(\d+(?:\.\d+)?)')
GATE_DURATIONS = {'slurm_step_wait': ('sandbox_enter_start', 'worker_started'),
                  'failed_start': ('sandbox_enter_start', 'start_failed'),
                  'worker_startup': ('worker_started', 'ready'),
                  'registry_copy': ('registry_copy_start', 'registry_copy_done'),
                  'checks': ('python_start', 'python_done'),
                  'gate_request': ('request_sent', 'result_received'),
                  'sandbox_exit': ('result_received', 'exit_done'),
                  'total': ('call_start', 'exit_done')}


# cpu_gate.mark_place's: the check that ran and what it was doing (harness_check.STEPS_SAID, simulated_places). The kernel's
# Python can write such a line too, so it is taken only in this form, which holds nothing but the gate's words and numbers.
_LINES = r'\d+(?:(?:, \d+)* and \d+)?'
_ITERATIONS = r'\d+(?: to \d+)?(?:(?:, \d+(?: to \d+)?)* and \d+(?: to \d+)?)?'
_LOOPS = rf'(?:innermost )?loops? at lines? {_LINES}(?:, iterations? {_ITERATIONS} counting from 0)?'
_PLACE = rf'line \d+(?: \((?:called at line \d+(?:; {_LOOPS})?|{_LOOPS})\))?'
GATE_PLACE_LINE = re.compile(
    r'tirx-gate-place (racecheck|synccheck|dump) (was loading the kernel, which traces it|had loaded the kernel and was preparing '
    r'the check|was compiling the kernel to CUDA and PTX|was generating and compiling the program that simulates the kernel|was '
    r'simulating the kernel|had simulated the kernel and was working on the result)'
    rf'(; (?:among )?the last recorded positions? (?:is|are) {_PLACE}(?:(?:, {_PLACE})? and {_PLACE})?)?', re.ASCII)
PLACE_CHARS = 700


def split_gate_place(stderr):
    """(stderr without the gate's marks of a place, {check: what it was doing} of the last one)."""
    rest, found = [], {}
    for line in stderr.splitlines(keepends=True):
        match = GATE_PLACE_LINE.fullmatch(line.rstrip('\n')) if len(line) <= PLACE_CHARS else None
        if match:
            found = {match[1]: match[2] + (match[3] or '')}
        else:
            rest.append(line)
    return ''.join(rest), found


def split_gate_timing(stderr):
    """Remove the gate command's own timing marks, so reports see the checker's stderr unchanged.

    Only the first start/copy/python-start marks and the last python-done mark are taken; anything
    else, including look-alike lines printed by the checked program, stays in stderr.
    """
    lines = stderr.splitlines(keepends=True)
    marks, taken = {}, set()
    for name in ('registry_copy_start', 'registry_copy_done', 'python_start', *CHECK_MARKS, 'python_done'):
        order = reversed(range(len(lines))) if name == 'python_done' else range(len(lines))
        for index in order:
            match = GATE_TIMING_LINE.fullmatch(lines[index].rstrip('\n'))
            if index not in taken and match and match[1] == name:
                marks[name] = float(match[2])
                taken.add(index)
                break
    return ''.join(line for index, line in enumerate(lines) if index not in taken), marks


# Exit statuses of a gate the CPU-time limit ended. The Enroot sandbox sets RLIMIT_CPU to the gate's
# budget (enroot_entry.py, soft = hard), so the kernel kills the checker with SIGKILL (SIGXCPU if
# the soft signal lands first); the gate's shell reports 128 + the signal and prints "Killed".
BUDGET_KILL_EXITS = {128 + 9, 128 + 24, -9, -24}
# A kill counts as the budget only when the checks ran for most of the budget: the same signal
# earlier means something else killed them (e.g. the memory limit) and stays an execution error.
# RLIMIT_CPU counts every thread's CPU time, so a multithreaded checker reaches it before the wall
# clock does (the 2026-11-24 silu candidate was killed at 629 s of wall time on a 649 s budget).
BUDGET_KILL_FRACTION = .9


# The exits of a sandbox that could not start its command.
SANDBOX_START_EXITS = frozenset({125, 126, 127})
# The shell's 128 + SIGABRT / SIGSEGV: the checker process crashed (not a budget kill).
CHECKER_CRASH_EXITS = frozenset({134, 139})

# A gate that overran its budget (CPU_GATE_SECONDS) is run once more, on the same bytes, with the resources the
# full check needs; only a second overrun leaves the candidate ungraded. The budget suits the common
# case (v12p: most gates under 4 min), but the overruns are a separate population: unlimited full
# checks of every v12p overrun took 7-32 min at 4 CPUs and finished at 8 (2026-12-14,
# gate-budget/out). The NumSim engine runs 8 worker threads (its default max_workers), so at 4 CPUs
# it is oversubscribed and 8 CPUs run the same checks 1.6-1.9x faster. The checks, their limits and
# their verdicts are unchanged; only the sandbox's CPUs and wall clock grow. The model's clock is
# charged at most the budget for the two runs, as for an overrun before (episode_clock 'cpu_gate_overrun').
# A gate whose own CPUs (gate_cpus) are already at least ESCALATION_CPUS keeps them: only the wall clock
# grows. 16 CPUs (and 16 engine workers) finished 1 more of 49 slow kernels in 900 s than 8 did
# (2026-12-17, gate-slow/scale2), not worth a step the size of a quarter of an arm node's sandbox CPUs.
# Of 133 such restarts 109 finished, 104 of them within 30 min; of the 38 whose kernel then passed the GPU
# tests one took longer, at 3% of its reference's speed (2026-12-22).
ESCALATION_CPUS = 8
# "one_cpu_gate_run" (generate.py; off by default, an experiment) gives every gate the retry's resources from the
# start, so a check over the budget goes on instead of starting again. The model's clock is charged as before.
# "long_check_from_probe" (generate.py; off by default) does so only for bytes whose check in a command of the episode
# already took longer than the budget (long_check), or whose steps kept in the episode's sandbox did (kept_seconds).
# "gpu_before_cpu_retry" (generate.py; off by default, an experiment) puts the GPU tests between the two runs: a
# kernel that fails them needs no second run (CheckedEvaluator._gpu_before_retry). A pass there decides nothing:
# the second run follows, and only its clean verdict makes the kernel correct, with the GPU report already made.


def gate_cpus(runtime):
    """The CPUs of a CPU-gate sandbox: the executor's gate_cpus, else its sandbox_cpus (the tool
    sandboxes' CPUs, which the gate shared before gate_cpus existed); None when it names neither."""
    return runtime.get('gate_cpus', runtime.get('sandbox_cpus'))


def budget_kill(exit_code, timing, seconds):
    """The evidence that the CPU-time limit, not another cause, ended this gate; None otherwise.

    timing holds the gate's wall-clock marks (epoch seconds): python_start/python_done around the
    checks, else request_sent/result_received around the whole request."""
    if exit_code not in BUDGET_KILL_EXITS:
        return None
    for start, end in (('python_start', 'python_done'), ('request_sent', 'result_received')):
        if isinstance(timing.get(start), (int, float)) and isinstance(timing.get(end), (int, float)):
            elapsed = timing[end] - timing[start]
            if elapsed >= BUDGET_KILL_FRACTION * seconds:
                return {'exit_code': exit_code, 'elapsed_seconds': round(elapsed, 3),
                        'elapsed_from': start, 'budget_seconds': seconds}
            return None
    return None


def gate_seconds(durations):
    """The wall-clock seconds one CPU gate run took (GATE_DURATIONS): its checks, else its whole request
    when the checks did not finish, else the call; None when nothing was measured."""
    for name in ('checks', 'gate_request', 'total'):
        if isinstance(durations.get(name), (int, float)):
            return durations[name]
    return None


def _killed(result):
    kill = getattr(result, 'budget_kill', None)
    return {'budget_kill': kill} if kill else {}


def _cpu_limit(result):
    kill = getattr(result, 'cpu_limit_kill', None)
    return {'cpu_limit_kill': kill} if kill else {}


def _oom_kills(result):
    kills = getattr(result, 'oom_kills', None)
    return {'oom_kills': kills} if kills is not None else {}


def _memory(result):
    kill = getattr(result, 'memory_kill', None)
    return {'memory_kill': kill} if kill else {}


def _out_of_memory(result):
    """The gate ran out of its sandbox's memory: Python's MemoryError, Rust's allocator aborting (exit
    134 with its message; any other abort is a crash), or the memory cgroup's OOM killer ending the
    checker (memory_kill: exit 137 with "Killed", that neither the budget nor the CPU-time limit
    explains)."""
    stderr = (result.stderr or '')[-2500:]
    return ('MemoryError' in stderr or bool(getattr(result, 'memory_kill', None))
            or (result.returncode == 134 and bool(re.search(r'memory allocation of \d+ bytes failed', stderr))))


# How the checker reports running out of the sandbox's memory inside a check: Rust's allocator
# abort (e.g. rustc building the generated program), Python's MemoryError, or rustc building the
# generated program killed by the memory cgroup's OOM killer. That SIGKILL leaves rustc no output:
# the harness names the signal, and an older one reports the failure with an empty log.
CHECKER_OOM = re.compile(r'memory allocation of \d+ bytes failed|MemoryError|Cannot allocate memory'
                         r'|Generated Rust build failed for [0-9a-f]{64} \(rustc was killed by SIGKILL\)'
                         r'|Generated Rust build failed for [0-9a-f]{64}:\s*\Z')


class CheckerOutputOverflow(Exception):
    """The CPU gate printed more than the worker captures. Its output is bounded by construction
    (cpu_gate.bounded), so this is a fault of the gate's wrapper, not a verdict: the candidate is
    not graded (cpu_check_output_exceeded) and the episode goes on."""

    def __init__(self, sizes, stdout, stderr):
        super().__init__('CPU checker output exceeded the capture limit: ' + json.dumps(sizes))
        self.sizes, self.stdout, self.stderr = sizes, stdout, stderr


class UnseededGateSandbox(Exception):
    """A CPU-gate sandbox started without the prebuilt simulator cache that every sandbox gets (enroot_worker.seed_build_cache):
    a fault of the node or the image. Its checks would build the simulator first, or fail on it, whatever the kernel is."""


def _require_prebuilt(env, runtime):
    """Raises UnseededGateSandbox for a started sandbox without the cache, unless the runtime asks for cold ones (a validation)."""
    ready = getattr(env, 'ready', None)
    seed = ready.get('numsim_prebuilt') if isinstance(ready, dict) else None
    if runtime.get('numsim_prebuilt', True) is not False and isinstance(seed, dict) and not seed.get('seeded'):
        raise UnseededGateSandbox(str(seed.get('reason') or 'no reason recorded')[:500])


def _stopped_checks(result, repeat=False):
    """{'cpu_checks_stopped': {'unfinished': [...], 'not_started': [...]}} of a gate run that reached no verdict: the
    check that its last mark names, with what it was doing (`place`) if the gate said it, or, where the gate ended by itself, those that ran out of memory; {} when unknown.
    repeat: the repeat of a run that crashed, which may have started a check that this one did not reach."""
    names = [name for name in CHECK_MARKS.values() if name]
    if result.returncode == 0:
        try:
            checks = json.loads(result.stdout)
        except ValueError:
            return {}
        unfinished = [name for name in names if isinstance(checks.get(name), dict)
                      and checks[name].get('failure_kind') == 'checker_execution']
        return {'cpu_checks_stopped': {'unfinished': unfinished, 'not_started': []}} if unfinished else {}
    begun = [CHECK_MARKS[mark] for mark in getattr(result, 'check_marks', None) or ()]
    if not begun or begun[-1] is None:
        return {}
    place = (getattr(result, 'check_place', None) or {}).get(begun[-1])
    return {'cpu_checks_stopped': {'unfinished': begun[-1:], 'not_started': [] if repeat else names[names.index(begun[-1]) + 1:],
                                   **({'place': place} if place else {})}}


def _checker_crash(result):
    """The checker itself died on these bytes, or a check ran out of the sandbox's memory and
    reported checker_execution; None otherwise."""
    if result.returncode in CHECKER_CRASH_EXITS:
        return result.returncode
    if result.returncode:
        return None
    try:
        checks = json.loads(result.stdout)
    except ValueError:
        return None
    if any(isinstance(item, dict) and item.get('failure_kind') == 'checker_execution'
           and CHECKER_OOM.search(str(item.get('error', ''))) for item in checks.values()):
        return 'checker_out_of_memory'
    return None


# The ungraded outcomes of a CPU gate that could not finish its checks on a candidate: its budget, its
# memory or its process limit ran out, the checker crashed, the gate's output overflowed its capture, the
# checker itself failed (checker_execution: an engine error or another CHECKER_SIDE_KINDS finding), or it
# cannot analyze an operation (checker_unsupported). None is a defect of the kernel. The candidate goes on
# to the GPU tests (CheckedEvaluator._evaluate_unfinished): a kernel failure there is -1, a pass stays
# ungraded.
CPU_UNFINISHED = frozenset({'cpu_check_budget_exceeded', 'cpu_check_memory_exceeded', 'cpu_check_execution',
                            'cpu_check_crashed', 'cpu_check_output_exceeded', 'checker_execution',
                            'checker_unsupported'})


# The longest checker_error kept (checker_message): the record of a check that failed without an
# error of its own.
CHECKER_ERROR_CHARS = 2000


def checker_message(item):
    """What a CPU check that ended without a verdict reported about its failure, bounded to
    CHECKER_ERROR_CHARS: its error, else its report's first finding's message, else its summary; None
    when it reported nothing. The NumSim engine reports a failure inside the simulation (an
    engine_error) as a finding of its report, not as the check's error. The item is the gate's
    trimmed one (the report's verdict, findings and summary are kept; its native part is not)."""
    report = item.get('report') if isinstance(item.get('report'), dict) else {}
    findings = report.get('findings')
    first = findings[0] if isinstance(findings, list) and findings and isinstance(findings[0], dict) else {}
    for text in (item.get('error'), first.get('message'), report.get('summary')):
        if isinstance(text, str) and text.strip():
            return text if len(text) <= CHECKER_ERROR_CHARS else text[:CHECKER_ERROR_CHARS] + '...'
    return None


def check_passed(item):
    """Whether a CPU check of the gate passed: a clean verdict, or a review verdict whose findings the gate found
    all unproven (harness_check.diagnostic: no failure_kind, status passed). Such a check passes as a clean one
    does; its report keeps the checker's verdict and findings. An error verdict never passes: the check stopped."""
    verdict = (item.get('report') or {}).get('verdict')
    return verdict == 'clean' or (verdict == 'review' and 'error' not in item
                                  and item.get('failure_kind') is None and item.get('status') == 'passed')


def long_check(events, sha256, budget=None):
    """Whether a CPU check of these bytes, in a command of the episode, probably took longer than the gate's budget.

    A guess from the command: the controller's wall time of the whole command (core.py's command_seconds), its text, which
    names the check, and the digest of kernel.py after it. The controller has no record of the check itself, which runs in
    the model's sandbox. So a command that checks another file, runs two checks, waits for something else or changes
    kernel.py afterwards can flag a short kernel, and a check started from a script flags none. The guess only picks
    the gate's CPUs and time limit, never a check or a verdict."""
    budget = CPU_GATE_SECONDS if budget is None else budget
    calls = (call for event in events or () for call in (event, *event.get('parallel_calls', ())))
    return any(call.get('artifact_sha256') == sha256 and (call.get('command_seconds') or 0) > budget
               and 'harness_check.py' in str((call.get('action') or {}).get('arguments', {}).get('command'))
               for call in calls)


def fails_before_retry(report):
    """Whether this GPU report, made before the CPU checks finished, fails the kernel for good: a verdict against it
    (failure_credit -1) that a finished check could not have changed. The checks also say whether the build and the
    measure get the larger time limits (needs_large_compile), so a failure at one of the smaller limits
    (limit_kind) is left to the evaluation after the retry; the deadline of a test launch has one value only, but
    each run that confirmed the hang must have ended there."""
    return (failure_credit(report) is not None and not report.get('correct')
            and report.get('limit_kind') in (None, DEADLINE_KIND)
            and all(hang.get('failure_kind') == DEADLINE_KIND for hang in report.get('kernel_timeout_attempts') or []))


def needs_large_compile(checks):
    """Whether the CPU checks found loops the compiler unrolls, so the build and measure get the larger budget."""
    return any((item.get('report') or {}).get('analysis_normalization', {}).get('verified_refolded_loops')
               for item in checks.values() if isinstance(item, dict))


class CheckedEvaluator:
    """Recheck immutable bytes in a separate CPU sandbox before the GPU worker."""
    def __init__(self, directory, image, url, *, size=None, task='gemm', execution_runtime=None, launch_deadline=True,
                 time_baseline=False, quick_exit=False, parallel_check=False, one_gate_run=False, known_long=None,
                 gpu_before_retry=False):
        if gpu_before_retry and not launch_deadline:
            # Without it each launch that hangs holds the judge's GPU for 90 s, here for unchecked kernels.
            raise ValueError('gpu_before_cpu_retry requires launch_deadline')
        self.directory = directory
        self.one_gate_run = one_gate_run
        self.known_long = known_long or (lambda sha256: False)  # whether these bytes' checks overrun the budget
        self.gpu_before_retry = gpu_before_retry
        # sha256 of bytes whose GPU tests came before the CPU retry -> their pass, until it is used; None without one, and
        # for bytes the finished checks refused. Bytes in here do not take the GPU tests before a retry (again).
        self.early = {}
        self.parts = []  # this evaluation's steps, in order (cpu_check_cut_off)
        self.raised = None, []  # sha256 of the last evaluation's bytes and its steps, when it raised
        self.image = image
        self.count = 0
        self.cpu_cache = {}
        self.cpu_gate_times = {}  # sha256 -> the _gate_time of the gate run that cleared those bytes
        # The episode sandbox's load_check(source) (EnrootEnvironment), set once that sandbox is open; None: the gate only.
        self.load_check = None
        # kept_seconds(sha256): the seconds of the check steps whose results the episode sandbox keeps for these bytes, set
        # with load_check where commands can be answered from them: such a command is short whatever its check takes.
        self.kept_seconds = None
        self.gate_runs = []  # the CPU gate runs since the last report (cpu_gate_runs)
        self.cpu_overruns = {}  # sha256 -> (cpu_check_budget_exceeded report, its preflight)
        # sha256 -> (gate run at its time limit, its preflight), while no sandbox for the longer run could be set up
        self.unescalated = {}
        self.task = task
        self.cpu_gate_seconds = CPU_GATE_SECONDS
        # A non-default registry shape's gate sandbox mounts that shape's oracle (sandbox_shape).
        self.shape = sandbox_shape(task, size)
        self.execution_runtime = execution_runtime if execution_runtime is not None else sandbox_runtime()
        # The judge's prepare step runs in this backend's sandbox from the same pinned image.
        self.gpu = KcoralEvaluator(directory / 'gpu', url=url, size=size, task=task,
                                   execution_runtime=self.execution_runtime, image=image,
                                   launch_deadline=launch_deadline, time_baseline=time_baseline, quick_exit=quick_exit,
                                   parallel_check=parallel_check)

    async def _evaluate_clean(self, source, metadata, checks):
        report = self._early_pass(source)
        if report is not None:
            # The CPU checks are clean now, so this pass proves the bytes as any other does.
            self.gpu.prove(source, report)
        else:
            with self._part('gpu') as part:
                if needs_large_compile(checks):
                    report = await self.gpu(source, metadata, large_compile=True)
                else:
                    report = await self.gpu(source, metadata)
                self._gpu_outcome(part, report)
        report['evaluated_by'] = 'gpu'
        return report

    @contextlib.contextmanager
    def _part(self, name):
        """One step of an evaluation in self.parts: its name and wall seconds, however it ends."""
        part, started = {'part': name}, time.monotonic()
        self.parts.append(part)
        try:
            yield part
        finally:
            part['seconds'] = round(time.monotonic() - started, 1)

    @staticmethod
    def _gpu_outcome(part, report):
        credit = failure_credit(report)
        part['result'] = 'passed' if report.get('correct') else 'no_verdict' if credit is None else 'failed'
        for key in ('failure_kind', 'limit_kind', 'service_request_id'):
            if report.get(key):
                part[key] = report[key]

    def _early_pass(self, source):
        """The pass these bytes got on the GPU before their CPU retry, once; None without one."""
        digest = hashlib.sha256(source.encode()).hexdigest()
        if self.early.get(digest) is None:
            return None
        report, _ = self.early[digest]
        self.early[digest] = None
        return report

    async def _gpu_before_retry(self, source, metadata, source_hash):
        """The GPU report that fails a kernel whose first CPU run was cut off (fails_before_retry); None when the
        retry must run. A pass is kept for the retry's outcome (early). An outcome of ours is dropped and the
        evaluation goes on in the usual order. The time of a GPU run whose report is not used is not the model's
        (episode_clock 'gpu_before_cpu_retry'): in the usual order that run does not exist."""
        self.early[source_hash] = None
        clock = episode_clock.CLOCK.get()
        mark = clock.mark() if clock is not None else None
        with self._part('gpu') as part:
            try:
                report = await self.gpu(source, metadata, record_proof=False)
            except (EvaluationInfrastructureError, SandboxInfrastructureError) as error:
                part.update(result='no_verdict', error=str(error)[:500])
                report = None
            else:
                self._gpu_outcome(part, report)
        if report is not None and fails_before_retry(report):
            return report
        charged = 0
        if mark is not None:
            now = clock.mark()
            charged = (now[0] - mark[0]) - (now[1] - mark[1])
        if report is not None and report.get('correct'):
            self.early[source_hash] = report, charged
        else:
            episode_clock.exclude('gpu_before_cpu_retry', charged)
        return None

    def _cut_off_record(self):
        """{'cpu_check_cut_off': {gpu_first, retry_avoided, parts}} of an evaluation whose first CPU run reached its
        time limit, in either order of the steps after it: parts has each step in the order it ran, with its wall
        seconds (its waits included) and outcome; {} for any other evaluation. raised_parts has the steps of the
        evaluations of the same bytes just before it that raised, whose results this one may use."""
        raised = self.raised[1]
        steps = [*raised, *self.parts]
        if not any(part['part'] == 'cpu_check' and part.get('exit_code') == 124 and 'one_run' not in part for part in steps):
            return {}
        return {'cpu_check_cut_off': {'gpu_first': self.gpu_before_retry, 'parts': self.parts,
                                      **({'raised_parts': raised} if raised else {}),
                                      'retry_avoided': not any(part['part'] == 'cpu_retry' for part in steps)}}

    async def __call__(self, source, metadata):
        """The candidate's report. One the CPU gate ended (the GPU was never reached) says so in
        evaluated_by 'cpu_gate': without a verdict, that is the checker failing on these bytes, which
        training excludes whatever its kind (training.exclusion_causes). Infrastructure faults raise
        instead (SandboxInfrastructureError, EvaluationInfrastructureError). After more than one gate run,
        cpu_gate_runs has the seconds of each, those of an earlier call that raised included; after a first gate run
        that reached its time limit, cpu_check_cut_off has every step (_cut_off_record)."""
        digest = hashlib.sha256(source.encode()).hexdigest()
        self.parts = []
        if self.raised[0] != digest:
            self.raised = digest, []
        try:
            report = await self._report(source, metadata, digest)
        except BaseException:
            self.raised = digest, [*self.raised[1], *self.parts]
            raise
        report.update(self._cut_off_record())
        self.raised = None, []
        if len(self.gate_runs) > 1:
            report['cpu_gate_runs'] = self.gate_runs
        self.gate_runs = []
        return report

    async def _report(self, source, metadata, digest):
        try:
            report = await self._check(source, metadata)
        except CheckerOutputOverflow as overflow:
            report = self._overflow_report(source, overflow)
        except UnseededGateSandbox as error:
            # Twice (_run_cpu_gate), and no check of this kernel ran before (_check keeps the result of one that did).
            # Not in CPU_UNFINISHED: nothing was learned about the kernel, so it does not go on to the GPU.
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'cpu_check_sandbox', 'stage': 'cpu_analysis',
                      'sha256': hashlib.sha256(source.encode()).hexdigest(),
                      'error': f'The CPU-check sandbox had no prebuilt simulator cache, twice: {error}'}
            (self.directory / f'preflight-{self.count:03d}.json').write_text(json.dumps(report, indent=2))
            print(f'UNSEEDED CPU-CHECK SANDBOX (ours; the kernel is not graded): preflight-{self.count:03d}: {error}', flush=True)
        report.setdefault('evaluated_by', 'cpu_gate')
        if report.get('evaluated_by') == 'cpu_gate' and report.get('failure_kind') in CPU_UNFINISHED:
            report = await self._evaluate_unfinished(source, metadata, report)
        if self.early.get(digest) is not None:
            # The finished checks refused a kernel that had passed on the GPU: that pass is dropped.
            episode_clock.exclude('gpu_before_cpu_retry', self.early[digest][1])
            self.early[digest] = None
        return report

    async def _evaluate_unfinished(self, source, metadata, cpu):
        """The report of a candidate the CPU checks could not finish on (CPU_UNFINISHED), after the GPU tests
        it now goes on to. A GPU failure with a verdict (failure_credit -1: wrong output, a crash, a hang in
        the kernel, a build failure) is the candidate's report, -1 as for any kernel. A GPU outcome without
        a verdict (one of ours) is its report too, ungraded under the judge's clock and deferral rules. A GPU
        pass leaves the candidate ungraded: its report keeps the CPU gate's failure_kind, correct False, and
        the GPU report as gpu_unchecked_pass, so it is never an incumbent, a first-correct kernel or a
        reward; the model is shown the GPU result as not scored (core.tool_result). The CPU gate's report is kept beside
        the GPU's as cpu_gate_unfinished."""
        # These bytes are not proven by a pass here (KcoralEvaluator record_proof): a later evaluation of
        # them takes the usual path, where a hang in the kernel is kernel_timeout.
        large = needs_large_compile(cpu.get('cpu_checks') or {})
        gpu = self._early_pass(source)
        if gpu is None:
            with self._part('gpu') as part:
                gpu = await self.gpu(source, metadata, large_compile=large, record_proof=False)
                self._gpu_outcome(part, gpu)
        gpu['evaluated_by'] = 'gpu'
        if gpu.get('correct'):
            report = {**cpu, 'gpu_unchecked_pass': gpu}
        else:
            report = self._failed_unfinished(cpu, gpu)
        (self.directory / f'preflight-{self.count:03d}').with_suffix('.json').write_text(json.dumps(report, indent=2))
        return report

    @staticmethod
    def _failed_unfinished(cpu, gpu):
        """The GPU's report of a candidate that did not pass there, beside the CPU gate's that did not finish."""
        return {**gpu, 'evaluated_by': 'gpu', 'sha256': cpu.get('sha256'), 'cpu_gate_unfinished': cpu,
                **{k: cpu[k] for k in ('cpu_gate_time', 'cpu_gate_one_run', 'unclassified_finding_kinds') if k in cpu}}

    def _overflow_report(self, source, overflow):
        """The ungraded report of a candidate whose CPU gate output overflowed its capture, with the
        captured (truncated) output kept beside it and a log line: the gate's output is bounded by
        construction, so an overflow is a wrapper bug to fix."""
        stem = self.directory / f'preflight-{self.count:03d}'
        stem.with_suffix('.stdout').write_bytes(overflow.stdout)
        stem.with_suffix('.stderr').write_text(overflow.stderr)
        report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                  'failure_kind': 'cpu_check_output_exceeded', 'stage': 'cpu_analysis',
                  'sha256': hashlib.sha256(source.encode()).hexdigest(),
                  'checker_output_overflow': overflow.sizes, 'error': str(overflow), **self._gate_time(overflow)}
        stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
        print(f'CHECKER OUTPUT OVERFLOW (wrapper bug; the gate output is bounded by construction): '
              f'{stem}: {json.dumps(overflow.sizes)}', flush=True)
        return report

    async def _check(self, source, metadata):
        self.count += 1
        stem = self.directory / f'preflight-{self.count:03d}'
        stem.with_suffix('.py').write_text(source)
        source_hash = hashlib.sha256(source.encode()).hexdigest()
        if source_hash in self.cpu_cache:
            checks, original = self.cpu_cache[source_hash]
            report = await self._evaluate_clean(source, metadata, checks)
            report.update(cpu_checks=checks, cpu_checks_reused_from=original,
                          **self.cpu_gate_times.get(source_hash, {}))
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
            return report
        if source_hash in self.cpu_overruns:
            # These bytes already overran the budget: answer again without another full budget.
            report, original = self.cpu_overruns[source_hash]
            report = {**copy.deepcopy(report), 'cpu_checks_reused_from': original}
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
            return report
        # The retry's resources from the start, and the option that gave them. They change no check and no verdict, only
        # how long a check may take.
        one_run = ('one_cpu_gate_run' if self.one_gate_run else
                   'long_check_from_probe' if self.known_long(source_hash) or self.kept_seconds is not None
                   and await self.kept_seconds(source_hash) > CPU_GATE_SECONDS else None)
        # Bytes whose first run is known to reach its limit go straight to the longer run.
        result, original = (None, stem.name) if one_run else self.unescalated.get(source_hash, (None, stem.name))
        known = result is not None
        if not known:
            with self._part('cpu_check') as part:
                if one_run:
                    part['one_run'] = one_run
                result = await self._load_failure(source, source_hash, stem) or await self._run_cpu_gate(
                    source, stem, escalated=bool(one_run), one_run=one_run)
                part['exit_code'] = result.returncode
        run, escalation = stem, None  # run: the files of the gate run whose result is used
        if result.returncode == 124 and self.gpu_before_retry and not one_run and source_hash not in self.early:
            # Once for these bytes: after a retry the usual order holds, so what a finished check refused does not
            # reach the GPU.
            gpu = await self._gpu_before_retry(source, metadata, source_hash)
            if gpu is not None:
                del self.early[source_hash]  # no retry ran
                # The one CPU run is charged as an overrun is, the budget at most.
                episode_clock.exclude('cpu_gate_overrun', (getattr(result, 'gate_seconds', None) or 0) - self.cpu_gate_seconds)
                cut = {'correct': False, 'eligible': False, 'numerically_correct': None,
                       'failure_kind': 'cpu_check_budget_exceeded', 'stage': 'cpu_analysis', 'exit_code': 124,
                       'sha256': source_hash, 'budget_seconds': self.cpu_gate_seconds,
                       'cpu_check_timeouts': [{'attempt': stem.name, 'exit_code': 124, **_killed(result)}],
                       **self._gate_time(result), **_stopped_checks(result),
                       'error': f'CPU safety analysis exceeded its {self.cpu_gate_seconds} s limit on these exact bytes '
                                'and was not run again: they failed the GPU tests.'}
                report = self._failed_unfinished(cut, gpu)
                stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
                return report
        if one_run:
            episode_clock.exclude('cpu_gate_overrun',
                                  (getattr(result, 'gate_seconds', None) or 0) - self.cpu_gate_seconds)
        elif result.returncode == 124:
            # The bytes exceed the budget: run the same checks again with the resources an
            # overrun needs (ESCALATION_CPUS, ESCALATION_SECONDS). The model's clock is charged what an
            # overrun cost it before, the budget at most: the first attempt leaves it, and so does
            # the escalated run's time beyond the budget.
            first = {'attempt': original, 'exit_code': 124, **_killed(result), **self._gate_time(result)}
            if not known:
                episode_clock.exclude('cpu_gate_overrun', getattr(result, 'gate_seconds', None) or 0)
            run = stem.with_name(stem.name + '-escalated')
            escalation = {'first_attempt': first, 'cpus': self._gate_cpus(escalated=True),
                          'limit_seconds': ESCALATION_SECONDS,
                          'attempt': run.name}
            try:
                with self._part('cpu_retry') as part:
                    result = await self._run_cpu_gate(source, run, escalated=True)
                    part['exit_code'] = result.returncode
            except UnseededGateSandbox as error:
                self.unescalated[source_hash] = result, original
                return self._unseeded_escalation(stem, source_hash, result, first, error)
            self.unescalated.pop(source_hash, None)
            episode_clock.exclude('cpu_gate_overrun',
                                  (getattr(result, 'gate_seconds', None) or 0) - self.cpu_gate_seconds)
        if result.returncode == 124:
            # The checks did not finish even with the escalated resources. That is the checker's
            # cost on this program, not a verdict on the kernel, so the candidate is not graded
            # (performance_reward.INVALID leaves cpu_check_budget_exceeded out). The second timeout
            # is final: a third run would hold the episode for that limit again.
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'cpu_check_budget_exceeded', 'stage': 'cpu_analysis',
                      'exit_code': 124, 'sha256': source_hash, 'budget_seconds': ESCALATION_SECONDS,
                      'cpu_check_timeouts': [*([escalation['first_attempt']] if escalation else []),
                                             {'attempt': run.name, 'exit_code': 124, **_killed(result)}],
                      **({'cpu_gate_escalated': escalation} if escalation else {}),
                      **self._gate_time(result), **_stopped_checks(result),
                      'error': f'CPU safety analysis exceeded its {ESCALATION_SECONDS} s limit '
                               'on these exact bytes.'}
            self.cpu_overruns[source_hash] = copy.deepcopy(report), stem.name
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
            return report
        if (result.returncode and _out_of_memory(result)) or _checker_crash(result) == 'checker_out_of_memory' or (
                (escalation or (one_run and (getattr(result, 'gate_seconds', None) or 0) > self.cpu_gate_seconds))
                and _checker_crash(result) and getattr(result, 'oom_kills', None)):
            # The gate, or a check inside it (e.g. rustc building the generated program of a long unrolled
            # kernel), ran out of the sandbox's memory. That is the checker's limit, not a verdict on the
            # kernel: the candidate has no CPU-check result. A crash of the escalated run, or of a one_run beyond the
            # budget, with an OOM kill in its sandbox counts too, so that no second long run follows.
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'cpu_check_memory_exceeded', 'stage': 'cpu_analysis',
                      'exit_code': result.returncode, 'sha256': source_hash, 'memory_limit': CPU_GATE_MEMORY,
                      **_memory(result), **_oom_kills(result), **self._gate_time(result), **_stopped_checks(result),
                      'error': 'CPU safety analysis ran out of its memory on these exact bytes.'}
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
            return report
        if first := _checker_crash(result):
            # The checker process itself died (SIGABRT or SIGSEGV). That is the checker failing, not a
            # verdict on the kernel: repeat once in a fresh sandbox; a second crash
            # on these exact bytes leaves the candidate ungraded (excludable), as a reproduced
            # budget overrun does. The repeat is not the model's time. One that runs out of its memory or
            # ends at its time limit leaves the first run's cause too.
            crash = {'attempt': run.name, 'exit_code': result.returncode, 'crash': first, **_oom_kills(result),
                     **self._gate_time(result)}
            try:
                with episode_clock.excluded('cpu_gate_crash_retry'), self._part('cpu_crash_repeat') as part:
                    result = await self._run_cpu_gate(source, run.with_name(run.name + '-retry1'),
                                                      escalated=bool(one_run) or escalation is not None, one_run=one_run)
                    part['exit_code'] = result.returncode
            except UnseededGateSandbox as error:
                return self._ungraded_retry(stem, source_hash, result, crash, 'not_started', str(error))
            second = _checker_crash(result)
            if result.returncode == 124:
                return self._ungraded_retry(stem, source_hash, result, crash, 'timed_out')
            if second == 'checker_out_of_memory' or (result.returncode and _out_of_memory(result)):
                return self._ungraded_retry(stem, source_hash, result, crash, 'out_of_memory')
            if second:
                kills = [crash.get('oom_kills'), getattr(result, 'oom_kills', None)]
                report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                          'failure_kind': 'cpu_check_crashed', 'stage': 'cpu_analysis',
                          'exit_codes': [first, second], 'sha256': source_hash, **self._gate_time(result),
                          **_stopped_checks(result, repeat=True),
                          **({'oom_kills': kills} if kills != [None, None] else {}),
                          'error': 'The CPU safety checker crashed twice on these exact bytes '
                                   f'({first}, then {second}).'}
                stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
                return report
        if result.returncode in SANDBOX_START_EXITS:
            raise SandboxInfrastructureError(
                f'CPU evaluation sandbox could not start (exit {result.returncode}): {result.stderr[-2500:]}')
        if result.returncode:
            # A kill at the per-process CPU-time limit before the wall clock reached the budget stays
            # cpu_check_execution; cpu_limit_kill records the evidence, and evaluate_messages v11
            # names the limit (core.tool_result).
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'cpu_check_execution', 'exit_code': result.returncode,
                      'error': result.stderr[-2500:], **_cpu_limit(result), **_stopped_checks(result)}
        else:
            checks = json.loads(result.stdout)
            # The gate runs racecheck first and leaves synccheck out after a definite racecheck fault
            # (cpu_gate.definite_fault); otherwise it reports both.
            if 'racecheck' not in checks or set(checks) - {'synccheck', 'racecheck'} or any(
                    checks[name].get('source_sha256') != source_hash or checks[name].get('tool') != name
                    for name in checks):
                raise RuntimeError('CPU checker/source identity mismatch')
            for item in checks.values():
                if 'report' in item:
                    item['report'] = {k: item['report'][k] for k in ('verdict', 'findings', 'findings_total', 'findings_truncated', 'bounded', 'summary', 'inputs', 'output_never_written', 'analysis_normalization') if k in item['report']}
            clean = all(check_passed(checks.get(name, {})) for name in ('synccheck', 'racecheck'))
            if clean:
                self.cpu_cache[source_hash] = checks, stem.name
                self.cpu_gate_times[source_hash] = self._gate_time(result)
                report = await self._evaluate_clean(source, metadata, checks)
                report['cpu_checks'] = checks
            else:
                self.early.setdefault(source_hash, None)  # should a later check of these bytes be cut off
                blocked = [item for item in checks.values() if not check_passed(item)]
                failed = next((item for item in blocked if item.get('failure_kind') in INVALID), blocked[0])
                report = {'correct': False, 'eligible': False,
                          'numerically_correct': None,
                          'failure_kind': failed.get('failure_kind') or 'cpu_checks',
                          'stage': failed.get('stage', failed['tool']), 'cpu_checks': checks}
                if report['failure_kind'] == 'checker_execution' and not failed.get('error'):
                    # A check whose engine stopped reports why in its report; keep it for the logs
                    # (training.failure_cause). The ungraded evaluate message never shows it; a GPU failure
                    # of the candidate after it shows the stop in details.cpu_check
                    # (finding_feedback.no_verdict_stop).
                    message = checker_message(failed)
                    if message:
                        report['checker_error'] = message
            # Error-level finding kinds the gate knows neither as proven nor as unproven
            # (harness_check.diagnostic): the check did not finish. Recorded for the run reports.
            unclassified = sorted({str(kind) for item in checks.values() if isinstance(item, dict)
                                   for kind in item.get('unclassified_finding_kinds') or []})
            if unclassified:
                report['unclassified_finding_kinds'] = unclassified
        report['sha256'] = source_hash
        if escalation:
            report['cpu_gate_escalated'] = escalation
        report.update(self._gate_time(result))
        stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
        return report

    async def _load_failure(self, source, source_hash, stem):
        """The CPU gate's result for a kernel that breaks a source rule or does not load, found in the episode's own
        sandbox before the gate waits for free CPUs (load_check.py); None for any other kernel, which the gate checks."""
        if self.load_check is None:
            return None
        started = time.time()
        stdout = await self.load_check(source)
        seconds = time.time() - started
        try:
            checks = json.loads(stdout or '{}')
            race = checks['racecheck']
            if (set(checks) != {'racecheck'} or race['source_sha256'] != source_hash
                    or race['failure_kind'] not in ('source_contract', 'trace_error')):
                return None
        except (ValueError, KeyError, TypeError):
            return None
        result = subprocess.CompletedProcess([], 0, stdout, '')
        result.gate_seconds, result.limit_seconds = seconds, self.cpu_gate_seconds
        durations = {'checks': round(seconds, 3), 'total': round(seconds, 3)}
        self.gate_runs.append({'attempt': stem.name, **durations})
        stem.with_suffix('.stdout').write_text(stdout)
        stem.with_suffix('.stderr').write_text('')
        stem.with_suffix('.timing.json').write_text(json.dumps(
            {'call_start': started, 'load_check': True, 'durations': durations}, indent=2))
        return result

    def _unseeded_escalation(self, stem, source_hash, result, first, error):
        """The report of a gate run that reached its time limit (result) when neither sandbox for the longer run had the
        prebuilt simulator cache (UnseededGateSandbox): the first run's own result, not that the checks did not run.
        Not in cpu_overruns: the same bytes evaluated again get the longer run (unescalated)."""
        report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                  'failure_kind': 'cpu_check_budget_exceeded', 'stage': 'cpu_analysis', 'exit_code': 124,
                  'sha256': source_hash, 'budget_seconds': getattr(result, 'limit_seconds', None) or self.cpu_gate_seconds,
                  'cpu_check_timeouts': [first], 'escalation_not_started': str(error),
                  **self._gate_time(result), **_stopped_checks(result),
                  'error': 'CPU safety analysis exceeded its time limit on these exact bytes, and no sandbox for the '
                           f'longer run had a prebuilt simulator cache: {error}'}
        stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
        print(f'UNSEEDED CPU-CHECK SANDBOX (ours; the first run\'s result is kept): {stem.name}: {error}', flush=True)
        return report

    def _ungraded_retry(self, stem, source_hash, result, first, outcome, error=None):
        """The ungraded report of a gate whose first run crashed (first) and whose repeat gave no verdict
        either: retry_outcome 'timed_out' (it reached its time limit), 'out_of_memory' or 'not_started' (no sandbox
        for it had the prebuilt simulator cache: error; result is then the first run's). The candidate keeps
        the first run's cause, never an execution error."""
        then = {'timed_out': 'reached its time limit', 'out_of_memory': 'ran out of its memory',
                'not_started': f'got no sandbox with a prebuilt simulator cache ({error})'}[outcome]
        started = outcome != 'not_started'
        report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                  'failure_kind': 'cpu_check_crashed', 'stage': 'cpu_analysis', 'exit_code': first['exit_code'],
                  'sha256': source_hash, 'first_attempt': first, 'retry_outcome': outcome,
                  'retry': {'attempt': first['attempt'] + '-retry1', 'outcome': outcome,
                            **({'exit_code': result.returncode, **_killed(result), **_memory(result),
                                **self._gate_time(result)} if started else {'error': error})},
                  **({'budget_seconds': getattr(result, 'limit_seconds', None) or self.cpu_gate_seconds}
                     if outcome == 'timed_out' else {}),
                  **self._gate_time(result), **_stopped_checks(result, repeat=started),
                  'error': f'CPU safety analysis crashed on these exact bytes and its repeat {then}.'}
        stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
        return report

    def _gate_cpus(self, escalated=False):
        """The gate sandbox's CPUs: the runtime's gate_cpus (gate_cpus()); an escalated run's at least
        ESCALATION_CPUS. None for a runtime with no CPU count that is not escalated (the backend's default)."""
        cpus = gate_cpus(self.execution_runtime)
        if escalated:
            return max(cpus or 0, ESCALATION_CPUS)
        return cpus

    def _gate_time(self, run):
        """{'cpu_gate_time': {seconds, limit_seconds}} of a gate run (its result or overflow): the
        wall-clock seconds it measured and the gate's time limit; left out when it measured none. Also cpu_gate_one_run,
        the option that gave the run the retry's resources from the start, when one did: for the run reports only."""
        option = getattr(run, 'one_run', None)
        said = {'cpu_gate_one_run': option} if option else {}
        seconds = getattr(run, 'gate_seconds', None)
        if seconds is None:
            return said
        limit = getattr(run, 'limit_seconds', None) or self.cpu_gate_seconds
        return {'cpu_gate_time': {'seconds': round(seconds, 1), 'limit_seconds': limit}, **said}

    async def _run_cpu_gate(self, source, stem, escalated=False, one_run=None):
        """_run_gate_once, and once more in a new sandbox when the first one had no prebuilt simulator cache
        (UnseededGateSandbox, before any check ran); the first one's files are kept as <stem>-unseeded.*."""
        try:
            return await self._run_gate_once(source, stem, escalated, one_run)
        except UnseededGateSandbox as error:
            print(f'tirx-gate-unseeded {stem.name}: {error}; one new sandbox', file=sys.stderr, flush=True)
            for suffix in ('.timing.json', '.sandbox'):
                if stem.with_suffix(suffix).exists():
                    stem.with_suffix(suffix).rename(stem.with_name(f'{stem.name}-unseeded{suffix}'))
        return await self._run_gate_once(source, stem, escalated, one_run)

    async def _run_gate_once(self, source, stem, escalated=False, one_run=None):
        """One trusted CPU preflight in a fresh sandbox; a timeout is returned as exit 124. An escalated
        run has ESCALATION_SECONDS instead of the budget and at least ESCALATION_CPUS (_gate_cpus). one_run: the option
        that escalated it from the start, for the report (_gate_time)."""
        seconds = ESCALATION_SECONDS if escalated else self.cpu_gate_seconds
        cpus = self._gate_cpus(escalated)
        runtime = self.execution_runtime
        if cpus is not None and runtime.get('backend') == 'enroot':
            runtime = {**runtime, 'sandbox_cpus': cpus}
        cpus = cpus or 4  # Docker: a runtime without a CPU count, as before
        timing, env, checked, overflow = {'call_start': time.time()}, None, None, None
        argv = ['docker', 'run', '--rm', '-i', '--runtime=runc', '--network=none',
                '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                '--user=65534:65534', f'--memory={CPU_GATE_MEMORY}', f'--cpus={cpus}', '--pids-limit=256',
                '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
                '--tmpfs', '/workspace:rw,exec,size=2g,mode=1777',
                '--tmpfs', '/tmp:rw,exec,size=2g,mode=1777', '--entrypoint', '/bin/sh',
                self.image, '-c', f'mkdir /workspace/cargo; cp -r /opt/cargo/registry /workspace/cargo/; '
                f'TIRX_GATE_LIMIT="{seconds} $(($(date +%s) + {seconds}))" timeout -k 2 {seconds} python /opt/cpu_gate.py --gate']
        try:
            try:
                if runtime['backend'] == 'enroot':
                    env = make_environment(self.image, task=self.task, runtime=runtime,
                            log_dir=stem.with_suffix('.sandbox'), memory=CPU_GATE_MEMORY, workspace_size='2g',
                            command_timeout=seconds, shape=self.shape)
                    async with env:
                        _require_prebuilt(env, runtime)
                        checked = await env.request('cpu_gate', source=source)
                    timing['exit_done'] = time.time()
                    if checked['truncated']:
                        raise CheckerOutputOverflow(
                            {key: checked.get(key) for key in ('stdout_bytes', 'stdout_limit',
                                                                'stderr_bytes', 'stderr_limit')},
                            checked['stdout'], checked['stderr'])
                    stderr, place = split_gate_place(checked['stderr'])
                    stderr, marks = split_gate_timing(stderr)
                    timing.update(marks)
                    code = 124 if checked['timed_out'] else checked['exit_code']
                    marks = getattr(env, 'timing', None)
                    killed = budget_kill(code, {**(marks if isinstance(marks, dict) else {}), **timing},
                                         seconds)
                    # The CPU-time limit ending the checks at the budget is a timeout, like the
                    # wall-clock one: exit 124, which is cpu_check_budget_exceeded.
                    result = subprocess.CompletedProcess([], 124 if killed else code,
                        checked['stdout'].decode(errors='replace'), stderr)
                    result.check_marks = [name for name in CHECK_MARKS if name in timing]
                    result.check_place = place
                    if killed:
                        result.budget_kill = killed
                        timing['budget_kill'] = killed
                    else:
                        # RLIMIT_CPU counts all threads of a process. The worker sets it to the budget
                        # on every allotted CPU (enroot_worker.cpu_time_limit) and reports it; a worker
                        # without the report set it to the budget, which a multithreaded check can meet
                        # well before the wall clock does.
                        cpu = checked.get('worker_cpu_seconds')
                        cpu = (round(cpu.get('user', 0) + cpu.get('system', 0), 3)
                               if isinstance(cpu, dict) else None)
                        cpu_limit = checked.get('cpu_time_limit', seconds)
                        if cpu_limit_kill(code, checked['timed_out'], cpu, cpu_limit):
                            result.cpu_limit_kill = {'exit_code': code, 'cpu_seconds': cpu,
                                                     'limit_seconds': cpu_limit}
                            timing['cpu_limit_kill'] = result.cpu_limit_kill
                        elif memory_kill(code, checked['timed_out'], checked.get('oom_kills')):
                            # A SIGKILL neither limit above explains: the step's memory limit, which
                            # the worker's OOM-kill count confirms (or, unreported, nothing else
                            # explains). It takes the OOM path, as a MemoryError.
                            result.memory_kill = {'exit_code': code, 'oom_kills': checked.get('oom_kills'),
                                                  'memory_limit': CPU_GATE_MEMORY}
                            timing['memory_kill'] = result.memory_kill
                    if isinstance(checked.get('oom_kills'), int):
                        # Processes the sandbox's memory limit killed, e.g. a check's rustc, whose
                        # SIGKILL leaves the build no output: the evidence of a checker_out_of_memory.
                        result.oom_kills = timing['oom_kills'] = checked['oom_kills']
                    raw_stderr = checked['stderr']
                else:
                    result = await asyncio.to_thread(subprocess.run, argv, input=source, text=True,
                                                     capture_output=True, timeout=seconds + 20)
                    raw_stderr = result.stderr
            except subprocess.TimeoutExpired:
                result = subprocess.CompletedProcess(argv, 124, '', 'CPU analysis timed out')
                raw_stderr = result.stderr
            except CheckerOutputOverflow as error:
                overflow = error
        finally:
            durations = self._write_gate_timing(stem, timing, env, checked)
            elapsed = gate_seconds(durations)
            self.gate_runs.append({'attempt': stem.name, **{k: durations[k] for k in (
                'slurm_step_wait', 'failed_start', 'checks', 'total') if k in durations}})
        if overflow is not None:
            overflow.gate_seconds, overflow.limit_seconds, overflow.one_run = elapsed, seconds, one_run
            raise overflow
        result.gate_seconds, result.limit_seconds, result.one_run = elapsed, seconds, one_run
        stem.with_suffix('.stdout').write_text(result.stdout)
        stem.with_suffix('.stderr').write_text(raw_stderr)
        return result

    @staticmethod
    def _write_gate_timing(stem, timing, env, checked):
        """Diagnostics: wall-clock marks and the NumSim cache outcome, never in the report. Returns the
        durations; the report keeps only gate_seconds of them (cpu_gate_time)."""
        timing.setdefault('exit_done', time.time())
        marks = getattr(env, 'timing', None)
        record = {**(marks if isinstance(marks, dict) else {}), **timing}
        ready = getattr(env, 'ready', None)
        if isinstance(ready, dict) and 'numsim_prebuilt' in ready:
            record['numsim_prebuilt'] = ready['numsim_prebuilt']
        if isinstance(checked, dict) and 'numsim_cache' in checked:
            record['numsim_cache'] = checked['numsim_cache']
        record['durations'] = {name: round(record[end] - record[start], 3)
                               for name, (start, end) in GATE_DURATIONS.items()
                               if isinstance(record.get(start), (int, float)) and isinstance(record.get(end), (int, float))}
        stem.with_suffix('.timing.json').write_text(json.dumps(record, indent=2))
        if 'numsim_cache' in record or 'numsim_prebuilt' in record:
            # stderr only: stdout is not used, and the checks' stdout is the gate's result.
            print(f'tirx-gate-cache {stem.name} ' + json.dumps(
                {'cache_hit': record.get('numsim_cache', {}).get('cache_hit', False),
                 'prebuilt': record.get('numsim_prebuilt'), 'gate': record.get('numsim_cache'),
                 'durations': record['durations']}), file=sys.stderr, flush=True)
        return record['durations']
