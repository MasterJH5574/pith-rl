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
import weakref
from . import episode_clock
from .core import cpu_limit_kill, memory_kill
from .kcoral_evaluator import KcoralEvaluator
from .performance_reward import INVALID
from .environment import SandboxInfrastructureError, make_environment, sandbox_runtime
from .task_registry import CPU_GATE_MEMORY, CPU_GATE_SECONDS, sandbox_shape

# The gate sandbox's memory (its Slurm step's cgroup) is CPU_GATE_MEMORY. Racecheck keeps shadow state
# for every global byte a kernel touches, so its peak grows with the kernel's dynamic accesses, not its
# source size: clean add_rmsnorm candidates (1536 x 4160 x 2 BF16 rows) peaked at 12.7-24.9 GB and
# were OOM-killed at the former 16 GB (2026-11-25 measurements, gate-overruns.md). The tool
# sandboxes have as much by default; Slurm makes a gate wait when its node's memory is taken.
#
# The memory of the one repeat of a check that ran out of it (at the same memory a repeat finished 2 of
# 30 times). Slurm starts it once its node has the memory free, so repeats cannot exhaust a node;
# LARGE_GATES of them at a time in a run keeps them from holding the memory the other gates need.
CPU_GATE_RETRY_MEMORY = '64g'
LARGE_GATES = 1
# The longest a repeat waits for its turn; the start of its sandbox is waited for as long (EnrootEnvironment).
LARGE_GATE_WAIT_SECONDS = 1800
LARGE_GATE_POLL_SECONDS = 5
_large_gates = weakref.WeakKeyDictionary()  # event loop -> its semaphore (a run's episodes share one loop)


@contextlib.asynccontextmanager
async def large_gate_slot():
    """One of the running loop's LARGE_GATES turns for a CPU gate at CPU_GATE_RETRY_MEMORY. Raises
    SandboxInfrastructureError after LARGE_GATE_WAIT_SECONDS, or once the episode is at its real-time cap."""
    slot = _large_gates.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(LARGE_GATES))
    clock, end = episode_clock.CLOCK.get(), time.monotonic() + LARGE_GATE_WAIT_SECONDS
    turn = asyncio.ensure_future(slot.acquire())
    try:
        while not turn.done():
            if clock is not None and not clock.disarmed and clock.capped():
                raise SandboxInfrastructureError('The episode is at its real-time cap')
            if time.monotonic() >= end:
                raise SandboxInfrastructureError(f'No turn for a {CPU_GATE_RETRY_MEMORY} CPU gate in '
                                                 f'{LARGE_GATE_WAIT_SECONDS} s')
            await asyncio.wait({turn}, timeout=LARGE_GATE_POLL_SECONDS)
        yield
    finally:
        if not turn.cancel():  # it was granted
            slot.release()


# Stderr marks the Enroot worker's gate command prints (enroot_worker.GATE_COMMAND).
GATE_TIMING_LINE = re.compile(r'tirx-gate-timing (registry_copy_start|registry_copy_done|python_start|python_done) '
                              r'(\d+(?:\.\d+)?)')
GATE_DURATIONS = {'slurm_step_wait': ('sandbox_enter_start', 'worker_started'),
                  'worker_startup': ('worker_started', 'ready'),
                  'registry_copy': ('registry_copy_start', 'registry_copy_done'),
                  'checks': ('python_start', 'python_done'),
                  'gate_request': ('request_sent', 'result_received'),
                  'sandbox_exit': ('result_received', 'exit_done'),
                  'total': ('call_start', 'exit_done')}


def split_gate_timing(stderr):
    """Remove the gate command's own timing marks, so reports see the checker's stderr unchanged.

    Only the first start/copy/python-start marks and the last python-done mark are taken; anything
    else, including look-alike lines printed by the checked program, stays in stderr.
    """
    lines = stderr.splitlines(keepends=True)
    marks, taken = {}, set()
    for name in ('registry_copy_start', 'registry_copy_done', 'python_start', 'python_done'):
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
ESCALATION_SECONDS = 1800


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
    """The gate ran out of its sandbox's memory: Python's MemoryError, or the memory cgroup's OOM
    killer ending the checker (memory_kill: exit 137 with "Killed", that neither the budget nor the
    CPU-time limit explains)."""
    return 'MemoryError' in (result.stderr or '')[-2500:] or bool(getattr(result, 'memory_kill', None))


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


def _memory_of(attempt):
    return {'memory_kill': attempt['memory_kill']} if attempt.get('memory_kill') else {}


def retry_fits(first_seconds):
    """Whether a repeat of a gate run that ended without a verdict after first_seconds can still reach
    that point: the running episode's clock (episode_clock) has at least first_seconds of model time
    left. A repeat runs the same checks on the same bytes, so one with less time than that would
    end at the episode's end, not at a verdict. Without a clock or a measured first run, at the episode's
    last evaluation (a disarmed clock, which is never cut short) or with the time left, it fits."""
    clock = episode_clock.CLOCK.get()
    if clock is None or first_seconds is None or clock.disarmed:
        return True
    return clock.seconds - clock.model_seconds() >= first_seconds


def check_passed(item):
    """Whether a CPU check of the gate passed: a clean verdict, or a review or error verdict whose findings
    the gate found all unproven (harness_check.diagnostic: no failure_kind, status passed). Such a check
    passes as a clean one does; its report keeps the checker's verdict and findings."""
    verdict = (item.get('report') or {}).get('verdict')
    return verdict == 'clean' or (verdict in ('review', 'error') and 'error' not in item
                                  and item.get('failure_kind') is None and item.get('status') == 'passed')


def needs_large_compile(checks):
    """Whether the CPU checks found loops the compiler unrolls, so the build and measure get the larger budget."""
    return any((item.get('report') or {}).get('analysis_normalization', {}).get('verified_refolded_loops')
               for item in checks.values() if isinstance(item, dict))


class CheckedEvaluator:
    """Recheck immutable bytes in a separate CPU sandbox before the GPU worker."""
    def __init__(self, directory, image, url, *, size=None, task='gemm', execution_runtime=None, launch_deadline=True):
        self.directory = directory
        self.image = image
        self.count = 0
        self.cpu_cache = {}
        self.cpu_gate_times = {}  # sha256 -> the cpu_gate_time of the gate run that cleared those bytes
        self.cpu_overruns = {}  # sha256 -> (cpu_check_budget_exceeded report, its preflight)
        self.task = task
        self.cpu_gate_seconds = CPU_GATE_SECONDS
        # A non-default registry shape's gate sandbox mounts that shape's oracle (sandbox_shape).
        self.shape = sandbox_shape(task, size)
        self.execution_runtime = execution_runtime if execution_runtime is not None else sandbox_runtime()
        # The judge's prepare step runs in this backend's sandbox from the same pinned image.
        self.gpu = KcoralEvaluator(directory / 'gpu', url=url, size=size, task=task,
                                   execution_runtime=self.execution_runtime, image=image,
                                   launch_deadline=launch_deadline)

    async def _evaluate_clean(self, source, metadata, checks):
        if needs_large_compile(checks):
            report = await self.gpu(source, metadata, large_compile=True)
        else:
            report = await self.gpu(source, metadata)
        report['evaluated_by'] = 'gpu'
        return report

    async def __call__(self, source, metadata):
        """The candidate's report. One the CPU gate ended (the GPU was never reached) says so in
        evaluated_by 'cpu_gate': without a verdict, that is the checker failing on these bytes, which
        training excludes whatever its kind (training.exclusion_causes). Infrastructure faults raise
        instead (SandboxInfrastructureError, EvaluationInfrastructureError)."""
        try:
            report = await self._check(source, metadata)
        except CheckerOutputOverflow as overflow:
            report = self._overflow_report(source, overflow)
        report.setdefault('evaluated_by', 'cpu_gate')
        if report.get('evaluated_by') == 'cpu_gate' and report.get('failure_kind') in CPU_UNFINISHED:
            report = await self._evaluate_unfinished(source, metadata, report)
        return report

    async def _evaluate_unfinished(self, source, metadata, cpu):
        """The report of a candidate the CPU checks could not finish on (CPU_UNFINISHED), after the GPU tests
        it now goes on to. A GPU failure with a verdict (failure_credit -1: wrong output, a crash, a hang in
        the kernel, a build failure) is the candidate's report, -1 as for any kernel. A GPU outcome without
        a verdict (one of ours) is its report too, ungraded under the judge's clock and deferral rules. A GPU
        pass leaves the candidate ungraded: its report keeps the CPU gate's failure_kind, correct False, and
        the GPU report as gpu_unchecked_pass, so it is never an incumbent, a first-correct kernel or a
        reward; the model is shown the GPU result (core.tool_result). The CPU gate's report is kept beside
        the GPU's as cpu_gate_unfinished."""
        # These bytes are not proven by a pass here (KcoralEvaluator record_proof): a later evaluation of
        # them takes the usual path, where a hang in the kernel is kernel_timeout.
        large = needs_large_compile(cpu.get('cpu_checks') or {})
        gpu = await self.gpu(source, metadata, large_compile=large, record_proof=False)
        gpu['evaluated_by'] = 'gpu'
        if gpu.get('correct'):
            report = {**cpu, 'gpu_unchecked_pass': gpu}
        else:
            report = {**gpu, 'sha256': cpu.get('sha256'), 'cpu_gate_unfinished': cpu,
                      **{k: cpu[k] for k in ('cpu_gate_time', 'unclassified_finding_kinds') if k in cpu}}
        (self.directory / f'preflight-{self.count:03d}').with_suffix('.json').write_text(json.dumps(report, indent=2))
        return report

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
        result = await self._run_cpu_gate(source, stem)
        memory = CPU_GATE_MEMORY
        run, escalation = stem, None  # run: the files of the gate run whose result is used
        if result.returncode == 124:
            # The bytes exceed the budget: run the same checks again with the resources an
            # overrun needs (ESCALATION_CPUS, ESCALATION_SECONDS). The model's clock is charged what an
            # overrun cost it before, the budget at most: the first attempt leaves it, and so does
            # the escalated run's time beyond the budget.
            first = {'attempt': stem.name, 'exit_code': 124, **_killed(result), **self._gate_time(result)}
            episode_clock.exclude('cpu_gate_overrun', getattr(result, 'gate_seconds', None) or 0)
            run = stem.with_name(stem.name + '-escalated')
            escalation = {'first_attempt': first, 'cpus': self._gate_cpus(escalated=True),
                          'limit_seconds': ESCALATION_SECONDS,
                          'attempt': run.name}
            result = await self._run_cpu_gate(source, run, escalated=True)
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
                      'cpu_check_timeouts': [escalation['first_attempt'],
                                             {'attempt': run.name, 'exit_code': 124, **_killed(result)}],
                      'cpu_gate_escalated': escalation, **self._gate_time(result),
                      'error': f'CPU safety analysis exceeded its {ESCALATION_SECONDS} s limit '
                               'on these exact bytes; GPU numerical evaluation was not run.'}
            self.cpu_overruns[source_hash] = copy.deepcopy(report), stem.name
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
            return report
        if result.returncode and _out_of_memory(result):
            # The gate ran out of its sandbox memory, e.g. serializing a huge findings list. Repeat
            # once in a fresh sandbox with CPU_GATE_RETRY_MEMORY, at the limits of the attempt it
            # repeats (_repeat_with_memory); a second failure leaves the candidate ungraded. A
            # repeat that has no sandbox or ends without a verdict (out of memory again, or at its
            # time limit) leaves the first run's cause: the candidate ran out of memory.
            first = {'attempt': run.name, 'exit_code': result.returncode, **_memory(result), **self._gate_time(result)}
            run, memory = run.with_name(run.name + '-retry1'), CPU_GATE_RETRY_MEMORY
            result, problem = await self._repeat_with_memory(source, run, escalation is not None)
            if problem:
                return self._ungraded_retry(stem, source_hash, None, 'cpu_check_memory_exceeded', first, 'skipped', problem)
            if result.returncode and _out_of_memory(result):
                report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                          'failure_kind': 'cpu_check_memory_exceeded', 'stage': 'cpu_analysis',
                          'exit_code': result.returncode, 'sha256': source_hash,
                          'memory_limit': memory, 'first_attempt': first, **_memory(result),
                          **self._gate_time(result),
                          'error': 'CPU safety analysis ran out of its memory twice on these exact bytes; '
                                   'GPU numerical evaluation was not run.'}
                stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
                return report
            if result.returncode == 124:
                return self._ungraded_retry(stem, source_hash, result, 'cpu_check_memory_exceeded', first, 'timed_out')
            if _checker_crash(result) == 'checker_out_of_memory':
                # A check inside the repeat ran out of memory too: the one memory retry is used.
                return self._ungraded_retry(stem, source_hash, result, 'cpu_check_memory_exceeded', first, 'out_of_memory')
        if first := _checker_crash(result):
            # The checker process itself died (SIGABRT or SIGSEGV), e.g. NumSim exhausting the
            # sandbox's memory on a huge grid, or a check ran out of that memory (e.g. rustc
            # building the generated program of a long unrolled kernel). That is the checker
            # failing, not a verdict on the kernel: repeat once in a fresh sandbox, with
            # CPU_GATE_RETRY_MEMORY when a check ran out of memory (or an earlier attempt did); a second crash
            # on these exact bytes leaves the candidate ungraded (excludable), as a reproduced
            # budget overrun does. A repeat that is not started (retry_fits; one with more memory is
            # not the model's time and always fits), has no sandbox with more memory, runs out of
            # its memory or ends at its time limit leaves the first run's cause too.
            crash = {'attempt': run.name, 'exit_code': result.returncode, 'crash': first, **_oom_kills(result),
                     **self._gate_time(result)}
            retry = run.with_name(run.name + '-retry1')
            if first == 'checker_out_of_memory' or memory == CPU_GATE_RETRY_MEMORY:
                result, problem = await self._repeat_with_memory(source, retry, escalation is not None)
                if problem:
                    return self._ungraded_retry(stem, source_hash, None, 'cpu_check_crashed', crash, 'skipped', problem)
            elif retry_fits(getattr(result, 'gate_seconds', None)):
                result = await self._run_cpu_gate(source, retry, escalated=escalation is not None)
            else:
                return self._ungraded_retry(stem, source_hash, None, 'cpu_check_crashed', crash, 'skipped')
            if second := _checker_crash(result):
                kills = [crash.get('oom_kills'), getattr(result, 'oom_kills', None)]
                report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                          'failure_kind': 'cpu_check_crashed', 'stage': 'cpu_analysis',
                          'exit_codes': [first, second], 'sha256': source_hash, **self._gate_time(result),
                          **({'oom_kills': kills} if kills != [None, None] else {}),
                          'error': 'The CPU safety checker crashed twice on these exact bytes '
                                   f'({first}, then {second}); GPU numerical evaluation was not run.'}
                stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
                return report
            if result.returncode == 124 or (result.returncode and _out_of_memory(result)):
                outcome = 'timed_out' if result.returncode == 124 else 'out_of_memory'
                return self._ungraded_retry(stem, source_hash, result, 'cpu_check_crashed', crash, outcome)
        if result.returncode in SANDBOX_START_EXITS:
            raise SandboxInfrastructureError(
                f'CPU evaluation sandbox could not start (exit {result.returncode}): {result.stderr[-2500:]}')
        if result.returncode:
            # A kill at the per-process CPU-time limit before the wall clock reached the budget stays
            # cpu_check_execution; cpu_limit_kill records the evidence, and evaluate_messages v11
            # names the limit (core.tool_result).
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'cpu_check_execution', 'exit_code': result.returncode,
                      'error': result.stderr[-2500:], **_cpu_limit(result)}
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
                    item['report'] = {k: item['report'][k] for k in ('verdict', 'findings', 'findings_total', 'findings_truncated', 'bounded', 'summary', 'analysis_normalization') if k in item['report']}
            clean = all(check_passed(checks.get(name, {})) for name in ('synccheck', 'racecheck'))
            if clean:
                self.cpu_cache[source_hash] = checks, stem.name
                self.cpu_gate_times[source_hash] = self._gate_time(result)
                report = await self._evaluate_clean(source, metadata, checks)
                report['cpu_checks'] = checks
            else:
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
                    # (finding_feedback.engine_stop).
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

    def _ungraded_retry(self, stem, source_hash, result, kind, first, outcome, problem=None):
        """The ungraded report of a gate whose first run ran out of memory or crashed (first) and whose
        repeat gave no verdict either: retry_outcome 'skipped' (no result: retry_fits, or no sandbox for
        its problem, kept for the logs), 'timed_out' (it reached its time limit) or 'out_of_memory'. The
        candidate keeps the first run's cause, kind (cpu_check_memory_exceeded or cpu_check_crashed),
        never an execution error."""
        retry = None if outcome == 'skipped' else {
            'attempt': first['attempt'] + '-retry1', 'exit_code': result.returncode, 'outcome': outcome,
            **_killed(result), **_memory(result), **self._gate_time(result)}
        what = 'ran out of its memory' if kind == 'cpu_check_memory_exceeded' else 'crashed'
        then = {'skipped': 'it could not be repeated' if problem else 'the episode had no time left to repeat it',
                'timed_out': 'its repeat reached its time limit',
                'out_of_memory': 'its repeat ran out of its memory'}[outcome]
        report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                  'failure_kind': kind, 'stage': 'cpu_analysis', 'exit_code': first['exit_code'],
                  'sha256': source_hash, 'first_attempt': first, 'retry_outcome': outcome,
                  **({'retry': retry} if retry else {}), **({'retry_problem': problem} if problem else {}),
                  **({'memory_limit': CPU_GATE_MEMORY, **_memory_of(first)} if kind == 'cpu_check_memory_exceeded' else {}),
                  **({'budget_seconds': getattr(result, 'limit_seconds', None) or self.cpu_gate_seconds}
                     if outcome == 'timed_out' else {}),
                  **(self._gate_time(result) if retry else {k: first[k] for k in ('cpu_gate_time',) if k in first}),
                  'error': f'CPU safety analysis {what} on these exact bytes and {then}; '
                           'GPU numerical evaluation was not run.'}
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
        wall-clock seconds it measured and the gate's time limit; {} when it measured none."""
        seconds = getattr(run, 'gate_seconds', None)
        if seconds is None:
            return {}
        limit = getattr(run, 'limit_seconds', None) or self.cpu_gate_seconds
        return {'cpu_gate_time': {'seconds': round(seconds, 1), 'limit_seconds': limit}}

    async def _repeat_with_memory(self, source, stem, escalated):
        """(the result, None) of a preflight with CPU_GATE_RETRY_MEMORY, or (None, why) when it had no
        sandbox: no turn (large_gate_slot), or one that did not start or failed. The first run settled that
        the candidate is ungraded for a cause of ours, so that never ends the episode, and none of the
        repeat's time, its waits included, is the model's."""
        clock = episode_clock.CLOCK.get()
        mark = clock.mark() if clock is not None else None
        try:
            async with large_gate_slot():
                result = await self._run_cpu_gate(source, stem, escalated, CPU_GATE_RETRY_MEMORY)
        except SandboxInfrastructureError as error:
            result, problem = None, str(error)
        else:
            problem = (f'exit {result.returncode}: {result.stderr[-2500:]}' if result.returncode in SANDBOX_START_EXITS
                       else None)
        finally:
            if mark is not None:
                clock.exclude_since('cpu_gate_memory_retry', mark)
        if problem:
            print(f'{stem}: no {CPU_GATE_RETRY_MEMORY} repeat of the CPU gate: {problem[-500:]}', flush=True)
            return None, problem
        return result, None

    async def _run_cpu_gate(self, source, stem, escalated=False, memory=CPU_GATE_MEMORY):
        """One trusted CPU preflight in a fresh sandbox; a timeout is returned as exit 124. An escalated
        run has ESCALATION_SECONDS instead of the budget and at least ESCALATION_CPUS (_gate_cpus)."""
        seconds = ESCALATION_SECONDS if escalated else self.cpu_gate_seconds
        cpus = self._gate_cpus(escalated)
        runtime = self.execution_runtime
        if cpus is not None and runtime.get('backend') == 'enroot':
            runtime = {**runtime, 'sandbox_cpus': cpus}
        cpus = cpus or 4  # Docker: a runtime without a CPU count, as before
        timing, env, checked, overflow = {'call_start': time.time()}, None, None, None
        argv = ['docker', 'run', '--rm', '-i', '--runtime=runc', '--network=none',
                '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                '--user=65534:65534', f'--memory={memory}', f'--cpus={cpus}', '--pids-limit=256',
                '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
                '--tmpfs', '/workspace:rw,exec,size=2g,mode=1777',
                '--tmpfs', '/tmp:rw,exec,size=2g,mode=1777', '--entrypoint', '/bin/sh',
                self.image, '-c', f'mkdir /workspace/cargo; cp -r /opt/cargo/registry /workspace/cargo/; timeout -k 2 {seconds} python /opt/cpu_gate.py --gate']
        try:
            try:
                if runtime['backend'] == 'enroot':
                    env = make_environment(self.image, task=self.task, runtime=runtime,
                            log_dir=stem.with_suffix('.sandbox'), memory=memory, workspace_size='2g',
                            command_timeout=seconds, shape=self.shape)
                    async with env:
                        checked = await env.request('cpu_gate', source=source)
                    timing['exit_done'] = time.time()
                    if checked['truncated']:
                        raise CheckerOutputOverflow(
                            {key: checked.get(key) for key in ('stdout_bytes', 'stdout_limit',
                                                                'stderr_bytes', 'stderr_limit')},
                            checked['stdout'], checked['stderr'])
                    stderr, marks = split_gate_timing(checked['stderr'])
                    timing.update(marks)
                    code = 124 if checked['timed_out'] else checked['exit_code']
                    marks = getattr(env, 'timing', None)
                    killed = budget_kill(code, {**(marks if isinstance(marks, dict) else {}), **timing},
                                         seconds)
                    # The CPU-time limit ending the checks at the budget is a timeout, like the
                    # wall-clock one: exit 124, which is cpu_check_budget_exceeded.
                    result = subprocess.CompletedProcess([], 124 if killed else code,
                        checked['stdout'].decode(errors='replace'), stderr)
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
                            # explains). The OOM path retries it once, as a MemoryError.
                            result.memory_kill = {'exit_code': code, 'oom_kills': checked.get('oom_kills'),
                                                  'memory_limit': memory}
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
            elapsed = gate_seconds(self._write_gate_timing(stem, timing, env, checked))
        if overflow is not None:
            overflow.gate_seconds, overflow.limit_seconds = elapsed, seconds
            raise overflow
        result.gate_seconds, result.limit_seconds = elapsed, seconds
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
