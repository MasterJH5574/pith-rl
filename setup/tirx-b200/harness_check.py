"""Model-accessible CPU checks. Run inside the disposable episode container."""
import os
import sys

# The model's command runs the check in a child process, so that a check that is killed (the sandbox's memory or
# CPU-time limit) or stopped (a `timeout` around it) still ends in the JSON result: supervise() returns in the
# child, and in this process only when the child was killed; __main__ then prints ended(ENDED). The process does
# nothing else and has imported nothing yet, so it is the smaller of the two when memory runs out. The CPU gate
# and run_kernel import this file and are not affected.
ENDED = None        # how the child ended, in the process that outlived it
PRINTED = None      # in the child: a pipe that main writes to once the result is printed

# Where a running check is. A check that is stopped cannot say it, so its process keeps it in a file in memory of the
# process that outlives it (supervise's, cpu_gate.main's), which reads it when the check was stopped and shortly before the
# sandbox's limit, whose kill nothing outlives: 24 commands of three runs (340 minutes) ended with only "stopped after N s".
# At PLACE_OFFSET one line of JSON: the kernel file, the check and its step (at); before and behind it what NumSim says of
# its simulation (tirx_harness/numsim/position.py has the layout). The kernel's own Python can write to the file, so only
# numbers and the texts below are shown from it.
PLACE = None        # its file descriptor
PLACE_FILE = 'NUMSIM_POSITION_FILE'
PLACE_OFFSET, LINES_OFFSET = 8192, 16384
AT = {}             # in the check's process: what it wrote last
STEPS_SAID = {
    'loading': 'was loading the kernel, which traces it',
    'preparing': 'had loaded the kernel and was preparing the check',
    'compiling': 'was compiling the kernel to CUDA and PTX',
    'building': 'was generating and compiling the program that simulates the kernel',
    'simulating': 'was simulating the kernel',
    'simulated': 'had simulated the kernel and was working on the result'}
POSITION = '; the last recorded position is {places}'
POSITIONS = '; the last recorded positions are {places}'
POSITIONS_SOME = '; among the last recorded positions are {places}'
POSITIONS_SHOWN = 3
LOOPS_KEPT = 4      # position.rs keeps so many loops of a place, the innermost
# A check says where it is this long before the sandbox's limit, and again each PLACE_AGAIN seconds: the limit moves on
# while a GPU tool of the same command waits or runs.
PLACE_BEFORE, PLACE_AGAIN = 5, 60
PLACE_LINE = '{tool}: {seconds:.0f} s after it started, {check} {place}'


def keep_place():
    """Make the file, in the process that outlives the check."""
    global PLACE
    try:
        PLACE = os.memfd_create('check-place')
        os.environ[PLACE_FILE] = f'/proc/{os.getpid()}/fd/{PLACE}'
    except (AttributeError, OSError):
        PLACE = None


def at(step, fresh=False, **facts):
    """Record the step that the check begins, or a new fact of the same step. fresh: it begins again."""
    if PLACE is None:
        return
    import json
    fresh = fresh or step != AT.get('step')
    if fresh:
        AT.pop('line', None)
    AT.update(facts, step=step)
    line = json.dumps(AT).encode() + b'\n'
    try:
        if fresh:
            os.pwrite(PLACE, b'\n', 0)  # what NumSim said is of the step before
        if len(line) <= LINES_OFFSET - PLACE_OFFSET:
            os.pwrite(PLACE, line, PLACE_OFFSET)
    except OSError:
        pass


def place():
    """{'tool', 'check', 'said'} of the running check: said goes after its name, without a full stop. None if unknown."""
    import json

    def part(offset):
        try:
            found = json.loads(os.pread(PLACE, PLACE_OFFSET, offset).partition(b'\n')[0])
        except ValueError:
            return {}
        return found if isinstance(found, dict) else {}
    try:
        kept, engine = part(PLACE_OFFSET), part(0)
        step, check = kept.get('step'), kept.get('check')
        tool = kept.get('tool', check)  # the CPU gate has none
        if step not in STEPS_SAID or not {tool, check} <= {'dump', 'synccheck', 'racecheck', 'numsim', 'probe'}:
            return None
        places = []
        if step == 'loading' and type(kept.get('line')) is int:
            places = [f'line {kept["line"]}']
        elif step == 'preparing':
            step = ('building' if engine.get('building') else 'simulating' if 'on' in engine
                    else 'simulated' if engine.get('ended') else step)
            places = simulated_places(engine.get('on') or [], kept.get('iterations') is True)
        shown = places[:POSITIONS_SHOWN]
        text = (POSITION if len(places) == 1 else POSITIONS if places == shown else POSITIONS_SOME).format(
            places=_listed(shown)) if places else ''
        return {'tool': tool, 'check': check, 'said': STEPS_SAID[step] + text}
    except Exception:  # the kernel's own Python can write the file
        return None


def _listed(words):
    return ' and '.join(filter(None, (', '.join(words[:-1]), words[-1])))


def simulated_places(on, iterations):
    """The places of the simulator's workers in the kernel file, the most frequent first. iterations: the simulated
    loops are the kernel's own, so their iterations are."""
    import struct
    count = struct.unpack('I', os.pread(PLACE, 4, LINES_OFFSET).ljust(4, b'\0'))[0]

    def lines(operation):
        if type(operation) is not int or not 0 <= operation < count:
            return 0, 0
        return struct.unpack('2I', os.pread(PLACE, 8, LINES_OFFSET + 4 + 8 * operation).ljust(8, b'\0'))
    found = {}
    for operation, loops in on:
        line, call = lines(operation)
        if line:
            known = [(lines(site)[0], int(iteration)) for site, iteration in loops]
            key = (line, call, len(loops) == LOOPS_KEPT, tuple(one for one, _ in known if one))
            found.setdefault(key, []).append([iteration for one, iteration in known if one])
    said = []
    for (line, call, cut, sites), seen in sorted(found.items(), key=lambda one: (-len(one[1]), one[0])):
        notes = [f'called at line {call}'] if call else []
        if sites:
            many = 's' * (len(sites) > 1)
            text = f'{"innermost " * cut}loop{many} at line{many} {_listed([str(site) for site in sites])}'
            if iterations:
                ranges = [f'{min(one)}' if min(one) == max(one) else f'{min(one)} to {max(one)}' for one in zip(*seen)]
                many = 's' * (len(sites) > 1 or ' ' in ranges[0])
                text += f', iteration{many} {_listed(ranges)} counting from 0'
            notes.append(text)
        said.append(f'line {line}' + (f' ({"; ".join(notes)})' if notes else ''))
    return said


def say_place_before(limit, say):
    """Call say() PLACE_BEFORE seconds before the end that the environment variable `limit` gives, and every PLACE_AGAIN
    seconds after it. Returns what stops that."""
    import signal
    import time
    try:
        left = float(os.environ.get(limit, '').split()[1]) - time.time()
    except (IndexError, ValueError):  # no limit is known
        return lambda: None
    try:
        before = signal.signal(signal.SIGALRM, lambda signum, frame: say())
    except ValueError:  # not the main thread
        return lambda: None
    # Not siginterrupt(False): say would then run only after the wait for the check's process.
    signal.setitimer(signal.ITIMER_REAL, max(.1, left - PLACE_BEFORE), PLACE_AGAIN)

    def stop():
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
    return stop


def progress_stream():
    """A file descriptor for progress lines, or None: stderr, unless it is stdout's own file (2>&1), where the lines
    would break a JSON reader, or /dev/null. Then the first other stderr of the processes that started this
    one: the command's shell, whose stderr the sandbox captures."""
    def usable(fd):
        found, out, null = os.fstat(fd), os.fstat(1), os.stat(os.devnull)
        return (found.st_dev, found.st_ino) not in ((out.st_dev, out.st_ino), (null.st_dev, null.st_ino))
    try:
        if usable(2):
            return 2
        pid = os.getppid()
        while pid:  # the sandbox runs the command's shell as process 1
            fd = os.open(f'/proc/{pid}/fd/2', os.O_WRONLY | os.O_APPEND | os.O_NONBLOCK | os.O_NOCTTY)
            if usable(fd):
                return fd
            os.close(fd)
            with open(f'/proc/{pid}/stat') as stat:
                pid = int(stat.read().rsplit(')', 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


def supervise():
    global ENDED, PRINTED
    import signal
    import time
    begun, clock, parent = time.time(), time.monotonic(), os.getpid()
    reader, writer = os.pipe()
    keep_place()
    try:
        child = os.fork()
    except OSError:  # no process to spare: as without it
        return
    if child == 0:
        import ctypes
        os.close(reader)
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG: a check never outlives its command
        if os.getppid() != parent:
            os._exit(1)
        PRINTED = writer
        return
    os.close(writer)
    stops = []

    def stop(signum, frame):
        stops.append(signum)
        os.kill(child, signal.SIGKILL)
    handled = [s for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP) if signal.getsignal(s) != signal.SIG_IGN]
    for signum in handled:
        signal.signal(signum, stop)

    def say():
        where = place()
        stream = where and progress_stream()
        if stream is not None:
            try:
                os.write(stream, (PLACE_LINE.format(tool=where['tool'], seconds=time.monotonic() - clock,
                                                    check=where['check'], place=where['said']) + '\n').encode())
            except OSError:
                pass
    quiet = say_place_before('TIRX_COMMAND_LIMIT', say)
    _, status, usage = os.wait4(child, 0)
    quiet()
    for signum in handled:
        signal.signal(signum, signal.SIG_IGN)
    if os.WIFEXITED(status):
        os._exit(os.WEXITSTATUS(status))
    signum = stops[0] if stops else os.WTERMSIG(status)
    if os.read(reader, 1):
        end_by(signum)
    ENDED = {'signal': signum, 'stopped': bool(stops) or signum in handled, 'begun': begun,
             'seconds': time.monotonic() - clock, 'cpu_seconds': usage.ru_utime + usage.ru_stime,
             'memory_bytes': usage.ru_maxrss * 1024}


def end_by(signum):
    """End this process as the signal does, so the command's exit status is what it is without supervise."""
    import signal
    try:
        sys.stdout.flush()
    except OSError:  # nobody reads the output any more
        pass
    if signum != signal.SIGKILL:
        signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)
    os._exit(128 + signum)


if __name__ == '__main__':
    supervise()

import argparse
import ast
import builtins
import contextlib
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import signal
import tempfile
import threading
import time
import traceback

import check_record
import endless_iteration
from endless_iteration import (EXPRESSION_CAUSE, EXPRESSION_NODES, EXPRESSION_SECONDS, EXPRESSION_SHOWN, REBUILT_VALUE,
                               largest_expression, location_lines)
from check_record import Kernel, called_from, clip, outcome, say, statement
from factory_contract import load_kernel, validate
from checker_compat import CheckerUnsupportedError, normalize_for_checks, checked_loop_form, data_independent, representative_check

# The task files (setup/tirx-b200/tasks/<TIRX_TASK>.json, mounted into the task's sandboxes): the only
# place a check reads anything about the task from.
TASKS = Path('/opt/tirx-tasks')



# What an engine error proves, by the type that the engine gives it (tirx-harness, engine-rs executor.rs error_types!; details.error_type
# of a finding of kind oob or engine_error). An error without a type proves nothing: the check did not finish. So does a type that is
# not here ('unclassified'), and test_harness_messages fails until it is placed. The classes are finding_class's.
ERROR_TYPES = {
    # The access leaves its parameter, the array it names, or the CTA's whole shared memory (GPU: illegal address, 700).
    'outside_memory': 'proven', 'outside_array': 'proven', 'null_address': 'proven', 'outside_shared_memory': 'proven',
    # Inside the CTA's shared memory but in no declared view: only the engine's own bookkeeping of views rejects it.
    'outside_declared_views': 'unproven',
    # Outside the extent of a tvm_access_ptr, which the engine tests before the buffer's own bound: whether the access also
    # leaves the buffer is not known.
    'outside_declared_range': 'unfinished',
    'address_overflow': 'unfinished',  # the arithmetic of an address left the engine's integers
    # Outside tensor memory, the cluster or what a TensorMap declares: not decided, no B200 test shows what each of these does.
    'outside_tmem': 'unfinished', 'outside_tmem_region': 'unfinished', 'outside_cluster': 'unfinished', 'outside_tensor_map': 'unfinished',
    'misaligned_load': 'proven', 'misaligned_store': 'proven',  # PTX ISA: an address must be a multiple of the access size
    # Not decided: no B200 test shows that each of these faults.
    'misaligned_atomic': 'unfinished', 'misaligned_copy': 'unfinished', 'misaligned_matrix_row': 'unfinished',
    'misaligned_barrier': 'unfinished', 'misaligned_cache_range': 'unfinished', 'misaligned_descriptor': 'unfinished',
    'misaligned_tensor_map': 'unfinished', 'misaligned_tma': 'unfinished', 'misaligned_tma_box': 'unfinished',
    'misaligned_tmem': 'unfinished', 'misaligned_view': 'unfinished',
    'tmem_not_allocated': 'unfinished', 'scale_copies_differ': 'unfinished',
    # An instruction descriptor that PTX ISA 9.5 does not define for sm_100a: a reserved bit or format, a scale type other than UE8M0
    # (Tables 48, 51 and 52), a scale-input-d above 15 (section 9.7.18.10.10.1).
    'invalid_descriptor': 'proven',
}


# Finding kinds the checker reports for its own failure or an execution it could not classify, never as
# evidence about the kernel: at any level, like an engine_error without a proven type, they mean the
# check did not finish (finding_class 'unfinished'; checker_execution without a proven defect). tirx-harness 0f9c751: numsim/checker_report.py adds
# native_execution_error for an error verdict without a typed finding, and execution_error for an engine
# error without a kind; engine-rs executor.rs engine_error_kind names a Rust panic in a polled warp
# (warp_panicked), an executor worker failure (worker_failed), the engine's own warp-task bookkeeping
# (duplicate_warp_id, warp_outside_topology) and its configured loop-iteration budget
# (native_loop_iteration_limit: a budget, not proof that the loop never ends). poll_limit,
# transition_limit, analysis_incomplete and choice_prefix_replay_divergence are limits or replay faults of
# the checker wherever one reaches a report. memory_error and address_space_error (MemoryError,
# AddressSpaceError) each mix kernel faults (a write to a read-only input, a cross-cluster shared access)
# with the engine's internal ones (allocation bookkeeping, length mismatches), and the kind alone does not
# tell which. value_analysis_incomplete (numsim value_analysis.py): the value analysis could not settle a
# value. lane_order_not_covered (checker_runner.py): the kernel ran to its end with the two sides of a waiting branch in turns, and
# other orders were not checked.
CHECKER_SIDE_KINDS = frozenset({
    'engine_error', 'native_execution_error', 'execution_error', 'warp_panicked', 'worker_failed',
    'duplicate_warp_id', 'warp_outside_topology', 'native_loop_iteration_limit', 'poll_limit',
    'transition_limit', 'analysis_incomplete', 'choice_prefix_replay_divergence', 'memory_error',
    'address_space_error', 'value_analysis_incomplete', 'lane_order_not_covered'})


# Finding kinds that never prove a defect, at any level: the checker's review-level reports (the kernel is
# rejected only on proof). uninitialized_read flags a read of bytes nothing wrote, which correct kernels do
# and discard (padding rows of an M=128 MMA fed 64 valid rows, tcgen05.ld .x64 over unwritten columns, a
# vector over-read of padding); alias_stale_read flags a buffer read under a new name (a dtype .view());
# tmem_lifetime_review asks for review of a TMEM lifetime. 2026-12-18 false-reject audit
# (pith-rl/false-reject-audit). schedule_dependent_atomic_value (numsim value_analysis.py) says an atomic's
# returned value or accumulated result may depend on the schedule, as split accumulations with atomics do
# by design; it proves no defect, and the GPU tests settle the result. No check reports it today; if one did at error
# level, every such check would end without a verdict (diagnostic).
REVIEW_KINDS = frozenset({'uninitialized_read', 'alias_stale_read', 'tmem_lifetime_review',
                          'schedule_dependent_atomic_value'})
# Umbrella kinds whose finding wraps another error as text, so the kind does not say which side it is on:
# completion_source_* (a completion source's operation failed, or was not quiescent at exit) and
# synchronization_collective_publication.
UMBRELLA_KIND = re.compile(r'completion_source_\w*|synchronization_collective_publication')
# The kinds of the NumSim engine (tirx-harness 0f9c751, every kind its kind functions, Python bridges and
# Python modules name: rl/numsim_finding_kinds.py; examples/tirx_agent/testdata/numsim_kinds.json) fall in
# exactly one of PROVEN_KINDS, ENGINE_INTERNAL_KINDS, REVIEW_KINDS, UMBRELLA_KIND, CHECKER_SIDE_KINDS,
# ENGINE_LIMIT_KINDS and GENERIC_KINDS (test_harness_messages checks it); the rest name the parts of a
# finding (effects, limits, scopes, source spans). examples/tirx_agent/testdata/numsim_kind_classes.tsv
# gives, for each kind of PROVEN_KINDS and ENGINE_INTERNAL_KINDS, where the engine emits it and why it is
# in its list. A false reject is worse than a false accept: a kind is proven only when its emit site shows
# a defect of the kernel, and an unsure one is not.
# PROVEN_KINDS: the error-level kinds that prove a defect of the kernel. oob and engine_error are proven
# only as finding_class says. An error-level kind in no list is unclassified: the check did not finish, and
# the kind is recorded (diagnostic's unclassified_finding_kinds).
PROVEN_KINDS = frozenset({
    'cluster_barrier_early_arrival', 'data_race', 'invalid_launch', 'mbarrier_causal_already_initialized',
    'mbarrier_causal_use_before_init', 'mbarrier_invalid_expected_arrivals',
    'mbarrier_local_arrive_remote_address', 'mbarrier_reinit_before_consumption', 'mbarrier_reinit_while_active',
    'mbarrier_reinit_without_inval', 'mbarrier_transaction_over_delivery', 'mbarrier_use_before_init',
    'named_barrier_contract_mismatch', 'named_barrier_invalid_expected_arrivals', 'oob', 'ptx_contract_violation',
    'setmaxnreg_incomplete_warpgroup', 'setmaxnreg_invalid_count', 'setmaxnreg_invalid_direction',
    'setmaxnreg_missing_warpgroup_sync', 'setmaxnreg_partial_warp_participation', 'signal_protocol_error',
    'synchronization_contract_mismatch', 'tcgen_alloc_after_relinquish', 'tcgen_cta_group_mismatch',
    'tcgen_deallocation_mismatch', 'tcgen_invalid_columns', 'tcgen_invalid_cta_group',
    'tcgen_live_allocations_at_exit', 'tcgen_missing_peer_cta', 'tcgen_partial_warp_participation',
    'tma_shared_address_misaligned', 'tmem_access_out_of_bounds', 'tmem_access_outside_live_allocation',
    'warp_collective_divergence'})
# Typed kinds whose emit site does not prove a defect of the kernel: the engine's own bookkeeping
# disagreeing with itself, a program the engine cannot prove clean (schedule-dependent, or resting on its
# causal model being complete), a blocking operation (a deadlock, a full register pool or TMEM) the engine
# stops on where the hardware would wait, or an engine rule PTX does not state. The check did not finish,
# and the GPU tests settle the kernel: a real hang there is kernel_timeout, -1.
ENGINE_INTERNAL_KINDS = frozenset({
    'aligned_sync_contract_mismatch', 'async_group_issuer_violation', 'cluster_barrier_context_mismatch',
    'cluster_barrier_contract_mismatch', 'cluster_barrier_duplicate_wait', 'cluster_barrier_generation_overflow',
    'cluster_barrier_partial_warp', 'cluster_barrier_rearrival_without_wait',
    'cluster_barrier_resume_before_completion', 'cluster_barrier_resume_without_registration',
    'cluster_barrier_unexpected_participant', 'cluster_barrier_wait_before_arrival', 'deadlock',
    'elect_sync_named_barrier', 'fixed_sync_nonconfluent', 'fixed_sync_protocol_error', 'full_cta_aligned_control',
    'mbarrier_acquire_before_completion', 'mbarrier_arrival_overflow', 'mbarrier_arrive_before_consumption',
    'mbarrier_causal_completion_token_stale', 'mbarrier_causal_reinitialize_generation_mismatch',
    'mbarrier_causal_reinitialize_with_outstanding_completions', 'mbarrier_completion_after_generation_complete',
    'mbarrier_counter_overflow', 'mbarrier_duplicate_arrival_target', 'mbarrier_duplicate_waiter',
    'mbarrier_expect_tx_before_consumption', 'mbarrier_generation_already_consumed',
    'mbarrier_generation_overflow', 'mbarrier_generation_release_missing', 'mbarrier_init_not_happens_before_use',
    'mbarrier_invalid_phase', 'mbarrier_invalid_state_token', 'mbarrier_invalidate_with_outstanding_work',
    'mbarrier_prior_generation_consumption_not_happens_before', 'mbarrier_prior_generation_missing',
    'mbarrier_prior_generation_not_consumed', 'mbarrier_stale_completion', 'named_barrier_arrival_overflow',
    'named_barrier_counter_overflow', 'named_barrier_duplicate_contribution', 'named_barrier_generation_overflow',
    'named_barrier_invalid_arrival_count', 'named_barrier_resume_without_registration',
    'register_oversubscription', 'scope_mismatch', 'setmaxnreg_context_mismatch', 'setmaxnreg_divergence',
    'setmaxnreg_pool_deadlock', 'setmaxnreg_sequence_mismatch', 'setmaxnreg_sequence_overflow',
    'sync_causality_duplicate_participant', 'synchronization_duplicate_arrival',
    'synchronization_duplicate_contribution', 'synchronization_duplicate_waiter',
    'synchronization_empty_participant_set', 'synchronization_invalid_warpgroup_width',
    'synchronization_key_scope_mismatch', 'synchronization_not_a_participant',
    'synchronization_phase_already_armed', 'synchronization_phase_already_complete',
    'synchronization_phase_not_armed', 'synchronization_phase_out_of_order',
    'synchronization_transaction_overflow', 'synchronization_undefined_occurrence',
    'tcgen_allocation_size_increase', 'tcgen_allocation_unavailable', 'tcgen_collective_argument_mismatch',
    'tmem_access_invalid_target', 'tmem_access_range_overflow'})
# The engine's own state or capacity, not the kernel's: a lifecycle state it lost (*_state_missing), its
# causality clocks, completion tokens, epochs and retained generation window running out, or a warp
# it does not know. The check did not finish.
ENGINE_LIMIT_KINDS = frozenset({
    'barrier_generation_release_retired', 'mbarrier_causal_completion_token_space_exhausted',
    'mbarrier_causal_completion_token_unknown', 'mbarrier_causal_epoch_overflow',
    'mbarrier_completion_token_space_exhausted', 'mbarrier_future_completion_not_bufferable',
    'mbarrier_unknown_completion_token', 'sync_causality_clock_dimension_mismatch', 'sync_causality_clock_overflow',
    'sync_causality_invalid_warp', 'tcgen_lifecycle_state_missing', 'tmem_access_lifecycle_state_missing'})
# The kinds checker_report.py gives a finding that names none, or an advisory without a type: they say
# nothing about the kernel. At error level the check did not finish.
GENERIC_KINDS = frozenset({
    'native_advisory', 'native_advisory_untyped', 'physical_race', 'protocol_error', 'sync_protocol_error'})


# Operations that use the addresses of lanes 0-7 only, or not of every lane (past_shared_end).
MATRIX_OPS = ('tirx.ptx.ldmatrix', 'tirx.ptx.stmatrix', 'tirx.ptx_legacy.ldmatrix', 'tirx.ptx_legacy.stmatrix')


def past_shared_end(details):
    """Whether an error of type outside_shared_memory, by its recorded facts, proves an access past the end of the CTA's shared
    memory. The end is that of the whole allocation, not of a view, and no memory of the kernel is there, whether or not the GPU
    faults. But some operations only resolve the address: a tensor's declaration, which has no operation name, isspacep and the
    encoding of a matrix descriptor. And ldmatrix and stmatrix take 8 row addresses per matrix, from lanes 0-7 for .x1 and 0-15
    for .x2, while the engine also resolves those of the other lanes, which PTX lets be anything after sm_75."""
    op = ((details.get('operation') or {}).get('source') or {}).get('op_name') or ''
    if not op or 'isspacep' in op or op.endswith('.tcgen05_encode_matrix_descriptor'):
        return False
    return not op.startswith(MATRIX_OPS) or details.get('lane') in range(8)


def finding_class(finding):
    """One finding's class: 'proven' (it proves a defect of the kernel), 'unproven' (a possible issue that
    proves none: review level, REVIEW_KINDS, umbrella kinds), 'unfinished' (the checker could not finish: an
    incomplete-level finding, a CHECKER_SIDE_KINDS finding at any level) or 'unclassified' (an error-level kind or
    type in no list, which counts as unfinished). An oob or engine_error has the class of its type (ERROR_TYPES; of
    outside_shared_memory past_shared_end decides too), and without a type it is unfinished."""
    # A finding without a status is error level, as checker_report.py gives every finding one.
    kind, status = str(finding.get('kind') or ''), finding.get('status', 'error')
    details = finding.get('details') if isinstance(finding.get('details'), dict) else {}
    if kind in ('oob', 'engine_error') and status == 'error':
        error_type = details.get('error_type')
        if error_type == 'outside_shared_memory' and not past_shared_end(details):
            return 'unfinished'
        return ERROR_TYPES.get(error_type, 'unclassified') if error_type else 'unfinished'
    if (status == 'incomplete' or kind in CHECKER_SIDE_KINDS or kind in ENGINE_LIMIT_KINDS
            or kind in ENGINE_INTERNAL_KINDS):
        return 'unfinished'
    if status != 'error' or kind in REVIEW_KINDS or UMBRELLA_KIND.fullmatch(kind):
        return 'unproven'
    if kind in GENERIC_KINDS:
        return 'unfinished'
    return 'proven' if kind in PROVEN_KINDS else 'unclassified'


def stopped_on_unproven(report):
    """Whether a check stopped on an error of which no finding proves a defect or is about the check itself."""
    return report.get('verdict') == 'error' and bool(report.get('findings')) and all(
        finding_class(f) == 'unproven' for f in report['findings'] if isinstance(f, dict))


def stopped_unproven(result):
    """Whether a check without a verdict stopped on an error of which no finding is about the check itself: each is a
    possible issue that proves nothing (diagnostic)."""
    return result.get('failure_kind') == 'checker_execution' and stopped_on_unproven(result.get('report') or {})


def proven_defect(finding):
    """Whether a finding proves the kernel defective (finding_class 'proven')."""
    return finding_class(finding) == 'proven'


def diagnostic(result):
    """Small, stable status ahead of full findings so truncation keeps the cause."""
    report = result.get('report', {})
    verdict = report.get('verdict')
    extra = {}
    if 'error' in result:
        kind = result.get('failure_kind', 'checker_execution')
    elif verdict == 'incomplete':
        kind = 'checker_unsupported'
    elif verdict in ('error', 'review'):
        # A check fails the kernel only on a finding that proves a defect. Without one, an error verdict means that the
        # checker stopped before the end, so the check has no verdict (checker_execution): it never passes. A review
        # verdict's check ran to its end and passes as a clean one does, unless a finding is unfinished or unclassified.
        # The proven findings are moved first and marked proven, so the gate's bounded output and the model's feedback
        # keep them; the verdict is the checker's.
        findings = [f for f in report.get('findings', []) if isinstance(f, dict)]
        classes = [finding_class(f) for f in findings]
        unclassified = sorted({str(f.get('kind')) for f, c in zip(findings, classes) if c == 'unclassified'})
        if unclassified:
            extra['unclassified_finding_kinds'] = unclassified
        if 'proven' in classes:
            kind = 'checker_findings'
            extra['proven_findings_total'] = classes.count('proven')
            for f, c in zip(findings, classes):
                if c == 'proven':
                    f['proven'] = True
            if isinstance(report.get('findings'), list):
                report['findings'] = ([f for f, c in zip(findings, classes) if c == 'proven']
                                      + [f for f, c in zip(findings, classes) if c != 'proven'])
        elif verdict == 'error' or any(c in ('unfinished', 'unclassified') for c in classes):
            kind = 'checker_execution'
        else:
            kind = None
    elif verdict not in (None, 'clean'):
        kind = 'checker_execution'
    elif report.get('ok') is False:
        kind = 'compile_error' if result['tool'] == 'dump' else 'numerical_mismatch'
    else:
        kind = None
    return {'status': 'passed' if kind is None else ('unsupported' if kind == 'checker_unsupported' else 'failed'),
            'stage': result.get('stage', result['tool']), 'failure_kind': kind, **extra}


# A fact the checker's own text does not state, added to the result the model's command prints
# (main); the CPU gate's results are unchanged.
INCOMPLETE = 'The CPU check did not reach a verdict on this kernel.'
# No file, so no kernel either: three NVFP4 commands whose own script had failed to write the file read INCOMPLETE.
NO_FILE = 'The file {path} does not exist (working directory: {cwd}), so no check ran.'
NO_FILE_STEP = 'No kernel was checked.'
# What each result of the model's own check (main) means, as facts; generic, nothing task-specific.
# The CPU gate's results carry none, and verdicts and exit codes do not depend on it.
NEXT_STEPS = {
    'source_contract': 'The error names the source rule that failed and, where it can be located, its line; '
                       'this has not reached GPU evaluation.',
    'trace_error': 'The check stopped at the trace stage, which loads the file and traces its kernel; no later step '
                   'ran.',
    'compile_error': 'Tracing succeeded; compiling the kernel to CUDA and PTX failed.',
    'checker_unsupported': 'The CPU analysis is incomplete, which is not evidence of a wrong result.',
    'checker_findings': 'The check failed because a finding proves a defect in the kernel.',
    'checker_execution': 'The check reached no verdict: it neither clears the kernel nor proves a defect.',
    'missing_file': NO_FILE_STEP,
    'out_of_bounds': "On the inputs of this case the kernel accessed memory outside a parameter, a thread's own array, the "
                     "CTA's shared memory or its tensor memory, which is an error in the kernel. numsim stopped there and compared no outputs.",
    'numerical_mismatch': 'The NumSim outputs differ from the expected outputs of the reported case; mismatches gives, '
                          'for each output, the failed elements per axis, a sample of them and, in still_initial, how '
                          'many of them hold the same bytes as before the launch, with what that means, and in '
                          'written_as_nan how many were written as NaN. numsim is a test you can use, on one case; '
                          'evaluate runs other cases on the GPU.',
}
# A tensor at a byte offset that its element size does not divide is reported as unsupported, although an access to it
# faults on the GPU, so the sentence for checker_unsupported does not fit. By the text, in both wordings: the exception
# is gone by then, and an image without MisalignedViewError has only the second one.
MISALIGNED_TENSOR = re.compile(r'\bmisaligned tensor: |\bbyte offset \d+ is not a multiple of the \d+-byte element\b')
MISALIGNED_TENSOR_STEP = ('The check did not run the kernel: a tensor starts at a byte offset that is not a multiple of '
                          'its element size. An access to such an element faults on the GPU.')
PASSED_STEP = 'This is a CPU result; evaluate also runs the GPU tests.'
# A check that passed with findings (a review verdict: diagnostic) says what they are.
PASSED_WITH_FINDINGS_STEP = ('The findings are observations that prove no defect; by themselves they fail neither this check '
                             'nor evaluate. ' + PASSED_STEP)


# The model's own check of a small test kernel (main's --entry NAME, never the CPU gate's or the GPU
# evaluation's): it skips the entry-name and parameter rules only.
TEST_KERNEL_STEP = (' To check a small test kernel with another name or other parameters, add --entry NAME (dump, '
                    'synccheck, racecheck and probe); that is not a check of the submission.')
# The rules (exploration_contract.RULES) whose refusal it follows.
ENTRY_RULES = {'no_export', 'export_value', 'export_twice', 'parameter_kinds', 'parameter_count', 'parameter_order'}
NOT_THE_SUBMISSION = ('--entry {name}: this result is for the test kernel {name}, not a check of the submission. '
                      "evaluate accepts only the task's own entry.")
NO_TEST_NUMSIM = ("numsim runs the task's own numerical case on the task's buffers, so it does not take --entry; use "
                  'dump, synccheck, racecheck or probe for a test kernel')


def checked_kernel(source, path=None):
    """The file that main checks, or that at path, for the records of its report."""
    if path is None:
        return Kernel(source, KERNEL_FILE, KERNEL_PATH, MBARRIERS)
    return Kernel(source, Path(path).name, None if Path(path).name == 'kernel.py' else os.path.realpath(path))


def stop_record(result, source=''):
    """check_record of a result; of a probe, of its last step that did not pass, which its reason is about."""
    report = result.get('report')
    if isinstance(report, dict) and isinstance(report.get('steps'), dict):
        return stop_record(last_not_passed(report) or {}, source)
    return check_record.check_record(result, checked_kernel(source), finding_class)


def misaligned_tensor(result):
    """Whether a check stopped at a misaligned tensor: numsim says so in its error, the other checkers in a finding, and
    a probe's reason is about its last step that did not pass."""
    report = result.get('report') if isinstance(result.get('report'), dict) else {}
    if isinstance(report.get('steps'), dict):
        return misaligned_tensor(last_not_passed(report) or {})
    findings = report.get('findings') or []
    texts = [result.get('error'), *(f.get('message') for f in findings if isinstance(f, dict))]
    return result.get('failure_kind') == 'checker_unsupported' and any(
        isinstance(text, str) and MISALIGNED_TENSOR.search(text) for text in texts)


def with_next_steps(result, entry=None, source=''):
    """The result with next_step on it and on each probe step (from its failure_kind, or what kept it from a
    verdict: stop_record), and reason on a step that the latter explains; entry: main's --entry."""
    report = result.get('report')
    if isinstance(report, dict) and isinstance(report.get('steps'), dict):
        report['steps'] = {name: with_next_steps(step, entry, source) for name, step in report['steps'].items()}
    if 'failure_kind' in result:
        found = (result['failure_kind'] is None and isinstance(report, dict)
                 and report.get('verdict') == 'review' and bool(report.get('findings')))
        stop = stop_record(result, source)
        result['next_step'] = (
            say(stop, 'stop') or race_next_step(result, source) or (MISALIGNED_TENSOR_STEP if misaligned_tensor(result) else None)
            or NEXT_STEPS.get(result['failure_kind'], PASSED_WITH_FINDINGS_STEP if found else PASSED_STEP))
        if say(stop, 'stop_reason') and result.get('tool') != 'probe' and 'error' not in result:
            result['reason'] = check_record.clip_sentences(' '.join(say(stop, 'stop_reason').split()), EXPLAINED_CHARS)
        if result.pop('entry_refused', False) and not entry:
            result['next_step'] += TEST_KERNEL_STEP
        say_compiler_answer(result)
    return result


# numsim's error for a tcgen05 access outside the tensor memory names a warp and no line (an MXFP8 episode searched the
# instruction encodings for two turns; the address had been overwritten in shared memory).
TMEM_OUTSIDE = re.compile(r'TMEM access columns \[\d+, \d+\) are outside \[0, \d+\)')
TMEM_ACCESSES = 'The error records no kernel.py line. The kernel names tcgen05 operations that access tensor memory at {lines}'
TMEM_SHOWN = 6


def tmem_accesses(error, source):
    """TMEM_ACCESSES for that error: the source lines with a tcgen05 ld, st, cp or mma, else None."""
    if not TMEM_OUTSIDE.search(error) or re.search(r'\bline \d+', error):
        return None
    lines = [f'line {n}: `{uncommented(line).strip()[:120]}`' for n, line in enumerate(source.splitlines(), 1)
             if re.search(r'\btcgen05\.(?:ld|st|cp|mma)\b', uncommented(line))]
    more = f' and {len(lines) - TMEM_SHOWN} more' if len(lines) > TMEM_SHOWN else ''
    return TMEM_ACCESSES.format(lines='; '.join(lines[:TMEM_SHOWN]) + more) if lines else None


def with_facts(result, source=''):
    """The result with INCOMPLETE (after the engine error it stopped at; what else kept it from a verdict in its place)
    appended to the error (or the report summary) of every failed or unsupported step whose analysis did not finish."""
    report = result.get('report')
    if isinstance(report, dict) and isinstance(report.get('steps'), dict):
        report['steps'] = {name: with_facts(step, source) for name, step in report['steps'].items()}
    if result.get('failure_kind') in ('checker_unsupported', 'checker_execution'):
        stop = stop_record(result, source)
        engine = say(stop, 'engine')
        fact = f'{engine}\n{INCOMPLETE}' if engine else say(stop, 'stop_note') or INCOMPLETE
        if isinstance(result.get('error'), str):
            result['error'] = '\n'.join(filter(None, [result['error'].rstrip(), tmem_accesses(result['error'], source), fact]))
        elif isinstance(report, dict) and isinstance(report.get('summary'), str):
            report['summary'] = report['summary'] + '. ' + fact
        elif result.get('tool') != 'probe':
            result['error'] = fact
    return result


# Loading a kernel runs its file, which traces the entry into a TIR function. Over 2,984 rollout
# kernels of v12o-v12q (2026-12-17, gate-resources/out/load-base), every load that finished took at
# most 82 s (p99 6 s) and grew the process's resident memory by at most 794 MB (p99 313 MB), with the
# Python imports it triggers. A load past TRACE_SECONDS or growing it past TRACE_BYTES does not
# finish (e.g. a star-unpacked buffer whose iteration never stops, which grows by about 37 MB/s): it
# ends as that kernel's trace_error. The GPU evaluation's prepare step runs the same load.
TRACE_SECONDS = 450
TRACE_BYTES = 2 * 1024**3
TRACE_POLL_SECONDS = 0.5
# The model's command says this often which line a slow load has reached: a command that its own time limit ended said
# only "loading the kernel".
LOADING_SECONDS = 20
LOADING = '{tool}: loading the kernel, which traces it, has taken {seconds:.0f} s so far; it is at {place}'


def running_frame(frame, path):
    """The innermost frame of the file `path` among frame and its callers, or None."""
    target = os.path.realpath(path)
    while frame is not None and os.path.realpath(frame.f_code.co_filename) != target:
        frame = frame.f_back
    return frame


def running_line(frame, path):
    """The innermost line of the file `path` that frame runs, as name:line and its text."""
    path, frame = Path(path), running_frame(frame, path)
    if frame is None:
        return f'code outside {path.name}'
    try:
        text = path.read_text().splitlines()[frame.f_lineno - 1].strip()[:160]
    except (OSError, ValueError, IndexError):
        text = ''
    return f'{path.name}:{frame.f_lineno}' + (f' `{text}`' if text else '')


class TraceLimitExceeded(RuntimeError):
    """The kernel's load (its file run and its entry traced) passed TRACE_SECONDS or TRACE_BYTES."""


class _TraceStop(BaseException):
    """Raised in the kernel's Python by bounded_load's poll: not an Exception, so the kernel's own
    `except Exception` cannot keep the load running; bounded_load re-raises it as TraceLimitExceeded."""


def resident_bytes():
    with open('/proc/self/statm') as statm:
        return int(statm.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')


def bounded_load(path, *, entry, parameters, seconds=None, memory=None):
    """load_kernel, raising TraceLimitExceeded once it has run TRACE_SECONDS or grown resident memory by
    more than TRACE_BYTES. A timer polls both; its signal handler raises in the kernel's Python, again on
    every later poll. Outside the main thread (no signals) it is load_kernel."""
    seconds = TRACE_SECONDS if seconds is None else seconds
    memory = TRACE_BYTES if memory is None else memory
    endless_iteration.install()
    if threading.current_thread() is not threading.main_thread():
        return load_kernel(path, entry=entry, parameters=parameters)
    started, base, active, noted, stops = time.monotonic(), resident_bytes(), [True], [0], []

    def poll(signum, frame):
        if not active[0]:
            return
        elapsed, grown = time.monotonic() - started, resident_bytes() - base
        if (elapsed > seconds or grown > memory) and endless_iteration.checking_frame(frame) is None:
            stops.append(_TraceStop(f'Loading the kernel did not finish: running {Path(path).name} and tracing `{entry}` ' + (
                f'took more than {seconds} s.' if elapsed > seconds else f'used more than {memory / 1024**3:g} GiB of memory.')))
            raise stops[-1]
        if PLACE is not None:
            inner = running_frame(frame, path)
            if inner is not None:
                at('loading', line=inner.f_lineno)
        if PROGRESS and elapsed >= noted[0] + LOADING_SECONDS:
            noted[0] = elapsed
            large = endless_iteration.checked_expression(frame) if PROGRESS.expression is None else None
            if large:
                PROGRESS.large_expression(*large)
            PROGRESS.line(LOADING.format(tool=PROGRESS.mode, seconds=elapsed, place=running_line(frame, path)))

    previous = signal.signal(signal.SIGALRM, poll)

    def stop_polling():
        active[0] = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)

    # Native calls interrupted by a poll restart (SA_RESTART); the handler runs at the next bytecode.
    signal.siginterrupt(signal.SIGALRM, False)
    signal.setitimer(signal.ITIMER_REAL, TRACE_POLL_SECONDS, TRACE_POLL_SECONDS)
    try:
        try:
            with large_expressions_refused():
                func = load_kernel(path, entry=entry, parameters=parameters)
        finally:
            stop_polling()
        if PROGRESS:
            PROGRESS.loaded()
        return func
    except (_TraceStop, Exception) as error:
        stop_polling()  # again, in case the poll fired before the first stop_polling took effect
        # The kernel's frames stay on the traceback: explain_trace names the line that was running. A stop raised in a
        # callback of a native call comes out of that call as a RuntimeError.
        if stops:
            raise TraceLimitExceeded(str(stops[0])).with_traceback(error.__traceback__) from None
        if isinstance(error, ExpressionTooLarge):  # as check_expression_size raises it after the load: no line of the load
            raise error.with_traceback(None) from None
        raise


class ExpressionTooLarge(RuntimeError):
    """An expression of the kernel, written out, has more than EXPRESSION_NODES operations."""


@contextlib.contextmanager
def large_expressions_refused():
    """While a kernel loads, check_expression_size runs before tirx_lite's own check of the finished kernel
    (@txl.kernel()'s last step). Up to tirx-kernels 813beeb that check visited a shared expression again at every use, so a
    kernel that is refused after the load might never get there (top_k_top_p 5486805.3178); from c4e9c3b on it visits one
    once, and this only refuses the kernel earlier. bounded_load does not stop that step: an exception in one of its
    callbacks makes tvm_ffi search every path from the root for the failing node, which takes 8 times as long for each
    doubling of the expression (11 s for 1,023 operations). With this limit the step ends by itself."""
    try:
        from tirx_kernels.tirx_lite import low_level_ir
        check = low_level_ir.check_low_level_ir
    except (ImportError, AttributeError):
        yield
        return

    def checked(value, **options):
        check_expression_size(value)
        return check(value, **options)
    low_level_ir.check_low_level_ir = checked
    try:
        yield
    finally:
        low_level_ir.check_low_level_ir = check


def check_expression_size(func):
    """Raise ExpressionTooLarge for a kernel no compiler run can finish. Any trouble of the walk itself
    lets the kernel through. The model's own check names an expression above EXPRESSION_SHOWN (PROGRESS)."""
    found = []
    try:
        from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
        size = largest_expression(post_order_nodes(func.body), limit=EXPRESSION_NODES, seconds=EXPRESSION_SECONDS,
                                  found=found)
        if PROGRESS and size is not None and EXPRESSION_SHOWN < size <= EXPRESSION_NODES:
            PROGRESS.large_expression(size, getattr(found[0], 'loc', None))
    except Exception:
        return
    if size is None:
        cut_short()
    if size is not None and size > EXPRESSION_NODES:
        raise ExpressionTooLarge(
            f'The kernel cannot be compiled: one expression has more than {EXPRESSION_NODES:,} operations once written '
            'out. ' + REBUILT_VALUE)


# A warp shuffle whose constant operand c leaves lanes without a partner runs and is accepted, but those lanes get
# their own value back; 7 of 20 GDN verify episodes passed 4, 7, 8 or 32 there, where the example has 31. The
# model's own check says so in `warnings`; no status, exit code or gate result depends on it. With .up and .down the lanes at
# the edge normally have no partner, so only a shuffle in which no lane has one is named (.up with c = 31).
WARNINGS = None     # main's list while the model's own check runs; None in the CPU gate
WARNINGS_SHOWN = 4
SHUFFLE_WARNING = ('{where}: shfl_sync.{mode} with operand c = {c}: a lane whose partner lane is {outside} receives its '
                   'own value back. In a 32-lane warp those are lanes {lanes} with b = {b}{more}.')
SHUFFLE_RULE = (' Bits 0-4 of c are the last lane index that may be read, not a width or a lane count; 31 allows the whole '
                'warp. See shfl_sync in /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/README.md.')
SHIFT_WARNING = ("{where}: shfl_sync.{mode} with operand c = {c} and b = {b}{more}: no lane receives another lane's value, "
                 'each gets its own back. For .{mode}, bits 0-4 of c are the {end} lane index that may be read; {whole} allows the whole warp.')
MORE_WARNINGS = '{count} more shfl_sync statements of this kind.'


def own_value_lanes(mode, b, c, mask):
    """The lanes of a full warp in `mask` that shfl.sync.bfly or .idx gives their own value because the lane they read
    is out of range (the PTX ISA's rule); none for a shuffle that reads no other lane."""
    b, clamp, segment, lanes = b & 31, c & 31, c >> 8 & 31, []
    for lane in range(32):
        source = lane ^ b if mode == 'bfly' else lane & segment | b & ~segment
        if mask >> lane & 1 and source != lane and source > (lane & segment | clamp & ~segment):
            lanes.append(lane)
    return lanes


def shifts_nothing(mode, b, c, mask):
    """Whether shfl.sync.up or .down by b lanes gives every lane of a full warp in `mask` its own value (the PTX ISA's
    rule): .up reads lane - b when it is >= the clamp, .down lane + b when it is <= the clamp."""
    b, clamp, segment = b & 31, c & 31, c >> 8 & 31
    limits = [(lane, lane & segment | clamp & ~segment) for lane in range(32) if mask >> lane & 1]
    return bool(b) and not any(lane - b >= limit if mode == 'up' else lane + b <= limit for lane, limit in limits)


def ranges(numbers):
    """'0-3, 9' for the sorted numbers [0, 1, 2, 3, 9]."""
    runs = []
    for number in numbers:
        if runs and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    return ', '.join(str(a) if a == b else f'{a}-{b}' for a, b in runs)


def shuffle_warnings(nodes, path, seconds=EXPRESSION_SECONDS, clock=time.monotonic):
    """SHUFFLE_WARNING for each kernel statement among IR `nodes` whose constant operands leave lanes their own value; None
    when the walk takes more than `seconds`."""
    started, found, target = clock(), {}, os.path.realpath(str(path))
    for number, node in enumerate(nodes):
        if number % 1024 == 0 and clock() - started > seconds:
            return None
        if getattr(getattr(node, 'op', None), 'name', None) != 'tirx.ptx.shfl_sync':
            continue
        # (destination, source, b, c, membermask, mode, type, ...)
        operands = [getattr(arg, 'value', None) for arg in node.args]
        b, c, mask, mode = *operands[2:5], str(operands[5])
        if mode not in ('bfly', 'idx', 'up', 'down') or not all(isinstance(value, int) for value in (b, c, mask)):
            continue
        shift = mode in ('up', 'down')
        lanes = shifts_nothing(mode, b, c, mask) if shift else own_value_lanes(mode, b, c, mask)
        if not lanes:
            continue
        line, *callers = location_lines(getattr(node, 'loc', None), target) or [None]
        cases, called = found.setdefault((line, mode, c), ({}, {}))
        cases.setdefault(b, lanes)
        called.update(dict.fromkeys(callers[:1]))
    texts, rule = [], SHUFFLE_RULE
    for (line, mode, c), (cases, called) in found.items():
        (b, lanes), *others = cases.items()
        where = f'kernel.py:{line}' if line else 'kernel.py'
        where += called_from(called)
        outside = 'outside its segment or above the clamp' if c >> 8 & 31 else f'above {c & 31}'
        more = f' (and others with b = {", ".join(str(other) for other, _ in others)})' if others else ''
        if mode in ('up', 'down'):
            end, whole = ('lowest', 0) if mode == 'up' else ('highest', 31)
            texts.append(SHIFT_WARNING.format(where=where, mode=mode, b=b, more=more, c=c, end=end, whole=whole))
            continue
        texts.append(SHUFFLE_WARNING.format(where=where, mode=mode, c=c, b=b, lanes=ranges(lanes), outside=outside,
                                            more=more) + rule)
        rule = ''
    if len(texts) > WARNINGS_SHOWN:
        texts[WARNINGS_SHOWN:] = [MORE_WARNINGS.format(count=len(texts) - WARNINGS_SHOWN)]
    return texts


def note_warnings(func, path):
    """Put the traced kernel's warnings in main's list. Any trouble of the walk itself leaves none."""
    if WARNINGS is None:
        return
    try:
        from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
        found = shuffle_warnings(post_order_nodes(func.body), path)
        WARNINGS[:] = found or []
    except Exception:
        found = None
    if found is None:
        cut_short()


# Two calls that tracing accepts and code generation cannot turn into CUDA code. The model's own checks refuse them as a
# trace error with the line, before a checker runs; the CPU gate and the GPU evaluation judge such a kernel as before.
RAW_PTX = ('line {line}: `{code}`: {name} is the name of an entry of the PTX instruction table, not an instruction with its '
           'modifiers. Tracing accepts this form without a check, and it cannot be compiled. An instruction is written '
           'txl.ptx["<PTX instruction>"](operands...), or with a dot for each modifier.')
NO_CUDA_CODE = ('line {line}: `{code}`: the installed TIRx compiler could not generate CUDA code for the operation {op}{others} '
                'in this kernel.')
UNRESOLVED_CALL = re.compile(r'Unresolved call ir\.Op\([^\n]*?name="([\w.]+)"')


class NotCompilable(ValueError):
    """A call of the kernel that code generation cannot compile (RAW_PTX, NO_CUDA_CODE)."""


def raw_ptx(node):
    """Whether an IR node is a call of a PTX table entry without the modifier strings that end every call txl.ptx makes."""
    name = str(getattr(getattr(node, 'op', None), 'name', ''))
    if not name.startswith('tirx.ptx.'):
        return False
    from tvm_tirx.backend.cuda.ptx.table import TABLE
    entry = TABLE.get(name.removeprefix('tirx.ptx.'))
    if entry is None:
        return False
    ending = list(node.args)[-(len(entry.slots) + 1):]
    return len(ending) <= len(entry.slots) or not all(isinstance(getattr(arg, 'value', None), str) for arg in ending)


def refuse_uncompilable(func, path, source):
    """Raise NotCompilable, in the model's own check, for a call of the traced kernel that cannot be compiled. Trouble of
    the search, or a call without a kernel line, lets the kernel through to the checks and the compiler."""
    if WARNINGS is None:
        return
    refused = None
    try:
        from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
        nodes = list(post_order_nodes(func.body))
        node, target, lines = next(filter(raw_ptx, nodes), None), os.path.realpath(str(path)), source.splitlines()
        if node is not None:
            line = location_lines(node.loc, target)[0]
            refused = RAW_PTX.format(line=line, code=uncommented(lines[line - 1]).strip()[:160],
                                     name=str(node.op.name).removeprefix('tirx.ptx.'))
        elif any(str(getattr(getattr(node, 'op', None), 'name', '')) == 'prim.fma' for node in nodes):
            try:  # a compiler that has CUDA code for it lets the kernel through
                compile_apart(func, path)
            except TVMCompileError as error:
                refused = unresolved_cause(source, str(error), only='prim.fma')
    except Exception:
        return
    if refused:
        raise NotCompilable(refused)


def unresolved_cause(source, message, only=None):
    """NO_CUDA_CODE for the operation that code generation could not resolve, at the kernel's calls of its name (an
    expression has no location of its own), else None."""
    found = UNRESOLVED_CALL.search(message)
    if not found or only not in (None, found[1]):
        return None
    name, lines = found[1].rsplit('.', 1)[-1], source.splitlines()
    calls = sorted({n.lineno for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute) and n.func.attr == name and isinstance(n.func.value, ast.Name)})
    if not calls:
        return None
    # Quoted without comments: cpu_gate searches the words of a compile error.
    return NO_CUDA_CODE.format(line=calls[0], code=uncommented(lines[calls[0] - 1]).strip()[:160], op=found[1],
                               others=f' (also called at line {ranges(calls[1:])})' if calls[1:] else '')


# One operand too many before the modes of cu_tensor_map_encode_tiled moves each later one by a place, and NumSim's text
# names only the value it does not know: two grouped GEMM episodes read "fill_mode enum value 2" and looked at the fill mode.
TENSOR_MAP = ('{where}: tensor map{name} was encoded with {values}. cu_tensor_map_encode_tiled reads its operands after the data '
              'pointer in this order: {rank} dimensions, {strides} byte strides, {rank} box sizes, {rank} element strides, '
              'interleave, swizzle, l2_promotion, oob_fill and, optionally, force_cu_dtype.')
TENSOR_MAP_MODES = ('interleave', 'swizzle', 'l2_promotion', 'oob_fill', 'force_cu_dtype')
TENSOR_MAPS_SHOWN = 2


def tensor_map_notes(message, nodes, path, source):
    """TENSOR_MAP for the encodes among IR `nodes` that a checker's text about a host tensor map can be about: with the
    mode's value when it gives one, else all."""
    if 'host TensorMap ' not in message:
        return []
    found = re.search(r'host TensorMap (\w+) enum value (-?\d+) ', message)
    mode, value = ({'fill_mode': 'oob_fill'}.get(found[1], found[1]), int(found[2])) if found else (None, None)
    notes, target = {}, os.path.realpath(str(path))
    calls = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and n.args
             and getattr(n.func, 'attr', None) == 'cu_tensor_map_encode_tiled']
    for position, node in enumerate(nodes):
        if str(getattr(getattr(node, 'op', None), 'name', '')) != 'tirx.cuda.tensormap_encode_tiled':
            continue
        modes = {name: int(getattr(node.attrs, name)) for name in TENSOR_MAP_MODES}
        if mode in modes and modes[mode] != value:
            continue
        rank, (_, _, *shape) = int(node.attrs.rank), node.args
        groups, start = [], 0
        for name, size in (('dimensions', rank), ('byte strides', rank - 1), ('box', rank), ('element strides', rank)):
            groups.append(f'{name} [{", ".join(str(getattr(x, "value", x))[:40] for x in shape[start:start + size])}]')
            start += size
        if modes['force_cu_dtype'] == -1:
            modes.pop('force_cu_dtype')  # not given
        # The call has no location of its own; its statement, the next node, has the kernel's.
        line = next((found[0] for near in nodes[position:position + 2]
                     if (found := location_lines(getattr(near, 'loc', None), target))), None)
        name = next((f' {ast.unparse(call.args[0])[:60]}' for call in calls if line and call.lineno <= line <= call.end_lineno), '')
        values = ', '.join(groups + [f'{key}={value}' for key, value in modes.items()])
        notes[TENSOR_MAP.format(where=f'kernel.py:{line}' if line else 'kernel.py', name=name, values=values, rank=rank,
                                strides=rank - 1)] = None
    return list(notes)[:TENSOR_MAPS_SHOWN]


def note_tensor_maps(report, func, path, source):
    """Add TENSOR_MAP to the findings about a tensor map, in the model's own check. Only their text changes."""
    if WARNINGS is None:
        return
    try:
        from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
        for finding in report.get('findings') or []:
            if 'host TensorMap ' in str(finding.get('message')):
                notes = tensor_map_notes(finding['message'], list(post_order_nodes(func.body)), path, source)
                finding['message'] = '\n'.join([finding['message'], *notes])
    except Exception:
        return


# The checkers name an mbarrier by its byte in the CTA's shared memory, which stands nowhere in the kernel. The model's own
# checks add the statement that initializes it.
MBARRIERS = {}      # {byte: its initializing statements, as text}, of the kernel that main checks


def shared_arrays(nodes):
    """[(variable, first byte, shape, bytes of an element, allocating statement's location)] of the arrays of the kernel's
    shared-memory pool."""
    arrays = []
    for node in nodes:
        value = getattr(node, 'value', None)
        if str(getattr(getattr(value, 'op', None), 'name', '')) != 'tirx.decl_tensor' or not hasattr(node, 'var'):
            continue
        place, kind = value.args[0], node.var.ty
        if (str(getattr(getattr(place, 'op', None), 'name', '')) != 'tirx.ptr_byte_offset'
                or not str(place.ty.scope).startswith('shared')):
            continue
        if getattr(kind.dtype.dtype, 'lanes', 1) != 1:  # a byte of it is not known here
            continue
        arrays.append((node.var, int(place.args[1].value), [int(extent.value) for extent in kind.shape],
                       (int(kind.dtype.dtype.bits) + 7) // 8, node.loc))
    return arrays


LEAVING = ('Break', 'Continue', 'Return')


def _leaves(statement):
    """Whether a statement holds a break, continue or return."""
    if statement is None:
        return False
    return type(statement).__name__ in LEAVING or any(_leaves(one) for one in getattr(statement, 'seq', None) or ()) or any(
        _leaves(getattr(statement, name, None)) for name in ('body', 'then_case', 'else_case'))


def _each_pass(statement, call):
    """Whether `call` is a statement of this body itself or of loops in it, under no condition."""
    if hasattr(statement, 'seq'):
        return any(_each_pass(one, call) for one in statement.seq)
    if type(statement).__name__ == 'For':
        return _each_pass(statement.body, call)
    return type(statement).__name__ == 'Evaluate' and statement.value.same_as(call)


def index_values(index, call, nodes):
    """The values that the index of the statement `call` takes: its constant, or a loop variable's constant range, plus or
    times constants. None where they are not known: another variable, a range that is not constant, a statement that some
    passes of the loop may skip."""
    def value(one, variable, number):
        if isinstance(getattr(one, 'value', None), int):
            return one.value
        if variable is not None and variable.same_as(one):
            return number
        kind = type(one).__name__
        if kind not in ('Add', 'Sub', 'Mul'):
            return None
        a, b = value(one.a, variable, number), value(one.b, variable, number)
        return None if a is None or b is None else a + b if kind == 'Add' else a - b if kind == 'Sub' else a * b
    if value(index, None, None) is not None:
        return [value(index, None, None)]
    for loop in nodes:
        if type(loop).__name__ != 'For' or value(index, loop.var, 0) is None:
            continue
        bounds = [getattr(one, 'value', None) for one in (loop.begin, loop.end, loop.step)]
        if not all(isinstance(bound, int) for bound in bounds) or bounds[2] <= 0 or (
                _leaves(loop.body) or not _each_pass(loop.body, call)):
            return None
        return [value(index, loop.var, number) for number in range(*bounds)[:4096]]
    return None


def mbarrier_sites(nodes, path, source):
    """{byte: [text]} of the statements among IR `nodes` that initialize an mbarrier of the shared-memory pool: the line
    and, for an index outside its array, the index and the array. An index whose values are not known names no statement."""
    nodes, target, kernel, sites = list(nodes), os.path.realpath(str(path)), Kernel(source), {}
    arrays = shared_arrays(nodes)
    for node in nodes:
        if str(getattr(getattr(node, 'op', None), 'name', '')) != 'tirx.ptx.mbarrier_init':
            continue
        element = node.args[0]
        while getattr(element, 'args', None):  # cvta_generic_to_shared(address_of(array[index]))
            element = element.args[0]
        array = next((one for one in arrays if one[0].same_as(getattr(element, 'source', None))), None)
        line = next(iter(location_lines(node.loc, target)), None)
        if array is None or line is None:
            continue
        _, start, shape, size, declared = array
        if len(shape) != 1:
            continue
        constant = isinstance(getattr(element.indices[0], 'value', None), int)
        for index in index_values(element.indices[0], node, nodes) or ():
            text = statement(kernel.place((line,)))
            if not 0 <= index < shape[0]:
                where = next(iter(location_lines(declared, target)), None)
                text += (f' with index {index}, which is outside the array\'s {shape[0]} element{"s" if shape[0] > 1 else ""}'
                         + (f' ({statement(kernel.place((where,)))})' if where else ''))
            elif not constant:
                text += f' (element {index})'
            sites.setdefault(start + index * size, []).append(text)
    return {byte: list(dict.fromkeys(found)) for byte, found in sites.items()}


def note_mbarriers(func, path, source):
    """Fill MBARRIERS in the model's own check. Trouble of the walk leaves it empty."""
    if WARNINGS is None:
        return
    MBARRIERS.clear()
    try:
        from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
        MBARRIERS.update(mbarrier_sites(post_order_nodes(func.body), path, source))
    except Exception:
        return


def note_groups(report, func):
    """Say in each race of a cp.async copy that the traced kernel has no cp.async.commit_group, when that is so: such a copy is in no
    group that cp.async.wait_group waits for. The checker's finding does not say whether, or where, a copy's group was closed."""
    copies = [side for finding in report.get('findings') or [] if isinstance(finding, dict) and finding.get('kind') == 'data_race'
              for side in map((finding.get('details') or {}).get, ('prior', 'current')) if isinstance(side, dict) and str(
                  ((side.get('operation') or {}).get('source') or {}).get('op_name')).startswith('tirx.ptx.cp_async_c')]
    if not copies:
        return
    try:
        from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
        names = {str(getattr(getattr(node, 'op', None), 'name', '')) for node in post_order_nodes(func.body)}
    except Exception:
        return
    if 'tirx.ptx.cp_async_commit_group' not in names:
        for side in copies:
            side['kernel_commits_groups'] = False


def registry_task():
    """The registry entry of this sandbox's TIRX_TASK."""
    task = os.environ.get('TIRX_TASK', '')
    if not re.fullmatch(r'[a-z][a-z0-9_]*', task):
        raise RuntimeError(f'Invalid TIRX_TASK {task!r}')
    spec = json.loads((TASKS / f'{task}.json').read_text())
    if spec.get('name') != task:
        raise RuntimeError(f'{TASKS / task}.json does not describe {task}')
    return spec


def storage_dtype(dtype):
    """The NumPy dtype that backs a kernel buffer in NumSim (BF16 travels as its uint16 bits)."""
    return 'uint16' if str(dtype) == 'bfloat16' else str(dtype)


def task_shapes(spec):
    """The buffer shapes of the task oracle in parameter order, or [] when the oracle cannot be read."""
    try:
        import importlib
        oracle = importlib.import_module(spec['oracle']['module'].removesuffix('.py'))
        return [tuple(buffer[1]) for buffer in oracle.BUFFERS]
    except Exception:
        return []


def static_shape(param, spec=None, position=0):
    """A parameter's shape as ints. The checkers allocate every parameter at its declared shape, so a
    symbolic (dynamic) dimension is reported as such instead of int()'s TypeError on a Var."""
    try:
        return tuple(int(x) for x in param.shape)
    except (TypeError, ValueError) as exc:
        name = str(param.name)
        dims = []
        for x in param.shape:
            try:
                dims.append(str(int(x)))
            except (TypeError, ValueError):
                dims.append('?')
        symbolic = [str(i) for i, d in enumerate(dims) if d == '?']
        declared = '(' + ', '.join(dims) + (',)' if len(dims) == 1 else ')')
        want = next(iter(task_shapes(spec)[position:]), None) if spec else None
        task = f'; the task spec gives it the static shape {want}' if want else ''
        raise ValueError(f'Parameter {name} has a symbolic size in dimension{"s" if len(symbolic) > 1 else ""} '
                         f'{", ".join(symbolic) or "?"} (declared shape {declared}, ? = symbolic){task}. '
                         'The checkers allocate each parameter at its declared shape, so parameter shapes '
                         'must be literal sizes.') from exc


def explain(source, entry, parameters, stage, exc, path=None):
    """The error text of a failed check: for a source_contract failure, the contract's rule with the
    offending line and this task's entry (every violation, when the contract found several); for a
    trace failure raised from the kernel file, its line and, for the DSL errors below, the rule;
    for a compile failure, the kernel's mistake behind it when it is one of the two below, before the
    compiler's text, or else the line of the operation it has no CUDA code for; otherwise (or when
    unrecognized) the original message."""
    message = str(exc)
    try:
        if stage == 'source_contract':
            if isinstance(exc, SyntaxError):
                return explain_syntax(source, exc) or syntax_place(exc)
            parameters = parameters or ()  # None for a test kernel: nothing below names its parameters
            violations = getattr(exc, 'violations', None)
            return explain_violations(source, entry, tuple(parameters), violations) if violations else message
        if stage == 'trace_error':
            if isinstance(exc, SyntaxError):
                return syntax_place(exc)
            text = (explain_trace(source, exc, path) if path is not None else None) or message
            found = name_hint(source, exc) if isinstance(exc, (AttributeError, NameError)) else ''
            return f'{found}\n{text}' if found else text
        if stage == 'compile_error':
            cause = (host_call_cause(source, message) or scope_cause(source, exc, path)
                     or unresolved_cause(source, message) or data_type_cause(source, message)
                     or tensor_map_value_cause(source, message))
            return f'{cause}\n{message}' if cause else message
    except Exception:
        pass
    return message


# Two mistakes that tracing accepts and only the compiler reports, in words that name no kernel line. Four
# episodes put the tensor maps after txl.device_entry and read "Unresolved call ... tirx.stack_alloca" (one took
# it for a fault of the library); three used a tensor outside the txl.if_ branch that declares it and read
# 'identifier "v_ptr_5" is undefined'.
HOST_CALLS = {'tirx.stack_alloca': 'stack_alloca', 'tirx.cuda.tensormap_encode_tiled': 'cu_tensor_map_encode_tiled'}
HOST_CALL = ('{where}txl.{call} is a host call and must come before txl.device_entry{entry}: the statements after '
             'txl.device_entry are compiled for the GPU.')  # quoted without comments: cpu_gate searches the error's words
OUT_OF_SCOPE = ('line {declared}: `{declaration}`: the variable declared here is used at line {used} (`{use}`), outside the '
                '{block} that declares it. A variable exists only inside the block that declares it.')


def uncommented(line):
    """A source line without its comment; a # inside a string of that line is no comment."""
    return re.match(r'''(?:'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|[^#])*''', line)[0].rstrip()


def host_call_cause(source, message):
    """HOST_CALL when code generation met a host call in the GPU code, else None."""
    found = UNRESOLVED_CALL.search(message)
    call = HOST_CALLS.get(found[1]) if found else None
    if call is None:
        return None
    for function in ast.walk(ast.parse(source)):
        if isinstance(function, ast.FunctionDef):
            calls = [(n.lineno, n.func.attr) for n in ast.walk(function)
                     if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
            entry = min((line for line, name in calls if name == 'device_entry'), default=None)
            line = min((line for line, name in calls if name == call and entry and line > entry), default=None)
            if line:
                code = uncommented(source.splitlines()[line - 1]).strip()[:160]
                return HOST_CALL.format(where=f'line {line}: `{code}`: ', call=call, entry=f' (line {entry})')
    return HOST_CALL.format(where='', call=call, entry='')


def scope_cause(source, exc, path):
    """OUT_OF_SCOPE when NVRTC met an undefined identifier and TIR's own check says that the traced kernel
    uses a variable outside its scope, else None. exc.func: the function compile_kernel was given."""
    if not re.search(r'identifier "\w+" is undefined', str(exc)) or getattr(exc, 'func', None) is None:
        return None
    from tvm_tirx.tirx import analysis
    try:
        analysis.check_well_formed(exc.func, assert_mode=True)
        return None
    except RuntimeError as error:
        found = re.search(r'is used at <root>(\S+) but its declaration is no longer in-scope\. It was declared at '
                          r'<root>(\S+?)\.?(?:\s|$)', str(error))
    if not found:
        return None

    def line_of(access):  # the kernel line of the innermost node on the access path that has one
        node, line, target = exc.func, None, os.path.realpath(str(path))
        for name, index in re.findall(r'\.(\w+)|\[(\d+)\]', access):
            node = getattr(node, name) if name else node[int(index)]
            line = next(iter(location_lines(getattr(node, 'loc', None), target)), line)
        return line
    used, declared = map(line_of, found.groups())
    if not used or not declared:
        return None
    lines = [uncommented(line) for line in source.splitlines()]
    blocks = re.findall(r'\.(then_case|else_case|body)\b', found[2])
    return OUT_OF_SCOPE.format(declared=declared, declaration=lines[declared - 1].strip()[:120], used=used,
                               use=lines[used - 1].strip()[:120],
                               block='txl.if_ branch' if blocks and blocks[-1] != 'body' else 'block')


# "Unrecognized PTX data type e8m0" names neither the statement nor the names that exist: a blockwise FP8 episode read the
# compiler's files for nine turns. The names are those of the compiler's DTypeFromString (src/backend/cuda/codegen/ptx.cc),
# and only the ones that the installed compiler accepts are shown.
DATA_TYPE = '{where}"{name}" is not a data type name of the compiler.{names}'
DATA_TYPE_NAMES = ' Names it accepts include {names}.'
DATA_TYPES = ('float4_e2m1fn e2m1', 'float6_e2m3fn e2m3', 'float6_e3m2fn e3m2', 'float8_e4m3fn e4m3', 'float8_e4m3fnuz',
              'float8_e4m3b11fnuz', 'float8_e5m2 e5m2', 'float8_e5m2fn', 'float8_e5m2fnuz', 'float8_e8m0fnu ue8m0', 'bfloat16 bf16', 'float16 fp16',
              'float32 fp32', 'tf32', 'float64 fp64', 'int1', 'int4', 'uint4', 'int8', 'uint8', 'int16', 'uint16', 'int32',
              'uint32', 'int64', 'uint64')


def accepted_data_types():
    """DATA_TYPES without the names that the installed compiler refuses; empty when it cannot be asked."""
    try:
        import tvm_ffi
        import tvm_tirx  # noqa: F401  (it loads the library that holds the function)
        parse = tvm_ffi.get_global_func('tirx.intrinsics.cuda.PTXDTypeFromString')
    except Exception:
        return []

    def accepted(name):
        try:
            parse(name)
            return True
        except Exception:
            return False
    groups = [[name for name in one.split() if accepted(name)] for one in DATA_TYPES]
    return [' or '.join(group) for group in groups if group]


def data_type_cause(source, message):
    """DATA_TYPE when code generation met a data type name it does not know, with the call that gives it, else None."""
    found = re.search(r'Unrecognized PTX data type (\S+)', message)
    if not found:
        return None
    name, where, tree = found[1], '', ast.parse(source)
    given = [(node, value) for node in ast.walk(tree) for value in ast.iter_child_nodes(node)
             if isinstance(value, ast.Constant) and value.value == name]
    if given:
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        value = given[0][1]
        # The innermost call that holds the name, else the statement that does.
        call = max((n for n in calls if value in ast.walk(n)), key=lambda n: (n.lineno, n.col_offset), default=value)
        keywords = [node.arg for node, one in given if isinstance(node, ast.keyword) and one in ast.walk(call)]
        code = uncommented(source.splitlines()[call.lineno - 1]).strip()[:120]
        where = f'line {call.lineno}: `{code}`: ' + (f'{", ".join(keywords)}: ' if keywords else '')
    names = ', '.join(accepted_data_types())
    return DATA_TYPE.format(where=where, name=name, names=DATA_TYPE_NAMES.format(names=names) if names else '')


# "no suitable conversion function from const CUtensorMap to const void *" is about generated code that the model does not
# see: a blockwise FP8 episode looked for the generated file and the library's example for 18 turns.
TENSOR_MAP_VALUE = ('line {line}: `{code}`: operand {number}, `{name}`, is the tensor map itself (a CUtensorMap made by '
                    'stack_alloca), and the instruction takes the address of a tensor map (a const void *), which is '
                    'txl.address_of({name}).{others}')


def tensor_map_value_cause(source, message):
    """TENSOR_MAP_VALUE when NVRTC refused a tensor map passed by value to a PTX instruction, else None."""
    if not re.search(r'from "(?:const )?CUtensorMap" to "const void \*"', message):
        return None
    tree = ast.parse(source)
    maps = {ast.unparse(target) for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
            and getattr(n.value.func, 'attr', None) == 'stack_alloca' and n.value.args
            and getattr(n.value.args[0], 'value', None) == 'tensormap' for target in n.targets}
    uses = sorted((n.lineno, number, ast.unparse(arg)) for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and ast.unparse(n.func).startswith(('txl.ptx', 'T.ptx'))
                  for number, arg in enumerate(n.args, 1) if ast.unparse(arg) in maps)
    if not uses:
        return None
    line, number, name = uses[0]
    others = ranges(sorted({one[0] for one in uses[1:]} - {line}))
    return TENSOR_MAP_VALUE.format(line=line, code=uncommented(source.splitlines()[line - 1]).strip()[:160], number=number,
                                   name=name, others=f' The same at line {others}.' if others else '')


# API feedback for a trace that failed on a T/txl name that does not exist: the closest existing names, first
# in the error text so that no cut of a long message drops it. It changes no verdict. The names are the live
# libraries' public ones under T, T.cuda, txl, txl.smem and txl.idioms (txl forwards T's), less the routes the
# source contract denies; examples/tirx_agent/api_hints.py does the same from the API index for evaluate and
# the GPU tools.
NAME_HINT = '{name} does not exist; did you mean {names}?'


def live_dsl_names():
    from tvm_tirx.script import tirx as T
    import tirx_kernels.tirx_lite as txl
    import exploration_contract as contract
    namespaces = {'T': T, 'T.cuda': T.cuda, 'txl': txl, 'txl.smem': txl.smem, 'txl.idioms': txl.idioms}
    names = {f'{prefix}.{a}' for prefix, obj in namespaces.items() for a in dir(obj) if not a.startswith('_')}

    def forwarded(obj, name):  # txl forwards T's names but refuses or retires some (AttributeError)
        try:
            getattr(obj, name)
            return True
        except Exception:
            return False
    names |= {f'txl.{a}' for a in dir(T) if not a.startswith('_') and forwarded(txl, a)}
    names |= {f'txl.cuda.{a}' for a in dir(T.cuda) if not a.startswith('_') and forwarded(txl.cuda, a)}
    return {n for n in names if not any(contract.denied_name(part) or part in contract.HOST_LEAVES
                                        for part in n.split('.')[1:])}


def name_hint(source, exc, existing=None):
    """One line naming up to three existing names (difflib, cutoff 0.75, same root) for each missing T/txl name
    a trace's AttributeError or NameError reports, or ''."""
    import difflib
    import re
    text = f'{type(exc).__name__}: {exc}'
    existing = live_dsl_names() if existing is None else existing
    missing = set(re.findall(r"has no attribute '(\w+)'|does not expose '(\w+)'", text))
    missing = {m for pair in missing for m in pair if m}

    def phrase(found):
        return found[0] if len(found) == 1 else ', '.join(found[:-1]) + ' or ' + found[-1]

    def closest(name):
        root = name.split('.', 1)[0]
        return [n for n in difflib.get_close_matches(name, sorted(e for e in existing if e.split('.', 1)[0] == root),
                                                     3, 0.75) if n != name]
    lines = []
    chains = set(re.findall(r'\b(?:T|txl)(?:\.\w+)+', source or ''))
    for chain in sorted(c for c in chains if c.rsplit('.', 1)[-1] in missing and c not in existing):
        parts = chain.split('.')
        name = next(('.'.join(parts[:i]) for i in range(2, len(parts) + 1)
                     if '.'.join(parts[:i]) not in existing and parts[i - 1] in missing), chain)
        found = closest(name)
        line = found and NAME_HINT.format(name=name, names=phrase(found))
        if line and line not in lines:
            lines.append(line)
    for name in re.findall(r"NameError: name '(\w+)' is not defined", text):
        leaves = {}
        for e in existing:
            leaves.setdefault(e.rsplit('.', 1)[-1], []).append(e)
        found = [full for leaf in difflib.get_close_matches(name, sorted(leaves), 3, 0.75) for full in sorted(leaves[leaf])][:3]
        if found:
            lines.append(NAME_HINT.format(name=name, names=phrase(found)))
    return ' '.join(lines)


# Several violations of one file (exploration_contract.ContractViolations): the first explained in
# full on the first line, with the count, then one line for each other one, in line order. A sentence
# an earlier line already said (such as the list of allowed calls) is not repeated.
FIRST_OF = ' ({count} source-rule violations in the file; each is listed on its own line)'
VIOLATIONS_SHOWN = 8
MORE_VIOLATIONS = '... and {count} more.'
SENTENCE = re.compile(r'(?<=[.)]) (?=[A-Z`])')


def explain_violations(source, entry, parameters, violations):
    """The text of each violation (exploration_contract.RULES) at its line of the source."""
    from exploration_contract import IMPORTS, RULES
    tree, lines = ast.parse(source), source.splitlines()
    names = sorted({n.name for n in tree.body if isinstance(n, ast.FunctionDef)})
    file = {
        'entry': entry, 'signature': f"{entry}({', '.join(parameters)})", 'end': file_end(tree, lines),
        'imports': '; '.join(sorted(IMPORTS - {'from __future__ import annotations'})),  # FUTURE_ANNOTATIONS
        'functions': (', '.join(names[:FUNCTIONS_SHOWN]) + (f' and {len(names) - FUNCTIONS_SHOWN} more'
                      if len(names) > FUNCTIONS_SHOWN else '')) or 'none'}
    shown, rules = [], []
    for violation in violations:
        line, text = violation.line, violation.text(**file, spellings=script_names(tree, violation.node))
        if line is not None:
            code = lines[line - 1].strip() if 0 < line <= len(lines) else ''
            text = f'line {line}: `{code[:160]}`: {text}'
        if (line, text) not in shown:
            shown.append((line, text))
            rules.append(RULES[violation.rule].message)
    order = sorted(range(len(shown)), key=lambda i: (shown[i][0] is None, shown[i][0] or 0))
    shown, rules = [shown[i] for i in order], [rules[i] for i in order]
    # The first VIOLATIONS_SHOWN in line order, then the first of each rule not shown yet, so every rule
    # the file breaks is named at least once.
    selected = list(range(min(len(shown), VIOLATIONS_SHOWN)))
    named = {rules[i] for i in selected}
    for i, rule in enumerate(rules):
        if rule not in named:
            selected.append(i)
            named.add(rule)
    said, out = set(), []
    for _, text in [shown[i] for i in sorted(selected)]:
        sentences = SENTENCE.split(text)
        kept = [s for i, s in enumerate(sentences) if i == 0 or s not in said]
        said.update(sentences)
        out.append(' '.join(kept))
    if len(shown) > 1:
        out[0] += FIRST_OF.format(count=len(shown))
    if len(shown) > len(selected):
        out.append(MORE_VIOLATIONS.format(count=len(shown) - len(selected)))
    return '\n'.join(out)


def syntax_place(exc):
    """A SyntaxError with its source line and the caret, as Python prints them (run_kernel.syntax_place is the same)."""
    lines = ''.join(traceback.format_exception_only(type(exc), exc)).splitlines()
    return '\n'.join([str(exc), *(line for line in lines if line.startswith('    '))])


def explain_syntax(source, exc):
    """A parse failure caused by a Python keyword written as an attribute name (`txl.ptx.and.b32`):
    the line, the keyword and how the PTX namespaces spell such names. None for other syntax errors. Only the
    statement that Python names counts: a prefill episode was told of `cp.async` in its docstring (line 8) when a `with`
    without a body was the error (line 109)."""
    import io
    import keyword
    import tokenize
    lines = source.splitlines()

    if not exc.lineno or not str(exc.msg).startswith('invalid syntax'):
        return None
    before, named = None, max(exc.lineno, exc.end_lineno or 0)
    try:  # the tokens up to the end of the statement, which may continue on later lines, or up to where they break off
        for token in tokenize.generate_tokens(io.StringIO('\n'.join(lines[exc.lineno - 1:]) + '\n').readline):
            number = exc.lineno - 1 + token.start[0]
            if token.type == tokenize.NEWLINE and number >= named:
                break
            if token.type in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT):
                continue
            word = token.string
            if before == '.' and keyword.iskeyword(word):
                return (f'line {number}: `{lines[number - 1].strip()[:160]}`: `{word}` is a Python keyword, so `.{word}` '
                        'cannot be an attribute name and the file does not parse. In txl.ptx and T.ptx, a part of a '
                        f'PTX name that is a Python keyword is written with a trailing underscore (`.{word}_`); the '
                        'subscript form txl.ptx["<family>.<modifiers>"] takes the parts as one dotted string, '
                        'keywords as written.')
            before = word
    except (tokenize.TokenError, SyntaxError):
        pass
    return None


# Rules behind DSL errors that name no kernel line (explain_trace), each matched on the error text.
TRACE_RULES = (
    ("'Var' object does not support item assignment",
     'the indexed object is a TIRx Var (txl tensors from txl.alloc_* and txl scalars are bound to Vars), and '
     'a Var does not support Python item assignment (x[i] = ...). Element writes in txl are calls '
     '(txl.assign for an element of a local tensor, PTX store instructions for global or shared memory).'),
    ('txl.assign destination must be a local scalar element',
     'txl.assign stores into one element of a tensor in local scope (txl.alloc_local); this destination is '
     'an element of a tensor in another scope.'),
    ('txl.assign destination must be a writable scalar',
     'txl.assign stores into one element of a tensor in local scope (txl.alloc_local); this destination is '
     'not a tensor element.'),
    ('stmt within If frame should be either in ThenFrame or ElseFrame',
     'inside `with txl.if_(cond):` (or T.if_), statements must be inside its `with txl.then_():` or '
     '`with txl.else_():` frame.'),
)
# The builder raises that last error where the if_ block ends, so its line is the if_, however far away the misplaced
# statement is: a KDA decode episode spent 14 turns on an if_ whose last loop was indented one level too little.
OUTSIDE_BRANCHES = ' In the body of this if_ but in neither frame: {where}.'
OUTSIDE_SHOWN = 3


def outside_branches(exc, path):
    """[line] of the kernel's statements that the if_ frame that raised `exc` holds itself, outside its two branches."""
    lines, target, trace = {}, os.path.realpath(str(path)), exc.__traceback__
    while trace is not None:
        frame, trace = trace.tb_frame, trace.tb_next
        if frame.f_code.co_name == '__exit__':
            for statement in getattr(frame.f_locals.get('self'), 'stmts', None) or ():
                lines.update(dict.fromkeys(location_lines(getattr(statement, 'loc', None), target)[:1]))
    return list(lines)


# "operand 'addr' is a generic address but got a shared-scope pointer" does not say that the address space is part of the
# instruction's name: a blockwise FP8 episode looked for a conversion of the pointer for 12 turns.
SPACE_MISMATCH = re.compile(r"(\w+): operand '(\w+)' is a ([\w:]+) address but got a shared-scope pointer")
SPACE_OF_FORM = {
    'named': "the address space of '{operand}' is the modifier .{space} of the instruction",
    'unnamed': "an address-space modifier in the instruction gives the address space of '{operand}'; without one, as here, "
               'it is a generic address',
    'fixed': "'{operand}' of this instruction is always a {space} address"}
SPACE_CHOICES = '. The instruction takes the address-space modifier{s} {choices}.'


def address_space(message):
    """Which address space the form that rejected a pointer to shared memory takes, and which ones its instruction can
    name, from the instruction table; None for another message."""
    found = SPACE_MISMATCH.search(message)
    if not found:
        return None
    from tvm_tirx.backend.cuda.ptx.table import TABLE
    entry, name, space = TABLE.get(found[1]), found[2], found[3]
    slot = next((one for one in entry.operands if one.name == name), None) if entry else None
    if slot is None:
        return None
    fixed = getattr(slot, 'space', None)
    choices = next((one.choices for one in entry.slots if one.name == 'space'), ())
    if not fixed and not choices:
        return None
    import keyword
    text = SPACE_OF_FORM['fixed' if fixed else 'unnamed' if space == 'generic' else 'named'].format(operand=name, space=space)
    return text + ('.' if fixed else SPACE_CHOICES.format(s='' if len(choices) == 1 else 's', choices=', '.join(
        '.' + one + (f' (txl.ptx attribute .{one}_)' if keyword.iskeyword(one) else '') for one in choices)))


# In seven of the 20 blockwise FP8 median-start episodes a staged tile was used as the view of one stage, and
# "'KTile' object has no attribute 'ptr_to'" does not say what the object is.
STAGED_TILE = '`{name}` is a KTile of shape {shape}. `{name}[stage]` is a KTileView, one stage of it, with {methods}.'


def staged_tile(exc, source, line):
    """STAGED_TILE when a KTile was asked at `line` for an attribute that the view of one of its stages has, else None."""
    tile = getattr(exc, 'obj', None)
    if not isinstance(exc, AttributeError) or type(tile).__name__ != 'KTile':
        return None
    import importlib
    import inspect
    view = getattr(importlib.import_module(type(tile).__module__), 'KTileView')
    if not hasattr(view, str(exc.name)):
        return None
    public = {name: value for name, value in vars(view).items() if not name.startswith('_')}
    methods = [name + str(inspect.signature(value)).replace('(self, ', '(')
               for name, value in public.items() if inspect.isfunction(value)]
    used = next((ast.unparse(n.value) for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Attribute)
                 and n.attr == exc.name and n.lineno <= line <= n.end_lineno), 'the object')
    attributes = [name for name in public if name not in {method.split('(')[0] for method in methods}]
    return STAGED_TILE.format(name=used[:60], shape=tile.shape, methods=', '.join([*methods, *attributes]))


LOW_LEVEL_IR_RULE = ('Rule: a txl kernel may not read or write a tensor in global or shared memory by element '
                     'indexing (the buffer_load / buffer_store above); element reads and writes apply to local '
                     'tensors, and .ptr_to([...]) of a global or shared tensor is an address, not a read.')


def kernel_frames(exc, path):
    """[(line, source text)] of the traceback frames of exc that run in the kernel file, innermost last."""
    target = os.path.realpath(str(path))
    frames = traceback.extract_tb(exc.__traceback__)
    return [(f.lineno, (f.line or '').strip()) for f in frames
            if f.filename and os.path.realpath(f.filename) == target and f.lineno]


# txl.ptx's "no ptx instruction matches these operands" lists every candidate form with its rejection,
# in registry order, so the form whose modifiers match can come after a dozen forms that need other
# modifiers. They are shown closest first: an operand type mismatch, then a wrong operand count (the
# nearest count first), then missing modifiers (the fewest first), then anything else.
REJECTED = 'candidates rejected it as:\n'
REJECTIONS_SHOWN = 3
MORE_REJECTIONS = '  ... {count} more candidate form{s} not shown{why}'
MORE_MISSING = ', each missing required modifiers'
OPERAND_COUNT = re.compile(r'expects (\d+) operand\(s\).*, got (\d+)')
# TIRx lists every operand of a form, also those that the call's modifiers leave out: "expects 4 operand(s) (dst_mem,
# src_mem, cp_size, src_size, cache_policy), got 5". Such a slot has its number of values computed from the modifiers.
OPERAND_LIST = re.compile(r'(\w+) expects (\d+) operand\(s\) \(([^()]*)\), got \d+')
OPERANDS_LEFT_OUT = '; not counted, because other modifiers than this call\'s add {them}: {names}'
MISSING_MODIFIERS = re.compile(r'missing required modifier\(s\): (.*)')


def counted_operands(row):
    """A rejection whose list of operands holds more than it counts, with the operands that do not count named apart;
    unchanged when the instruction's table does not say which they are."""
    found = OPERAND_LIST.search(row)
    if not found:
        return row
    names = found[3].split(', ')
    over = sum(int(name.rstrip(']').partition('[')[2] or 1) for name in names) - int(found[2])
    if over <= 0:
        return row
    try:
        from tvm_tirx.backend.cuda.ptx.table import TABLE
        by_modifiers = {slot.name for slot in TABLE[found[1]].operands if callable(getattr(slot, 'lanes', None))}
    except Exception:
        return row
    left_out = [name for name in names if name in by_modifiers]
    if len(left_out) != over:
        return row
    listed = ', '.join(name for name in names if name not in left_out)
    text = found[0].replace(found[3], listed) + OPERANDS_LEFT_OUT.format(them='it' if over == 1 else 'them', names=', '.join(left_out))
    return row[:found.start()] + text + row[found.end():]


def rejection_rank(reason):
    count = OPERAND_COUNT.search(reason)
    if count:
        return (1, abs(int(count[1]) - int(count[2])))
    missing = MISSING_MODIFIERS.search(reason)
    if missing:
        return (2, len(missing[1].split(',')))
    if re.search(r"\b(?:operand|destination) '\w+'", reason):
        return (0, 0)
    return (3, 0)


def closest_rejections(message):
    """message with a txl.ptx rejection list ordered closest first and cut to REJECTIONS_SHOWN."""
    head, found, tail = message.partition(REJECTED)
    if not found:
        return message
    rows = tail.split('\n')
    count = next((i for i, row in enumerate(rows) if not row.startswith('  ')), len(rows))
    listed, rest = list(map(counted_operands, rows[:count])), rows[count:]
    ranked = sorted(listed, key=lambda row: rejection_rank(row))
    shown, hidden = ranked[:REJECTIONS_SHOWN], ranked[REJECTIONS_SHOWN:]
    if hidden:
        why = MORE_MISSING if all(rejection_rank(row)[0] == 2 for row in hidden) else ''
        shown.append(MORE_REJECTIONS.format(count=len(hidden), s='' if len(hidden) == 1 else 's', why=why))
    return head + found + '\n'.join(shown + rest)


# A DSL module attribute that does not exist (txl.threadIdx): the closest public names of the API index,
# which lists every module-level txl and T name and every txl.ptx family.
API_INDEX = Path('/opt/tirx-docs/TIRX_API_INDEX.md')
MISSING_ATTRIBUTE = re.compile(r"module '([\w.]+)' has no attribute '(\w+)'")
INDEXED_NAME = re.compile(r'^- `((?:txl|T)(?:\.\w+)+)', re.MULTILINE)
CLOSEST_NAMES = 'Closest documented names: {names}.'
NAMES_SHOWN = 3
NAME_RATIO = 0.8          # difflib ratio of the lowercased names without underscores
NAME_RATIO_SPREAD = 0.1   # names this close to the best match are shown with it


def module_alias(module):
    if module == 'tirx_kernels.tirx_lite' or module.startswith('tirx_kernels.tirx_lite.'):
        return 'txl'
    return 'T' if module.startswith('tvm_tirx') else None


def documented_names(module, alias):
    """The public txl/T names: the API index's (a txl.ptx family once, by its family name), else the
    module's own public attributes."""
    try:
        names = set()
        for name in INDEXED_NAME.findall(API_INDEX.read_text()):
            parts = name.split('.')
            names.add('.'.join(parts[:3]) if parts[1:2] == ['ptx'] else name)
        return names
    except OSError:
        import sys
        loaded = sys.modules.get(module)
        return {f'{alias}.{name}' for name in dir(loaded) if not name.startswith('_')} if loaded else set()


def closest_names(message):
    """CLOSEST_NAMES for a missing txl/T module attribute, or None."""
    import difflib
    found = MISSING_ATTRIBUTE.search(message)
    alias = found and module_alias(found[1])
    if not alias:
        return None
    wanted = found[2].lower().replace('_', '')
    best = {}
    for name in documented_names(found[1], alias):
        last = name.rsplit('.', 1)[-1].lower().replace('_', '')
        ratio = difflib.SequenceMatcher(None, wanted, last).ratio()
        key = (name.split('.')[0], last)  # one name per root and spelling, the shallowest
        if ratio >= NAME_RATIO and (key not in best or name.count('.') < best[key][1].count('.')):
            best[key] = (ratio, name)
    if not best:
        return None
    top = max(ratio for ratio, _ in best.values())
    kept = sorted((not name.startswith(alias + '.'), -ratio, name.count('.'), name)
                  for ratio, name in best.values() if ratio >= top - NAME_RATIO_SPREAD)
    return CLOSEST_NAMES.format(names=', '.join(f'`{name}`' for *_, name in kept[:NAMES_SHOWN]))


# Load failures whose own text does not name the cause, each found from the source and, for a value's kind, the
# kernel's live variables (trace_cause). API facts only.
FUTURE_ANNOTATIONS = ('line {line}: `from __future__ import annotations`: remove this import. It turns every annotation '
                      'into a string, and @txl.kernel() then reads the parameter annotation `{annotation}` (line '
                      '{where}) as the name of a dtype.')
POSITIONAL_TYPE = ('line {line}: `{code}`: the type is a keyword argument here: {call}(value, ty={type}). Passed by '
                   'position it is not read as the type, so the result has no dtype and cannot be used as an operand.')
UNTYPED = re.compile(r"\), got Call\b|ir\.MissingType|(?:'Call' and '|and 'Call')")
STOPPED = 'Loading the kernel did not finish: '


def endless(value):
    """Whether Python's iteration over a value indexes it without end: item access, but no iterator or length."""
    kind = type(value)
    return hasattr(kind, '__getitem__') and not hasattr(kind, '__iter__') and not hasattr(kind, '__len__')


def trace_cause(source, exc, path):
    """The cause of a load failure that its own text does not name (the messages above), or None."""
    message, tree = str(exc), ast.parse(source)

    def code(node):
        return source.splitlines()[node.lineno - 1].strip()[:160]

    unknown = re.search(r'unknown dtype `(.+)`', message, re.S)
    future = next((n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == '__future__'), None)
    if unknown and future:
        for fn in ast.walk(tree):
            for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs if isinstance(fn, ast.FunctionDef) else ():
                if arg.annotation is not None and ast.unparse(arg.annotation) == unknown[1]:
                    return FUTURE_ANNOTATIONS.format(line=future.lineno, annotation=unknown[1][:160], where=arg.lineno)
    if UNTYPED.search(message):
        calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call) and len(n.args) > 1
                        and ast.unparse(n.func) in ('txl.reinterpret', 'T.reinterpret')), key=lambda n: n.lineno)
        if calls:
            line = kernel_frames(exc, path)[-1][0]
            # The call on the failing line, else the last one before it, else the first of the file.
            call = next((n for n in calls if n.lineno <= line <= n.end_lineno), None) or next(
                (n for n in reversed(calls) if n.lineno < line), calls[0])
            text = POSITIONAL_TYPE.format(line=call.lineno, code=code(call), call=ast.unparse(call.func),
                                          type=ast.unparse(call.args[1]))
            return text if call.lineno <= line <= call.end_lineno else (
                f'line {line}: `{source.splitlines()[line - 1].strip()[:160]}`: {message}\n{text}')
    if isinstance(exc, TraceLimitExceeded) or 'too many values to unpack' in message:
        frame, target = None, os.path.realpath(str(path))
        for found, line in traceback.walk_tb(exc.__traceback__):
            if os.path.realpath(found.f_code.co_filename) == target:
                frame, at = found, line
        uses = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.comprehension)):
                uses.append((node, node.iter))
            elif isinstance(node, ast.Starred):
                uses.append((node, node.value))
            elif isinstance(node, ast.Assign) and isinstance(node.targets[0], (ast.Tuple, ast.List)):
                uses.append((node, node.value))
            elif isinstance(node, ast.Call) and ast.unparse(node.func) in ('list', 'tuple', 'enumerate', 'zip', 'map'):
                uses.extend((node, arg) for arg in node.args)
        # A call of several lines runs as if at its first one, so all lines of a statement without a body count.
        whole = next((n for n in ast.walk(tree) if isinstance(n, ast.stmt) and not hasattr(n, 'body') and frame
                      and n.lineno <= at <= n.end_lineno), None)
        for node, value in uses:
            node = value if isinstance(node, ast.comprehension) else node
            here = node.lineno <= at <= node.end_lineno or whole and whole.lineno <= node.lineno <= whole.end_lineno
            held = frame.f_locals.get(value.id, frame.f_globals.get(value.id)) if frame and isinstance(value, ast.Name) else None
            if here and endless(held):
                how = f' (`*{value.id}`)' if isinstance(node, ast.Starred) else ''
                text = endless_iteration.said(held, node.lineno, code(node), value.id, how)
                return f'{text}\n{message}'
    return None


def failing_part(exc, path, source):
    """The part of its line that Python's traceback marks with ^^^, for an error that the kernel's own code raised (`list
    indices must be integers or slices, not Var` does not say which index); None where a library raised it or the mark is
    the whole statement."""
    last = traceback.extract_tb(exc.__traceback__)[-1]
    if os.path.realpath(last.filename) != os.path.realpath(str(path)) or None in (last.colno, last.end_colno, last.end_lineno):
        return None
    lines = [line.encode() for line in source.splitlines()[last.lineno - 1:last.end_lineno]]  # columns count bytes
    whole = b' '.join(line.strip() for line in lines).decode()
    lines[-1] = lines[-1][:last.end_colno]
    lines[0] = lines[0][last.colno:]
    part = b' '.join(line.strip() for line in lines).decode()
    return None if part == whole else part[:160]


def explain_trace(source, exc, path):
    """A trace failure with the kernel line that raised it and, for the DSL errors in TRACE_RULES, the
    rule; a txl.ptx rejection list closest form first; a missing txl/T name with the closest
    documented names; a low-level IR contract failure with the kernel lines of its violations. None
    otherwise."""
    message = closest_rejections(str(exc))
    names = closest_names(message)
    if names:
        message += '\n' + names
    lines = source.splitlines()

    def code(line):
        return lines[line - 1].strip()[:160] if 0 < line <= len(lines) else ''

    if type(exc).__name__ == 'LowLevelIRContractError':
        try:
            located = low_level_ir_lines(exc, path)
        except Exception:
            located = []
        where = ''
        if located:
            where = 'Kernel lines of the violations: ' + '; '.join(
                f'line {line}: `{code(line)}` ({kind}, scope={scope})' for line, kind, scope in located[:10]) + '.\n'
        return f'{message}\n{where}{LOW_LEVEL_IR_RULE}'
    frames = kernel_frames(exc, path)
    if not frames or re.search(r'\bline \d+|kernel\.py:\d+', message):
        return message if message != str(exc) else None
    line = frames[-1][0]
    cause = trace_cause(source, exc, path)
    if cause:
        return cause
    tile = staged_tile(exc, source, line)
    if tile:
        return f'line {line}: `{code(line)}`: {message}\n{tile}'
    operators = python_operators(source, line) if RUNTIME_BOOL.search(message) else None
    if operators:
        message = RUNTIME_BOOL.sub(lambda found: OPERATOR_BOOL.format(operators=operators, value=found[1]), message)
    rule = next((text for key, text in TRACE_RULES if key in message), None) or address_space(message)
    if rule and 'ThenFrame or ElseFrame' in message:
        found = outside_branches(exc, path)
        if found:
            more = f' and {len(found) - OUTSIDE_SHOWN} more' if len(found) > OUTSIDE_SHOWN else ''
            rule += OUTSIDE_BRANCHES.format(where=', '.join(
                f'line {other}: `{code(other)}`' for other in found[:OUTSIDE_SHOWN]) + more)
    part = None if rule else failing_part(exc, path, source)
    return f'line {line}: `{code(line)}`: ' + (f'in `{part}`: ' if part else '') + message + (f'\nRule: {rule}' if rule else '')


# `with txl.if_(a == 0 and b == 0)` was told to use T.if_, which it already does (an MXFP8 episode, three times).
RUNTIME_BOOL = re.compile(r"Cannot convert (`.+?`) to a Python bool: its value is only known at runtime, but a Python `if` runs once "
                          r"while the program is traced\. Use `T\.if_\(\.\.\.\)` \(or a select / predicate\) to branch at runtime\.", re.S)
OPERATOR_BOOL = ("Python's {operators} in this statement converts {value} to a Python bool while the program is traced, but its value "
                 'is only known at runtime.')


def python_operators(source, line):
    """The Python operators `and`, `or`, `not` in the arguments of the calls of the statement at a line, or None. An `if` or
    `while` of Python itself has none: there the statement asks for the bool."""
    statements = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.stmt) and n.lineno <= line <= n.end_lineno]
    statement = max(statements, key=lambda n: n.lineno, default=None)
    if statement is None or isinstance(statement, (ast.If, ast.While, ast.Assert)):
        return None
    if isinstance(statement, ast.With):
        parts = [item.context_expr for item in statement.items]
    elif isinstance(statement, ast.For):
        parts = [statement.iter]
    elif hasattr(statement, 'body') or hasattr(statement, 'cases'):  # another statement with a block: not in what it holds
        return None
    else:
        parts = [statement]
    if any(isinstance(n, (ast.IfExp, ast.comprehension)) for part in parts for n in ast.walk(part)):
        return None
    found = {type(n.op) for part in parts for n in ast.walk(part)
             if isinstance(n, ast.BoolOp) or isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not)}
    return ' and '.join(f'`{word}`' for kind, word in ((ast.And, 'and'), (ast.Or, 'or'), (ast.Not, 'not')) if kind in found) or None


def low_level_ir_lines(exc, path):
    """[(line, kind, scope)] in the kernel file for each statement that holds a low-level IR contract
    violation (a global/shared TensorLoad that is not an address_of operand, or such a TensorStore).
    The contract's report carries a span only for stores, so the checked Function is read back from
    the raising frame and each load is attributed to its innermost enclosing statement with a span."""
    import tvm_tirx
    from tvm_ffi import structural_visit
    value = None
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code.co_name in ('check_low_level_ir', 'inspect_low_level_ir'):
            value = tb.tb_frame.f_locals.get('value', value)
        tb = tb.tb_next
    functions = [value] if isinstance(value, tvm_tirx.tirx.Function) else (
        list(value.functions.values()) if isinstance(value, tvm_tirx.IRModule) else [])
    target = os.path.realpath(str(path))

    def forbidden(scope):
        return any(scope == root or scope.startswith(root + '.') for root in ('global', 'shared'))

    def line_of(node):
        span = getattr(node, 'loc', None)
        name = getattr(getattr(span, 'source_name', None), 'name', None)
        line = getattr(span, 'start_line', None)
        if name and line and os.path.realpath(str(name)) == target:
            return int(line)
        return None

    found, stack = [], []

    def record(line, kind, scope):
        if line and (line, kind, scope) not in found:
            found.append((line, kind, scope))

    def visit_store(op, visitor):
        line = line_of(op) or (stack[-1] if stack else None)
        scope = str(op.dest.scope())
        if forbidden(scope):
            record(line, 'buffer_store', scope)
        stack.append(line)
        visitor.default_visit(op)
        stack.pop()

    def visit_load(op, visitor):
        scope = str(op.source.scope())
        if forbidden(scope):
            record(stack[-1] if stack else None, 'buffer_load', scope)
        for index in op.indices:
            visitor.visit(index)

    def visit_call(op, visitor):
        if getattr(op.op, 'name', None) == 'tirx.address_of' and len(op.args) == 1 and isinstance(
                op.args[0], tvm_tirx.ir.TensorLoad):
            for index in op.args[0].indices:
                visitor.visit(index)
            return
        visitor.default_visit(op)

    def visit_stmt(op, visitor):
        stack.append(line_of(op) or (stack[-1] if stack else None))
        visitor.default_visit(op)
        stack.pop()

    for function in functions:
        structural_visit(function.body, [(tvm_tirx.ir.TensorStore, visit_store), (tvm_tirx.ir.TensorLoad, visit_load),
                                         (tvm_tirx.ir.Call, visit_call), (tvm_tirx.ir.Stmt, visit_stmt)])
    return found


FILE_ENDS = 'The file ends at line {line}{inside}.'
FILE_ENDS_INSIDE = ', inside `{kind} {name}`'
FUNCTIONS_SHOWN = 8
SCRIPT_NAMES_SHOWN = 8


def file_end(tree, lines):
    """FILE_ENDS for a source: its last non-blank line and the top-level def it ends inside."""
    last = max((i for i, text in enumerate(lines, 1) if text.strip()), default=0)
    inside = ''
    if tree.body and isinstance(tree.body[-1], (ast.FunctionDef, ast.ClassDef)) and (
            getattr(tree.body[-1], 'end_lineno', 0) or 0) >= last:
        node = tree.body[-1]
        inside = FILE_ENDS_INSIDE.format(kind='class' if isinstance(node, ast.ClassDef) else 'def',
                                         name=node.name + ('' if isinstance(node, ast.ClassDef) else '(...)'))
    return FILE_ENDS.format(line=last, inside=inside)


def script_names(tree, node):
    """For a refused import of tvm_tirx.tirx or of names from it: where T and txl have the names the file uses
    through it, '' when they have none of them (some, such as div, are in neither)."""
    module = 'tvm_tirx.tirx'
    if not isinstance(node, (ast.Import, ast.ImportFrom)):
        return ''
    if isinstance(node, ast.ImportFrom) and node.module == module and not node.level:
        used = [a.name for a in node.names]
    else:
        prefix = 'tvm_tirx.' if isinstance(node, ast.ImportFrom) and node.module == 'tvm_tirx' and not node.level else ''
        roots = {a.asname or a.name for a in node.names if prefix + a.name == module}
        used = [n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and ast.unparse(n.value) in roots]
    if not used:
        return ''
    try:
        existing = live_dsl_names()
    except Exception:
        return ''
    found = [' and '.join(f'{root}.{name}' for root in ('T', 'txl') if f'{root}.{name}' in existing)
             for name in dict.fromkeys(used)]
    found = [text for text in found if text][:SCRIPT_NAMES_SHOWN]
    return f" Accepted spellings of names used from {module}: {'; '.join(found)}." if found else ''


def run_numsim(case, func, normalized, inputs):
    """The kernel simulated on the task's public case (public_case.py) and the case's report on it.

    Only output and inout buffers are read back; inputs are taken as unchanged (the GPU evaluation
    checks them). The simulator writes into the arrays it is given, so it gets copies: the report compares
    the outputs, their padding included, with `before` as it was. register_reads: check_record's, for register_never_set.
    """
    import numpy as np
    from tirx_harness.numsim import Engine, transpile
    names = [str(p.name) for p in func.params]
    for name, (buffer, *_) in zip(names, case.buffers, strict=True):
        array = case.before[buffer]
        host = array.view('uint16') if str(array.dtype) == 'bfloat16' else array
        inputs[name] = host.reshape(inputs[name].shape).copy()
    written = {name: buffer for name, (buffer, _, _, role) in zip(names, case.buffers) if role != 'input'}
    module = transpile(normalized)
    result = Engine().run(module, inputs, outputs=list(written))
    reads = check_record.register_reads(result, module)
    return {**case.report({buffer: np.asarray(result.outputs[name]) for name, buffer in written.items()}),
            **({'register_reads': reads} if reads else {})}


# The dtypes of an input that can steer a kernel: lengths, offsets, page numbers, group indices. An 8-bit input
# holds FP8, FP4 or scale codes, and a uint16 buffer in NumSim BF16 bits: data, which stays zero.
CONTROL_DTYPES = ('int32', 'uint32', 'int64', 'uint64')
INPUTS_CHECKED = 'Checked with {values}; every other buffer holds zeros.'


def takers(func, spec, zeros, position, buffer, array):
    """The parameters that take a buffer of the task (control_input_runs)."""
    names = [str(param.name) for param in func.params]
    return [name for i, (name, param) in enumerate(zip(names, func.params))
            if (i == position if spec['parameters'] else name == buffer)
            and str(param.dtype) == str(array.dtype) and zeros[name].size == array.size]


def control_input_runs(func, spec, zeros):
    """[(inputs, their values)]: the inputs synccheck and racecheck run the kernel on, in order, and what the report
    calls the values of its integer inputs. `zeros` and None for a kernel without an integer parameter, whose check
    ends there: what it was.

    Which code a kernel runs depends on the task's control inputs (public_case.control_inputs): with lengths of 0
    its loops over them never run, and a race inside them was called clean. Its last inputs have the public case's
    values. A task may have smaller ones for a first run, which only a kernel without an error there ends with
    (checked_on). The task's entry takes its buffers by position, as the GPU evaluation passes them; a test kernel
    (--entry) takes those it declares under the task's name. Either way the dtype and element count must be the
    buffer's: any other parameter keeps the zeros."""
    task = registry_task() if any(str(param.dtype) in CONTROL_DTYPES for param in func.params) else None
    if task is None:
        return [(zeros, None)]
    runs = [task_inputs(task, func, spec, zeros, short) for short in (True, False)]
    return [run for run in runs if run] or [(zeros, None)]


def task_inputs(task, func, spec, zeros, short):
    """(inputs, their values) of one of a task's control inputs (public_case.control_inputs), None without any."""
    from public_case import control_inputs
    inputs, given = dict(zeros), []
    for position, buffer, array in control_inputs(task, CONTROL_DTYPES, short):
        for name in takers(func, spec, zeros, position, buffer, array):
            inputs[name] = array.reshape(zeros[name].shape).copy()
            given.append(f'{name} = {array.tolist()}' if short else name)
    if not given:
        return None
    return inputs, ', '.join(given) if short else f"the numsim case's {', '.join(given)}"


def never_written(report):
    """The buffers that no thread wrote to in one run of a check, which the simulator names only for a whole launch that ended."""
    return set((report.get('native') or {}).get('never_written_buffers') or ())


def note_outputs(report, func, spec, unwritten):
    """Put output_never_written in the report of a check that ran to its end, for the outputs that none of its runs wrote
    (unwritten: never_written of each). A test kernel (--entry) has no outputs that the task names."""
    if not unwritten or not spec['parameters'] or not finished_without_error(report):
        return
    from public_case import output_names
    names = [name for name in output_names(spec, [str(param.name) for param in func.params]) if all(name in run for run in unwritten)]
    if names:
        report['output_never_written'] = check_record.OUTPUT_NEVER_WRITTEN.format(names=' and '.join(names))


def finished_without_error(report):
    return report.get('verdict') in ('clean', 'review') and not any(
        finding_class(f) in ('unfinished', 'unclassified') for f in report.get('findings') or [])


def checked_on(runs, check, accepted=False):
    """(report, its run) of the first of the runs (control_input_runs) whose report settles the kernel. An error, an
    unfinished check or an exception on inputs before the last says nothing: a kernel need only accept the last. A
    review report with a finding that kept the check from finishing (finding_class) is an unfinished check too. A
    run killed for its memory ends the check here: the next inputs are larger and would need more.

    accepted: the kernel passed on these integer inputs with zeros in its other buffers, so it accepts them, and a
    proven defect on any of them settles it."""
    for run in runs[:-1]:
        try:
            report = check(run[0])
        except Exception:
            continue
        if finished_without_error(report):
            return report, run
        if accepted and any(proven_defect(f) for f in report.get('findings', [])):
            return report, run
    return check(runs[-1][0]), runs[-1]


# What a report says of the inputs of a kernel whose control flow or addresses may depend on its data (settle).
DATA_CASE = "the public numsim case's values"
DATA_RANDOM = 'random values'
ZEROS_ONLY = 'Checked with zeros in every buffer.'
DATA_RUN = 'Checked with {data} in {names}{given}{rest}.'
GIVEN = ' and {values}'
ZEROS_GIVEN = ', and with {values},'
ZEROS_TOO = ' With zeros in place of {names}{given} the check found no defect.'
ZEROS_STOPPED = ' With zeros in place of {names} the check stopped on an error that does not prove a defect.'
# What became of the second run of a check that stopped on zeros, when it adds nothing to the report (in_time).
SECOND_RUN = {'late': ' A second check with {data} in {names} was stopped at its time limit.',
              'failed': ' A second check with {data} in {names} ended without a result.',
              'no time': ' There was no time left for a second check with {data} in {names}.',
              None: ' A second check with {data} in {names} proved no defect either.'}
NO_DATA = ('The check did not finish. It found no defect with zeros in every buffer{given}, but which code the kernel runs, or '
           'which addresses it uses, may depend on its data, and the check has no other data for its parameters.')


def data_inputs(func, spec, zeros, given):
    """({parameter: array}, what they are): values for the parameters that hold data, for a check's second run.

    A buffer of the task has the values its public case gives it before the launch, an output its fill. A floating
    point parameter of no such buffer (a test kernel) has normal random values, the same each
    time. An integer input never gets random values: it keeps the task's (given) or its zeros."""
    import numpy as np
    task, values = registry_task(), {}
    if task is not None:
        from public_case import registry_case
        case = registry_case(task)
        for position, (buffer, *_) in enumerate(case.buffers):
            array = case.before[buffer]
            for name in takers(func, spec, zeros, position, buffer, array):
                if name not in given:
                    host = array.view('uint16') if str(array.dtype) == 'bfloat16' else array
                    values[name] = host.reshape(zeros[name].shape)
    rng, public = np.random.default_rng(0), bool(values)
    for param in func.params:
        name, dtype = str(param.name), str(param.dtype)
        if name not in values and name not in given and dtype in ('bfloat16', 'float32'):
            array = rng.standard_normal(zeros[name].shape, dtype='float32')
            # BF16 is the upper half of FP32.
            values[name] = (array.view('uint32') >> 16).astype('uint16') if dtype == 'bfloat16' else array
            public = False
    return values, DATA_CASE if public else DATA_RANDOM


# racecheck lets unordered writes of equal bytes pass and lists them (native.same_value_writes). On zeros, values that
# differ on the task's data are equal too, so such writes pass only when a second run proves them (settle). Without such a
# proof nothing shows either that the values differ, so the check then ends without a verdict.
SAME_VALUE_KEPT = ('{first} There, unordered writes stored equal values. {why}')
NO_TELLING_DATA = 'No other data could show whether the values are always equal.'
NOT_PROVEN = 'With {data} in {names}{rest} the check did not show that they are always equal.'


def unproven_writes(mode, report):
    """The same-value writes of a report that say nothing about other data: all but stores of literals."""
    writes = (report.get('native') or {}).get('same_value_writes') if mode == 'racecheck' else None
    return [write for write in writes or () if not write.get('constant')]


def write_site(write):
    """What racecheck groups same-value writes by: memory space, the two source instructions in either order, and
    whether one warp ran both. Lanes and addresses are examples, which change with the schedule."""
    sides = [write['prior'], write['current']]
    operations = [side['operation'] for side in sides]
    return (sides[1]['space'], *sorted((op['kernel_index'], op['source_op_id']) for op in operations),
            operations[0]['global_warp_id'] == operations[1]['global_warp_id'])


def without_note(report):
    """The report without racecheck's `note`, which says that its verdict leaves its same-value writes open: for a verdict
    that covers them (settle)."""
    return {key: value for key, value in report.items() if key != 'note'}


def without_verdict(report, writes, first, why):
    """The report as incomplete, with these same-value writes: races unless their values are always equal, which is open."""
    races = [{'status': 'incomplete', 'kind': 'data_race', 'message': f"{write['message']} on zeros", 'details': {
        **write, 'status': 'incomplete', 'kind': 'data_race', 'access_pair': 'write_write'}} for write in writes]
    findings = [*races, *(report.get('findings') or [])]
    counts, total = {}, len(findings)
    if isinstance(report.get('findings_total'), int):
        counts['findings_total'] = total = report['findings_total'] + len(races)
    # The summary in the checker's own words (checker_report.to_dict): the first run's said that it was clean.
    return {**report, 'verdict': 'incomplete', 'findings': findings, **counts,
            'summary': f"racecheck INCOMPLETE ({total} findings, native execution)",
            'inputs': SAME_VALUE_KEPT.format(first=first, why=why)}


# A check that stopped on zeros has no verdict yet. Its run on random data may only add a proven defect, so it ends early
# rather than cost the check a time limit: after STOPPED_RUN_SECONDS, and at the latest STOPPED_RUN_END seconds after the
# process began, half of the CPU gate's first limit (task_registry.CPU_GATE_SECONDS), whose longer retry it must not start.
STOPPED_RUN_SECONDS = 120
STOPPED_RUN_END = 300
BEGAN = time.monotonic()


def cut_short():
    """Tell Steps that a time limit, or trouble of its own, ended a part of the step that runs: the step is not kept."""
    if STEPS:
        STEPS.cut = True


def in_time(run, seconds):
    """(run()'s report from a forked child, None), or (None, why there is none: a key of SECOND_RUN)."""
    try:
        report, why = _forked(run, seconds) if seconds > 0 else (None, 'no time')
    except OSError:  # no process or temporary file
        report, why = None, 'failed'
    if report is None:
        cut_short()
    at('preparing', fresh=True)  # what the child's simulation said last is of a process that is gone
    return report, why


def _forked(run, seconds):
    parent = os.getpid()
    with tempfile.TemporaryFile() as answer:
        child = os.fork()
        if child == 0:
            code = 1
            try:
                import ctypes
                ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
                with contextlib.suppress(OSError):  # at the memory limit the kernel ends this process, not the check
                    Path('/proc/self/oom_score_adj').write_text('1000')
                if os.getppid() == parent:
                    answer.write(json.dumps(run(), default=str).encode())
                    answer.flush()
                    code = 0
            finally:
                os._exit(code)
        end, status, why = time.monotonic() + seconds, None, 'failed'
        try:
            while status is None and time.monotonic() < end:
                done, ended = os.waitpid(child, os.WNOHANG)
                status = ended if done else time.sleep(0.05)
        finally:
            if status is None:
                why = 'late'
                os.kill(child, signal.SIGKILL)
                os.waitpid(child, 0)
        if status != 0:
            return None, why
        answer.seek(0)
        return json.loads(answer.read()), None


def settle(mode, func, spec, normalized, zeros, normalization, reached=None, unwritten=None):
    """The report of synccheck or racecheck on a kernel, with the inputs it speaks for in `inputs`.

    The checks run a kernel on zeros and the task's integer inputs (control_input_runs). That settles a kernel in
    which no data value can steer the check (checker_compat.data_independent), unless racecheck let unordered writes
    pass because they stored the same value (unproven_writes): zeros are equal whatever the kernel computes. Any other
    kernel that passes is checked once more, on every CTA, on random data beside the integer inputs it passed with
    (and the ones that follow, after an error there that proves no defect, or after any error there if the first run
    left same-value writes unproven). It passes only if both runs do. A second run that does not finish leaves the
    kernel without a verdict, also one with same-value writes, and so does a kernel there is no data for.

    A run on zeros that stopped on an error of which no finding proves a defect (stopped_on_unproven) gives no verdict,
    but the kernel may still have a defect that random data shows. Such a kernel gets its second run too, for a limited
    time (STOPPED_RUN_SECONDS), if data can steer it or it made unproven same-value writes. Only a proven defect there
    counts; otherwise the first report stands and `inputs` says what became of the second run (SECOND_RUN).

    The second run proves a same-value write only if it passes, holds data in every input, and made the same pair of
    writes, as it does when no data steers the kernel. A write that is not proven, or that no data could tell, leaves the
    kernel without a verdict: it is a race by the rules only if the values can differ, which nothing shows then.

    reached: a list that takes, for each set of runs, whether the one that settled it was the last, with the public case's
    values (at_buffer_end). unwritten: a list that takes never_written of each run."""
    import tirx_harness

    def full(inputs):  # on copies: the simulator writes into the arrays it is given
        copies = {name: array.copy() for name, array in inputs.items()}
        return noted(getattr(tirx_harness, mode)(normalized, copies).to_dict())

    def noted(report):
        if unwritten is not None:
            unwritten.append(never_written(report))
        return report

    def first(inputs):
        counts = {}
        report = representative_check(mode, normalized, inputs, counts)
        # Its same-value writes have no ids, which a kernel that data steers needs for the comparison with the second run.
        if report is None or (unproven_writes(mode, report) and not independent):
            return full(inputs)
        normalization.update(counts)
        return noted(report)

    def every_cta():  # the second run is not reduced: with_grid must not say that only some CTAs were simulated
        if normalization and 'checked_ctas' in normalization:
            normalization['full_run_too'] = True

    passes = lambda report: diagnostic({'tool': mode, 'report': report})['failure_kind'] is None
    checked = lambda run: INPUTS_CHECKED.format(values=run[1]) if run[1] else ZEROS_ONLY
    runs = control_input_runs(func, spec, zeros)
    given = [name for name in zeros if runs[-1][0][name] is not zeros[name]]
    independent, _ = data_independent(normalized, given)
    report, run = checked_on(runs, first)
    reached = [] if reached is None else reached
    reached.append(run is runs[-1])
    writes = unproven_writes(mode, report)
    stopped = stopped_on_unproven(report)
    if independent and not (writes and (passes(report) or stopped)):
        return {**report, **({'inputs': checked(run)} if run[1] else {})}
    if not passes(report) and not stopped:
        return {**report, 'inputs': checked(run)}
    try:
        values, data = data_inputs(func, spec, zeros, given)
    except Exception:
        if stopped:
            return {**report, 'inputs': checked(run)}
        raise
    names = ', '.join(name for name in zeros if name in values)
    rest = [name for name in zeros if name not in values and name not in given]
    zeroed = f"; {', '.join(rest)}: zeros" if rest else ''
    if stopped:
        left = min(STOPPED_RUN_SECONDS, BEGAN + STOPPED_RUN_END - time.monotonic())
        if not values:
            return {**report, 'inputs': checked(run)}
        second, why = in_time(lambda: full({**run[0], **values}), left)
        if second is None or not any(proven_defect(f) for f in second.get('findings') or []):
            return {**report, 'inputs': checked(run) + SECOND_RUN[why].format(data=data, names=names)}
        every_cta()
        given = GIVEN.format(values=run[1]) if run[1] else ''
        return {**without_note(second), 'inputs': DATA_RUN.format(data=data, names=names, given=given, rest=zeroed)
                + ZEROS_STOPPED.format(names=names)}
    if writes and not values:
        return without_verdict(report, writes, checked(run), NO_TELLING_DATA)
    if not values:
        raise CheckerUnsupportedError(NO_DATA.format(given=f' but {run[1]}' if run[1] else ''))

    def said(on):  # the zeros ran on `run`'s integer inputs, which are not this run's if the kernel left those since
        beside = lambda text, values: text.format(values=values) if values else ''
        return (DATA_RUN.format(data=data, names=names, given=beside(GIVEN, on[1]), rest=zeroed)
                + ZEROS_TOO.format(names=names, given='' if on is run else beside(ZEROS_GIVEN, run[1])))
    onward = runs[-1:] if run is runs[-1] else runs  # at most two runs: short values, then the case's
    # Equal writes on the short values may be a race that zeros hide, as when a kernel holds the case's own values as
    # constants. It has not accepted the short ones then, and a race there says as little as it does on zeros.
    try:
        second, settled = checked_on(onward, lambda inputs: full({**inputs, **values}), accepted=not writes)
    except Exception as exc:  # from the last run: checked_on goes on after any other
        exc.checked_inputs = said(runs[-1])
        raise
    reached.append(settled is runs[-1])
    if writes and settled is not run:  # the second run left the short values, where the writes were
        report, run = first(settled[0]), settled
        writes = unproven_writes(mode, report)
        if not passes(report):
            return {**report, 'inputs': checked(run)}
    said = said(settled)
    every_cta()
    # A second run that stopped shows neither that the writes of the first are always equal nor that they differ: no verdict.
    if not passes(second):
        found = any(proven_defect(finding) for finding in second.get('findings') or [])
        return {**(without_note(second) if found else second), 'inputs': said}
    if rest:  # an input left at zeros says nothing of its values
        left = writes
    elif independent:  # it ran the same accesses; a reduced launch's report has no ids to compare
        left = []
    else:
        made = {write_site(write) for write in unproven_writes(mode, second)}
        left = [write for write in writes if write_site(write) not in made]
    if left:
        return without_verdict(report, left, checked(run), NOT_PROVEN.format(data=data, names=names, rest=zeroed))
    # Both passed: the report with findings (review level) says more. Its same-value writes are the second run's.
    if report.get('findings'):
        native = {key: value for key, value in (report.get('native') or {}).items() if key != 'same_value_writes'}
        if 'same_value_writes' in (second.get('native') or {}):
            native['same_value_writes'] = second['native']['same_value_writes']
        return {**without_note(report), 'native': native, 'inputs': said}
    return {**without_note(second), 'inputs': said}


# The checks at the buffers' end come after a verdict that would stand without them. That verdict is lost only to an error seen
# there, never to a run there that is late, fails or finds nothing, so that run is in a process of its own and ends END_RUN_LEFT
# seconds before the limit of the CPU gate. The check that decides about an error may use the first gate run up: a gate
# that reaches its limit is run again with GATE_LONG_LIMIT (task_registry.ESCALATION_SECONDS). There it ends before the limit
# too, and its margin END_RUN_LEFT_LONG also holds the compile that follows a check without a verdict.
# In a command, whose limit is not the gate's, each run takes at most half of the time left, which the later steps of a probe need too.
GATE_LONG_LIMIT = 1800
END_RUN_LEFT, END_RUN_LEFT_LONG = 60, 120
END_RUN_LAST = 540  # where nobody told a limit: seconds after this process began


def gate_limit():
    """(the limit of this CPU gate run in seconds, when it ends), as enroot_worker.gate_limit tells it; None elsewhere. Read
    before a kernel's file runs."""
    try:
        limit, end = os.environ.get('TIRX_GATE_LIMIT', '').split()
        return float(limit), float(end)
    except ValueError:
        return None


GATE_LIMIT = gate_limit()
END_CLEAN = ' With {values} the check found no defect either.'
END_SETTLED = (' With {values}, a sequence that ends where the buffers end, it stopped: {message}. That proves no defect, because a '
               'kernel need not accept these values; a check with {own}, which decides, found none.')
END_UNSETTLED = (' With {values}, a sequence that ends where the buffers end, it stopped: {message}. That proves no defect, because a '
                 'kernel need not accept these values; {why}.')
END_NO_VERDICT = ' With {values} it stopped on an error (see next_step), and {why}. So this check has no verdict.'
END_NOT_RUN = {'late': ' A check with {values} was stopped at its time limit.', 'failed': ' A check with {values} ended without a result.',
               'no time': ' There was no time left for a check with {values}.'}


def end_run_seconds(decides=False):
    """The time that a check at the buffers' end, or the one that decides about its error, may still take."""
    if GATE_LIMIT:
        limit, end = GATE_LIMIT
        if limit >= GATE_LONG_LIMIT:
            return end - time.time() - END_RUN_LEFT_LONG
        return float('inf') if decides else end - time.time() - END_RUN_LEFT
    halves = [left / 2 for _, left in timeouts()]
    try:
        halves.append((float(os.environ.get('TIRX_COMMAND_LIMIT', '').split()[1]) - time.time()) / 2)
    except (ValueError, IndexError):  # an older worker
        pass
    return min(halves, default=END_RUN_LAST - (time.monotonic() - BEGAN))


def at_buffer_end(mode, func, spec, normalized, zeros, report, reached, unwritten=None):
    """settle's report, or the error that the kernel makes where its buffers end (public_case.END_INPUTS).

    Only for synccheck, and only for a submission that passed on its task's short inputs: they end long before the buffers,
    so an access past a buffer's end was not seen. reached: whether a run that settled it had the public case's values, which
    reach the end themselves. A test kernel (--entry) is left out: its buffers may be smaller than the task's.
    A kernel need not accept these inputs either, so an error on them proves nothing, and the kernel is checked on the public
    case's values: an error there is the report, and a check there that ends without one keeps settle's. When that check does
    not finish, the error is undecided and the kernel gets no verdict (undecided_end). The data are zeros in both runs, also
    for a kernel that data can steer."""
    if mode != 'synccheck' or not spec['parameters'] or reached or not finished_without_error(report) or diagnostic(
            {'tool': mode, 'report': report})['failure_kind']:
        return report
    task = registry_task() if any(str(param.dtype) in CONTROL_DTYPES for param in func.params) else None
    end = task and task_inputs(task, func, spec, zeros, 'end')
    if not end:
        return report
    import tirx_harness

    def on(inputs, decides=False):
        return in_time(lambda: getattr(tirx_harness, mode)(normalized, {n: a.copy() for n, a in inputs.items()}).to_dict(),
                       end_run_seconds(decides))

    def said(text, **values):
        return {**report, 'inputs': report.get('inputs', '') + text.format(values=end[1], **values)}
    last, why = on(end[0])
    if last is not None and unwritten is not None:
        unwritten.append(never_written(last))
    if last is None:
        return said(END_NOT_RUN[why])
    if finished_without_error(last):
        return said(END_CLEAN)
    own = task_inputs(task, func, spec, zeros, False)
    # Only an error is worth the gate's longer run: without one, a check that does not finish leaves the pass.
    decides, why = on(own[0], decides=last.get('verdict') == 'error')
    if decides and (decides.get('verdict') == 'error' or any(proven_defect(f) for f in decides.get('findings') or [])):
        return {**decides, 'inputs': INPUTS_CHECKED.format(values=own[1])}  # no verdict when nothing there is a proven defect
    message = next((str(f['message']) for f in last.get('findings') or [] if f.get('message')), 'without a finding').rstrip('.')[:300]
    if decides and finished_without_error(decides):
        return said(END_SETTLED, message=message, own=own[1])
    open_ = check_record.END_WHY[why].format(own=own[1])
    if last.get('verdict') != 'error':  # as at an operation the checker cannot model: it says nothing of the kernel
        return said(END_UNSETTLED, message=message, why=open_)
    return undecided_end(mode, said(END_NO_VERDICT, why=open_), last, {'values': end[1], 'own': own[1], 'why': why})


def undecided_end(mode, report, last, end_run):
    """The report as incomplete, with the findings of the run at the buffers' end, whose error nothing decided. The first has
    end_run: the values of that run, those of the one that decides and why that has no result (check_record.END_WHY)."""
    findings = [f for f in last.get('findings') or [] if isinstance(f, dict)] or [
        {'kind': 'checker_error', 'message': 'an error without a finding'}]
    findings = [{**f, 'status': 'incomplete'} for f in findings]
    findings[0]['end_run'] = end_run
    counts, total = {}, len(findings) + len(report.get('findings') or [])
    if isinstance(report.get('findings_total'), int):
        counts['findings_total'] = total = report['findings_total'] + len(findings)
    return {**report, 'verdict': 'incomplete', 'findings': [*findings, *(report.get('findings') or [])], **counts,
            'summary': f'{mode} INCOMPLETE ({total} findings, native execution)'}


def with_checked_inputs(result, exc):
    """A failed check's result, with the inputs it stopped on (settle) after its error."""
    note = getattr(exc, 'checked_inputs', None)
    return {**result, 'error': f"{result['error']}\n{note}"} if note else result


def check_declared(func, spec):
    """ValueError when the task's kernel does not declare the task's buffers, as evaluate refuses it when it compiles the
    kernel (task_worker.check_parameters). A probe passed with uint32 OFFSETS that evaluate then refused."""
    for i, param in enumerate(func.params):
        static_shape(param, spec, i)
    try:
        import importlib
        import task_worker
        oracle = importlib.import_module(spec['oracle']['module'].removesuffix('.py'))
    except (ImportError, KeyError):  # not in a task's sandbox
        return
    task_worker.check_parameters(oracle, func.params)


# numsim's error for a raw pointer past the end of a buffer names neither: two GDN prefill episodes read
# "buffer physical_pointer: pointer byte range [16777216, 16777220) exceeds 16777216 bytes".
PAST_BUFFER = re.compile(r'buffer physical_pointer: pointer byte range \[\d+, \d+\) exceeds (\d+) bytes')
PAST_PARAMETERS = ('The error records no {missing}. If the buffer is a parameter, it is one with exactly {size} bytes: {names}.')


def names_place(exc, source=''):
    """Whether the engine recorded the kernel line of the error that stopped a simulation."""
    recorded = getattr(exc, 'finding', None)
    return bool(recorded and check_record.finding_record(recorded, checked_kernel(source))['places'])


def past_parameters(error, inputs, placed=False):
    """PAST_PARAMETERS for that error, from the arrays the kernel ran on; None when no parameter has the size. placed: names_place."""
    found = PAST_BUFFER.search(error)
    names = [name for name, array in inputs.items() if found and array.nbytes == int(found[1])]
    return PAST_PARAMETERS.format(missing='buffer name' if placed else 'kernel.py line and no buffer name', size=found[1], names=', '.join(names)) if names else None


# The types of numsim's errors for an access outside a buffer, which prove it on the inputs of its case. The first are measured on the
# whole memory: a pointer counts from the start of its parameter, or of the CTA's shared memory whichever array it was formed from
# (engine-rs operand.rs canonicalize_pointer_buffer), so a step from one shared array into its neighbour gives none of them.
OUTSIDE_MEMORY = ('outside_memory', 'outside_shared_memory')
# outside_array is measured from the array that the access names. In shared memory the address can be inside a neighbour from the
# same pool, which the GPU allows, so it proves an error only for an array that the message names as a parameter, and for an
# element where the kernel reads and writes none of shared memory by index: the array is then thread-local or a parameter.
ARRAY_NAMED = re.compile(r'out-of-bounds access: (?:buffer (?P<name>[^\s:]+): )?(?P<element>buffer element |negative buffer index )?')
PERHAPS_SHARED = ('The access is outside the array it was addressed from. The error does not say that this array is a parameter; if it '
                  "is a shared-memory array, the address can still be inside the CTA's shared memory.")


def indexes_shared(func):
    """Whether the kernel can read or write shared memory by element index, itself or in a tile operation, neither of which
    a txl kernel may; True when unknown."""
    try:
        from tirx_kernels.tirx_lite.low_level_ir import inspect_low_level_ir
        return any(finding.kind == 'tile_op' or str(finding.scope).startswith('shared')
                   for finding in inspect_low_level_ir(func).violations)
    except Exception:
        return True


def outside_access(exc, inputs, func):
    """(whether numsim's error proves an access outside a parameter or outside the CTA's shared memory, PERHAPS_SHARED for
    one that it does not prove, else None)."""
    recorded = getattr(exc, 'finding', None) or {}
    error_type = (recorded.get('details') or {}).get('error_type')
    if error_type != 'outside_array':
        return error_type in OUTSIDE_MEMORY and finding_class(recorded) == 'proven', None
    array = ARRAY_NAMED.search(str(exc))
    proven = array is not None and (array['name'] in inputs or array['element'] is not None and not indexes_shared(func))
    return proven, None if proven else PERHAPS_SHARED


def check_registry_task(path, mode, spec):
    """One check of a kernel: the task's entry and buffers, and its oracle's NumSim case. A test
    kernel (check's entry) has a spec of its name and parameters None: no parameter rule, no oracle."""
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode}
    entry, parameters = spec['entry'], spec['parameters'] and tuple(spec['parameters'])
    stage = 'source_contract'
    at('loading', fresh=True, check=mode, source=os.path.realpath(path))
    try:
        validate(source, entry=entry, parameters=parameters)
        stage = 'trace_error'
        func = bounded_load(path, entry=entry, parameters=parameters)
        at('preparing', iterations=False)
        if parameters:
            check_declared(func, spec)
        check_expression_size(func)
        note_warnings(func, path)
        note_mbarriers(func, path, source)
        refuse_uncompilable(func, path, source)
        import numpy as np
        import tirx_harness
        inputs = {str(param.name): np.zeros(static_shape(param, spec, i), dtype=storage_dtype(param.dtype))
                  for i, param in enumerate(func.params)}
        if mode in ('synccheck', 'racecheck', 'numsim'):
            stage = 'checker_execution'
            analysis_func, refolded = checked_loop_form(path, source, func, entry=entry, parameters=parameters)
            normalized, normalization = normalize_for_checks(with_target_arch(analysis_func))
            normalization['verified_refolded_loops'] = refolded
            at('preparing', iterations=check_record.loops_kept({'analysis_normalization': normalization}))
        if mode in ('synccheck', 'racecheck'):
            reached, unwritten = [], []
            report = settle(mode, func, spec, normalized, inputs, normalization, reached, unwritten)
            report = at_buffer_end(mode, func, spec, normalized, inputs, report, any(reached), unwritten)
            note_outputs(report, func, spec, unwritten)
            report['analysis_normalization'] = normalization
            note_tensor_maps(report, func, path, source)
            note_groups(report, func)
        elif mode == 'numsim':
            from public_case import registry_case
            report = {**run_numsim(registry_case(spec), func, normalized, inputs),
                      'analysis_normalization': normalization}
            seen = check_record.register_never_set(report.pop('register_reads', None), checked_kernel(source))
            if seen:
                report['register_never_set'] = seen
        else:
            stage = 'compile_error'
            report = dump_report(func, path)
            COMPILED.add(source)
        result = {**identity, 'report': report}
        result = {**diagnostic(result), **result}
        return with_compiler_answer(result, func, source, spec, path) if mode in ('synccheck', 'racecheck') else result
    except Exception as exc:
        said = explain(source, entry, parameters, stage, exc, path=path)
        proven, note = False, None
        if mode == 'numsim' and stage == 'checker_execution':
            proven, note = outside_access(exc, inputs, func)
            note = note or past_parameters(str(exc), inputs, names_place(exc, source))
        result = with_checked_inputs(failure(identity, stage, exc, f'{said}\n{note}' if note else said, source), exc)
        if proven and WARNINGS is not None:  # only the model's own check: no evaluation runs numsim
            result.update(stage=mode, failure_kind='out_of_bounds')
        from tirx_harness.numsim import UnsupportedTIRxError
        unsupported = stage == 'checker_execution' and isinstance(exc, UnsupportedTIRxError)
        return with_compiler_answer(result, func, source, spec, path) if unsupported else result


# A checker reports what its simulator does not take, whether the kernel or the simulator is at fault. TIRx decides which:
# an argument that TIRx refuses is the kernel's error, one that it compiles is a gap of the simulator. A blockwise FP8 episode
# spent 17,000 tokens on "NumSim does not yet support ... invalid dtype combination ... A=e4m3", a name that TIRx takes.
REFUSED = 'The kernel does not compile, whatever the simulator supports: {error}'
REFUSED_STEP = ('Compiling the kernel to CUDA and PTX failed, which is an error in the kernel. {tool} also stopped, at an operation '
                'or argument that its simulator does not take.')
COMPILES_STEP = ('The kernel compiles, so TIRx accepts the operation or argument that the reason names; the simulator does not support '
                 'it. The CPU analysis is incomplete, which is not evidence of a wrong result.')
COMPILED = set()  # the sources that this command has compiled


def with_compiler_answer(result, func, source, spec, path):
    """The result of a check that met something its simulator does not support, with `compiles`: True, or what the compiler said
    when it refused the kernel (compile_error's text). Only the model's own check; status and failure kind stay, and so does the
    whole result where the compiler gave no answer: a missing compiler file or memory is no error of the kernel."""
    if WARNINGS is None or result.get('failure_kind') != 'checker_unsupported' or misaligned_tensor(result) or (
            'error' not in result and not met_unsupported(result['report'])):
        return result
    if source not in COMPILED:
        try:
            compile_apart(func, path)
        except TVMCompileError as exc:
            if ENVIRONMENT_ERRORS.search(str(exc)):
                return result
            said, text = explain(source, spec['entry'], tuple(spec['parameters'] or ()), 'compile_error', exc, path=path), str(exc)
            answer = {'compiles': said.replace(text, endless_iteration.compiler_errors(text, EXPLAINED_CHARS, generated=False) or text)}
            if 'error' in result:
                answer['compiles'] = said.replace(text, endless_iteration.compiler_errors(text, ERROR_KEPT // 2) or text)
            return {**result, **answer}
        except Exception:  # not the compiler's answer
            return result
        COMPILED.add(source)
    return {**result, 'compiles': True}


def met_unsupported(report):
    """Whether a check stopped at something that its simulator does not support, not at a limit or an open question."""
    return any(isinstance(f, dict) and (f.get('details') or {}).get('reason') == 'native_frontend_unsupported'
               for f in report.get('findings') or [])


def say_compiler_answer(result):
    """The result with next_step, and reason or error, from `compiles`, which is taken off."""
    answer = result.pop('compiles', None)
    if answer is True:
        result['next_step'] = COMPILES_STEP
    elif answer:
        said = REFUSED.format(error=answer)
        result['next_step'] = REFUSED_STEP.format(tool=result['tool'])
        if 'error' in result:
            result['error'] = f'{said}\n{result["error"]}'[:4000]
        else:
            short = ' '.join(said.split())
            short = short if len(short) <= EXPLAINED_CHARS else ' '.join(said.split('\n', 1)[0].split())
            result['reason'] = clip(short, EXPLAINED_CHARS)
    return result


# The GPU evaluation compiles every candidate for B200 (dump_report's target).
TARGET_ARCH = 'sm_100a'


def with_target_arch(func):
    """The function the checkers analyze, with the CUDA architecture the GPU evaluation compiles for.

    NumSim reads the architecture from backend_config["cuda"]["arch"] (a device entry's, else the
    function's): it selects the launch limits a launch CUDA rejects is checked against, and the TCGEN
    descriptor layout. Without it a kernel is checked against no architecture. An architecture the
    kernel authors is kept; other backend_config keys are kept."""
    existing = func.attrs.get('backend_config') if func.attrs is not None else None
    config = {}
    if existing is not None:
        try:
            config = json.loads(str(existing))
        except ValueError:
            return func
        if not isinstance(config, dict) or not isinstance(config.get('cuda', {}), dict):
            return func
    if 'arch' in config.get('cuda', {}):
        return func
    config.setdefault('cuda', {})['arch'] = TARGET_ARCH
    return func.with_attr('backend_config', json.dumps(config))


class TVMCompileError(RuntimeError):
    """The kernel cannot be built for the GPU: tvm.compile rejected it (TVM lowering or CUDA code
    generation), or NVRTC rejected the CUDA source tvm.compile generated (compile_device_source).
    The GPU evaluation runs the same tvm.compile for the same target in its prepare step
    (task_worker.prepare) and the same NVRTC compile when its measure step loads the library, so it
    fails the same way."""


class ModuleRefused(ValueError):
    """The compiled kernel breaks a rule the GPU evaluation checks on it (factory_contract.module_violations)."""


def compile_device_source(executable):
    """Compile each CUDA module tvm.compile left as raw source, as the GPU load does.

    A tvm.compile whose CUDA code generation runs NVRTC (tvm_callback_cuda_compile; image v12p's does,
    in these CPU sandboxes too) leaves compiled modules, and this has nothing to do. One that does not
    returns a fallback module (cuda_fallback_module.cc) that keeps the generated source and the
    resolved backend_config, and a CUDA-equipped receiver compiles them when it loads the library
    (CUDAModuleCreateImpl -> tvm_callback_cuda_compile, NVRTC by default). This runs that same callback
    on the same source and configuration. Returns the seconds it took."""
    import time
    import tvm_ffi
    started = time.monotonic()
    for module in executable.mod.imports:
        if module.kind != 'cuda':
            continue
        code, fmt, _ = module.get_function('__tvm_cuda_binary')()
        if str(fmt) != 'cuda':
            continue  # already compiled (a CUDA runtime build)
        compile_callback = tvm_ffi.get_global_func('tvm_callback_cuda_compile')
        compile_callback(bytes(code).decode(), module.inspect_source('backend_config'))
    return time.monotonic() - started


# A line of an NVRTC log that states an error (not a warning or a remark).
NVRTC_ERROR_LINE = re.compile(r': (?:catastrophic )?error\b|errors? detected')


def nvrtc_errors_first(text):
    """An NVRTC failure's text with its error lines first: its "NVRTC compilation failed" line, the
    error lines, a blank line, then the whole text. NVRTC's log lists warnings before errors, so the bounded
    compiler_output, which cpu_gate.compiler_diagnosis reads, keeps them. Any other text is returned unchanged."""
    lines = text.splitlines()
    head = next((line for line in lines if line.startswith('NVRTC compilation failed')), None)
    errors = [line for line in lines if NVRTC_ERROR_LINE.search(line)]
    return '\n'.join([head, *errors, '', text]) if head and errors else text


def compile_kernel(func):
    """tvm.compile for sm_100a exactly as task_worker.prepare does, then the NVRTC compile its measure
    step's load runs (compile_device_source); a failure of either is a TVMCompileError."""
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    at('compiling')
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    try:
        with endless_iteration.generated_code():
            executable = tvm.compile(tvm.IRModule({'main': func}), target=target)
        if WARNINGS is not None:  # the model's own check: refuse what prepare refuses here, in the same words
            from factory_contract import module_violations
            refused = module_violations(executable)
            if refused:
                raise ModuleRefused('\n'.join(refused))
        with endless_iteration.generated_code():
            compile_device_source(executable)
        return executable
    except (MemoryError, OSError, RecursionError, ModuleRefused):
        raise
    except Exception as exc:
        # NVRTC runs inside tvm.compile when CUDA code generation compiles the source (this image), or
        # in compile_device_source.
        error = TVMCompileError(str(exc).replace('\0', ''))  # NVRTC's log ends with a NUL
        error.func = func  # for scope_cause
        raise error from exc


def compile_apart(func, path, read=lambda executable: None):
    """read(compile_kernel(func)), which JSON holds, for the model's own check: compiled in a process of its own
    (endless_iteration.in_own_process), so that a compiler that ends its process is a TVMCompileError with the reason, and
    what the check has found is kept. The CPU gate has processes of its own (cpu_gate.preflight)."""
    if WARNINGS is None:
        return read(compile_kernel(func))
    try:
        return endless_iteration.in_own_process(lambda: read(compile_kernel(func)), func, path)
    except endless_iteration.CompilerCrashed as crash:
        error = TVMCompileError(str(crash))
    except endless_iteration.ChildFailed as failed:
        own = {kind.__name__: kind for kind in (TVMCompileError, ModuleRefused)}
        error = (own.get(failed.name) or getattr(builtins, failed.name, RuntimeError))(failed.text)
        error.__cause__ = failed
    error.func = func  # for scope_cause
    raise error


# A compile failure that names the build environment, not the kernel: CUDA headers, the CUDA
# toolkit, a missing tool or package, or NVRTC itself failing without a source diagnostic. The GPU
# evaluation's own prepare step may well succeed, so such a failure is never the kernel's error.
ENVIRONMENT_ERRORS = re.compile(
    r'Cannot find CUDA (?:headers|path)|cuda-bindings. package is not available'
    r'|Failed to (?:create NVRTC program|get (?:CUBIN|PTX)(?: size)?)'
    r'|NVRTC compilation failed(?: \(couldn.t get log\))?: (?:\S*NVRTC_ERROR|-?\d)'
    r'|NVRTC_ERROR_(?:OUT_OF_MEMORY|PROGRAM_CREATION_FAILURE|BUILTIN_OPERATION_FAILURE|INTERNAL_ERROR)'
    r'|cannot open source file|catastrophic error|nvcc: (?:not found|command not found)'
    r'|No such file or directory|Permission denied|out of memory|Cannot allocate memory'
    r'|empty result is generated'
    # A failed allocation, only as a line of its own: a real compile error may quote these words.
    r'|(?m:^(?:InternalError: )?std::bad_alloc$|^memory allocation of \d+ bytes failed$)',
    re.IGNORECASE)


def crash_cause(path):
    """Why the compiler ends its process on this kernel (endless_iteration.select_cause), else None: for the CPU gate."""
    spec = registry_task()
    return endless_iteration.select_cause(load_kernel(path, entry=spec['entry'], parameters=tuple(spec['parameters'])), path)


def compile_check(path):
    """The kernel loaded and compiled as the GPU evaluation's prepare step does (load_kernel, then
    tvm.compile for sm_100a), and nothing else: no PTX/CUDA dump, no checker."""
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': 'compile'}
    spec = registry_task()
    entry, parameters = spec['entry'], tuple(spec['parameters'])
    stage = 'trace_error'
    try:
        func = load_kernel(path, entry=entry, parameters=parameters)
        stage = 'compile_error'
        compile_kernel(func)
    except Exception as exc:
        return failure(identity, stage, exc, explain(source, entry, parameters, stage, exc, path=path))
    return {**identity, 'status': 'passed', 'stage': 'compile', 'failure_kind': None}


def dump_report(func, path):
    from tirx_harness.dump_kernel import dump_module

    def read(executable):
        with endless_iteration.generated_code():
            dump = dump_module(executable, ptx=True, sass=False, arch='sm_100a')
        return {'ok': dump.ok, 'errors': list(dump.errors), 'cuda': str(dump.cuda), 'ptx': str(dump.ptx)}
    dump = compile_apart(func, path, read)
    files = {suffix: '/workspace/' + name for suffix, name in zip(('cuda', 'ptx'), dump_files())}
    write_dump({name: dump[suffix] for suffix, name in zip(('cuda', 'ptx'), dump_files())})
    errors = [endless_iteration.compiler_errors(text, STRING_KEPT) or text for text in dump['errors']]
    return {'ok': dump['ok'], 'errors': errors, **({'compiler_output': dump['errors']} if errors != dump['errors'] else {}), **files,
            'has_tcgen05_mma': 'tcgen05.mma' in dump['ptx']}


# NumSim's error of a deadlock lists every blocked warp and wait, so its last 4,000 characters begin inside one of them:
# a blockwise FP8 episode read "ctions=0/0; warp 4075 awaits mbarrier.try_wait key ..." without the word deadlock.
ERROR_KEPT = 4000
ERROR_CUT = '\n... [{count} characters left out] ...\n'


def simulator_error(error, exc=None, kernel=None):
    """A checker's error text for the model's own check: a deadlock (deadlock_text) in plain words first, or the error that the
    engine recorded with the exception in the form of every error (check_record.stopped_at), and the start and the end of a long one."""
    recorded, found = getattr(exc, 'finding', None), deadlock_text(error)
    if recorded and not found:
        error = error.replace(str(exc), check_record.stopped_at(recorded, kernel or checked_kernel('')))
    text = f'{found}\n{error}' if found else error
    if len(text) <= ERROR_KEPT:
        return text
    cut = ERROR_CUT.format(count=len(text))  # as long as the count of what is left out, or longer
    head = (ERROR_KEPT - len(cut)) * 3 // 4
    tail = ERROR_KEPT - len(cut) - head
    return text[:head] + ERROR_CUT.format(count=len(text) - head - tail) + text[-tail:]


def deadlock_text(error):
    """What an executor's deadlock message says, with the first different waits and the statements that initialize their
    mbarriers; None for any other text."""
    if not re.search(r'(?:^|: )executor deadlock after \d+ polls', error):
        return None
    return say(check_record.finding_record({'kind': 'deadlock', 'message': error}, checked_kernel('')), 'deadlock')


def failure(identity, stage, exc, message=None, source=''):
    # `message` only rewords the error (explain); the stage and failure kind come from exc as before.
    violations = getattr(exc, 'violations', ()) if stage == 'source_contract' else ()
    if isinstance(exc, ModuleRefused):
        stage = 'source_contract'  # its failure kind in the GPU evaluation
    # A reworded source_contract error already names the line and rule; the contract's own traceback
    # (ast internals such as "malformed node or string ... <ast.BinOp>") would only repeat it.
    reworded = stage == 'source_contract' and message is not None and message != str(exc)
    error = message or str(exc)
    # A name hint (explain, NAME_HINT) leads the error; a long error keeps it and its last characters.
    head = error.split('\n', 1)[0] if 'did you mean' in error.split('\n', 1)[0] else ''
    if WARNINGS is not None and stage == 'checker_execution':
        error = simulator_error(error, exc, checked_kernel(source))
    error = error if len(error) <= 4000 else (head + '\n' + error[-(3999 - len(head)):] if head else error[-4000:])
    result = {**identity, 'stage': stage, 'failure_kind': 'checker_unsupported' if isinstance(exc, CheckerUnsupportedError) else stage,
              'error': error}
    if WARNINGS is not None and any(v.rule in ENTRY_RULES for v in violations):  # the model's own check: for with_next_steps
        result['entry_refused'] = True
    if WARNINGS is None and stage == 'checker_execution' and isinstance(getattr(exc, 'finding', None), dict):
        # What the engine recorded of an error that ended the check without a report, for evaluate's result: the model's own
        # check says it in `error`.
        result['error_finding'] = exc.finding
    if not reworded:
        result['traceback'] = traceback.format_exc()[-5000:]
    # Native NumSim exposes unsupported semantics as a typed exception.
    from tirx_harness.numsim import UnsupportedTIRxError
    if isinstance(exc, UnsupportedTIRxError):
        result['failure_kind'] = 'checker_unsupported'
    if isinstance(exc, TVMCompileError):
        # TVM states the diagnostic first and then prints the offending IR. Of a compiler's output, the error is what it says
        # about errors, after the cause that explain found; compiler_output has the output itself, for the report files and
        # the CPU gate (compiler_diagnosis).
        result['compiler'] = 'tvm'
        text = str(exc)
        said, whole = message or text, nvrtc_errors_first(text)
        errors = endless_iteration.compiler_errors(text, max(ERROR_KEPT - (len(said) - len(text)), ERROR_KEPT // 2))
        result['error'] = said.replace(text, errors or whole)[:ERROR_KEPT]
        if errors:
            result['compiler_output'] = said.replace(text, whole)[:ERROR_KEPT]
    return {**result, **diagnostic(result)}


# How far the model's own command is (main sets it): the sandbox stops a command at its time limit, and one check
# or probe can take longer. None in the CPU gate, whose output and files are unchanged.
PROGRESS = None


# An NVFP4 racecheck ran under `timeout 1180` until the sandbox stopped its command at 900 s.
TIME_LEFT = ('{tool}: the `timeout {asked}` around this command ends after the sandbox\'s time limit of {limit} s per command, of '
             'which {left} s are left (plus any time that GPU tools wait or run)')


def duration(text):
    """The seconds of a duration as `timeout` reads it (90, 1.5m), or None."""
    found = re.fullmatch(r'(\d+(?:\.\d*)?|\.\d+)([smhd]?)', text)
    return float(found[1]) * {'': 1, 's': 1, 'm': 60, 'h': 3600, 'd': 86400}[found[2]] if found else None


def timeouts():
    """[(duration as written, seconds until it ends)] of the `timeout` commands that this process runs under."""
    found, pid = [], os.getppid()
    try:
        while pid:
            words = Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').split('\0')[:-1]
            stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
            if words and words[0].rsplit('/', 1)[-1] == 'timeout':
                words = iter(words[1:])
                for word in words:
                    if word in ('-k', '-s', '--kill-after', '--signal'):
                        next(words, None)
                    elif not word.startswith('-'):
                        ran = float(Path('/proc/uptime').read_text().split()[0]) - int(stat[19]) / os.sysconf('SC_CLK_TCK')
                        if duration(word):  # 0: none
                            found.append((word, duration(word) - ran))
                        break
            pid = int(stat[1])
    except (OSError, ValueError, IndexError):
        pass
    return found


def time_left(tool):
    """The line for a command whose own `timeout` ends after the sandbox's limit, which stops it first; else None."""
    try:
        limit, end = os.environ.get('TIRX_COMMAND_LIMIT', '').split()
        left = float(end) - time.time()
    except ValueError:  # an older worker says none
        return None
    asked = min(timeouts(), key=lambda one: one[1], default=None)
    return TIME_LEFT.format(tool=tool, asked=asked[0], limit=limit, left=max(0, round(left))) if asked and asked[1] > left + 1 else None


class Progress:
    """The steps a running command has finished and the one it is in: a line on stream as each changes, and the report
    file, which main replaces with the final report."""

    def __init__(self, mode, path, artifact, stream, saved, runs=True):
        self.mode, self.artifact, self.stream, self.saved = mode, artifact, stream, saved
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None
        self.path, self.expression = path, None
        self.running, self.steps, self.seen_load, self.seen_step = mode, {}, False, False
        late = time_left(mode) if stream is not None and runs else None
        if late:
            self.line(late)
        if mode != 'probe' and runs:  # not when its result was kept (Steps)
            self.line(f'{mode}: loading the kernel')
            self.save()

    def line(self, text):
        if self.stream is not None:
            try:
                os.write(self.stream, (text + '\n').encode())
            except OSError:
                self.stream = None

    def save(self):
        result = {'status': 'unfinished', 'tool': self.mode, 'running': self.running, 'source_sha256': self.sha256}
        if self.expression:
            result['large_expression'] = self.expression
        if self.steps:
            result['report'] = {'steps': self.steps}
        temporary = self.artifact.with_name(self.artifact.name + '.tmp')
        try:
            result = one_shape(self.saved(json.loads(json.dumps(result, default=str))))
            result.update(stage=self.running, failure_kind='checker_execution', next_step=ENDED_NEXT_STEP,  # as ended()
                          command_pid=os.getpid() if PRINTED is None else os.getppid())
            temporary.write_text(json.dumps(result, separators=(',', ':')))
            os.replace(temporary, self.artifact)
        except OSError:
            pass

    def step(self, name, names, steps):
        done = [f'{n} passed' if step['status'] == 'passed' else f'{n} gave no verdict' for n, step in list(steps.items())[-1:]]
        where = '' if self.seen_step else f'; finished steps are saved in {self.artifact}'
        self.running, self.steps, self.seen_step = name, dict(steps), True
        self.line(f'probe: {"; ".join([*done, f"running {name}"])} ({names.index(name) + 1} of {len(names)}){where}')
        self.save()

    def loaded(self):
        if not self.seen_load:
            self.seen_load = True
            self.line(f'{self.mode}: the kernel is loaded' + ('' if self.mode == 'probe' else f'; running {self.mode}'))

    def large_expression(self, size, location):
        """Name the kernel's largest expression, once, on stream and in the report file (ended reads it there)."""
        if self.expression is None:
            self.expression = endless_iteration.said_expression(size, location, self.path, EXPRESSION_CAUSE)
            self.line(f'{self.mode}: {self.expression}')
            self.save()


# The sandbox shows the progress lines after the command's stdout, so the last one stood below the printed result and
# read as a check still running (an MXFP8 episode started a second probe to wait for a failed one). One line closes them.
# It gives the result's reason as well: of 794 checks in 100 episodes, the model cut or filtered the output of all but 4,
# and 773 of them still showed this line, which the shell prints and no pipe behind the check takes.
CLOSING_FINISHED = '{tool} finished: {outcome}; result in {file}{reason}'
CLOSING_REASON = '. Reason: {reason}'
CLOSING_ENDED = '{tool} did not finish: it {how} while {running} was running{open}; result in {file}'


def closing_line(result, reason, file, line=CLOSING_FINISHED, **more):
    """The last progress line of a finished check. reason: the printed result's own, None for a check that passed.
    line, more: another text for it and that text's own fields (Steps.closing)."""
    return line.format(tool=result['tool'], outcome=closing_outcome(result), file=file,
                       reason=CLOSING_REASON.format(reason=' '.join(reason.split())) if reason else '', **more)


def closing_outcome(result):
    """The outcome of a finished check, for its closing progress line; of a probe, that of each step that did not pass, the
    last one first, which the reason is about."""
    steps = (result.get('report') or {}).get('steps') if result.get('tool') == 'probe' else None
    ends = [(outcome(step), name) for name, step in reversed((steps or {}).items()) if outcome(step) != 'passed']
    return ', '.join(f'{end} {"from" if end == "no verdict" else "at"} {name}' for end, name in ends) or outcome(result)


# The steps of a probe. racecheck comes before synccheck, as in the CPU gate (cpu_gate.checks_and_diagnosis): most
# rejected kernels fail it, and a probe that ran synccheck first lost 10 minutes on a race that the gate found in 12 s.
PROBE_STEPS = ('dump', 'racecheck', 'synccheck', 'numsim')


def check(path, mode, entry=None):
    """entry: a test kernel to check instead of the task's (main's --entry); the CPU gate never passes it."""
    if mode == 'probe':
        steps = {}
        names = PROBE_STEPS[:-1] if entry else PROBE_STEPS
        for name in names:
            result = STEPS.find(name) if STEPS else None
            if result is None:
                if PROGRESS:
                    PROGRESS.step(name, names, steps)
                result = check(path, name, entry)
            steps[name] = result
            # A failure ends the probe: a verdict, or a kernel that no step can load or compile. A step without a verdict says
            # nothing about the ones after it: 14 probes in 8 episodes had ended there, two of them before a race.
            if outcome(result) == 'failed':
                break
        # The last step that did not pass is the probe's result: an earlier one had no verdict.
        result = next((one for one in reversed(steps.values()) if one['status'] != 'passed'), result)
        return {**{k: result[k] for k in ('status', 'stage', 'failure_kind')},
                **({'compiles': result['compiles']} if 'compiles' in result else {}),
                'source_sha256': result['source_sha256'], 'tool': mode,
                'report': {'ok': all(x['status'] == 'passed' for x in steps.values()),
                           'steps': steps, 'scope': 'CPU compile/checker probe of a test kernel; no numerical check'
                           if entry else 'CPU compile/checker/numerical probe; no GPU evaluation'}}
    run = lambda: check_registry_task(path, mode, {'entry': entry, 'parameters': None} if entry else registry_task())
    return STEPS.run(mode, run) if STEPS else run()


# A kernel whose threads all write every output can make the checkers return hundreds of thousands
# of findings (and other huge lists or strings); serializing them exhausted the gate's memory and its
# output limit. Results are bounded by construction before anything is serialized. The verdict and
# the other identity/status fields are never altered.
LIST_KEPT = 50
STRING_KEPT = 4096
PROTECTED_KEPT = 1280  # above the longest text of check_record._order with its additions
KEYS_KEPT = 200
FALLBACK_FINDINGS = 5
# proven_findings_total (diagnostic) is the CPU gate's count of a failed check's proven findings, which the
# evaluate result shows; it survives every bound, as the failure kind does.
PROTECTED = ('verdict', 'ok', 'failure_kind', 'status', 'stage', 'source_sha256', 'tool', 'proven_findings_total', 'inputs',
             'output_never_written', 'register_never_set')


def _string(text, keep):
    if len(text) <= keep:
        return text
    head = keep // 3
    return (f'{text[:head]}\n... [{len(text) - keep} characters truncated] ...\n'
            f'{text[len(text) - (keep - head):]}')


def _bound(value, keep=STRING_KEPT, items=LIST_KEPT, depth=0):
    if isinstance(value, str):
        return _string(value, keep)
    if depth > 16:
        return '[nested value truncated]'
    if isinstance(value, (list, tuple)):
        return [_bound(v, keep, items, depth + 1) for v in value[:items]]
    if isinstance(value, dict):
        # Short status fields are copied verbatim (a verdict is never altered); anything else is bounded.
        out = {k: value[k] for k in PROTECTED if k in value and (
            value[k] is None or isinstance(value[k], (bool, int, float))
            or (isinstance(value[k], str) and len(value[k]) <= PROTECTED_KEPT))}
        for index, (key, item) in enumerate(value.items()):
            if index >= KEYS_KEPT:
                out['keys_total'] = len(value)
                break
            if key in out:
                continue
            out[key] = _bound(item, keep, items, depth + 1)
            if isinstance(item, (list, tuple)) and (key == 'findings' or len(item) > items):
                # Bounding twice keeps the original count.
                earlier = value.get(f'{key}_total')
                total = max(len(item), earlier if isinstance(earlier, int) else 0)
                out[f'{key}_total'] = total
                out[f'{key}_truncated'] = total > min(len(item), items)
        return out
    return value


def _size(value):
    return len(json.dumps(value, separators=(',', ':'), default=str).encode())


BOUNDED = 'over {budget} bytes: only status, counts and the first findings are kept'
# The model's printed result (compact): over budget, each check (and each probe step) keeps its status,
# error, next step, counts and its first findings in the report's order (a failed check lists the
# findings that prove a defect first), each finding cut to COMPACT_KEYS.
BOUNDED_COMPACT = ('over {budget} bytes: each check keeps its status, counts and first findings in report order, '
                   'each without its details; findings_not_shown counts the rest. The saved report is the '
                   'full_report file.')
COMPACT_TIERS = ((512, FALLBACK_FINDINGS), (256, 3), (128, 1), (64, 1))
PASSED_STEP_FINDINGS = 2
COMPACT_KEYS = ('status', 'kind', 'proven', 'where', 'cause', 'message')


def compact_finding(finding, keep):
    """A finding cut to COMPACT_KEYS, each string kept to `keep` characters."""
    if not isinstance(finding, dict):
        return _bound(finding, keep, 10)
    return {k: _bound(finding[k], keep, 10) for k in COMPACT_KEYS if k in finding}


def bound_result(result, budget, compact=False):
    """A result whose compact JSON is at most `budget` bytes; same verdict and status fields.

    Lists keep their first LIST_KEPT entries (checker order) with <field>_total, strings keep
    STRING_KEPT characters around a marker. Over budget, only the identity, status, verdict,
    counts and the first FALLBACK_FINDINGS findings remain. With compact (the model's printed
    result), each finding left is compact_finding and each probe step keeps its own error, next step
    and findings, over COMPACT_TIERS; the CPU gate bounds its results without it, as before.
    """
    bounded = _bound(result)
    if _size(bounded) <= budget:
        return bounded

    def fallback(report, keep, findings):
        if not isinstance(report, dict):
            return _bound(report, keep, 10)
        out = {k: report[k] for k in PROTECTED if k in report and not isinstance(report[k], (dict, list))}
        for key, item in report.items():
            if key.endswith(('_total', '_truncated')) and not isinstance(item, (dict, list, str)):
                out[key] = item
        if compact and isinstance(report.get('mismatches'), list):
            out['mismatches'] = _bound(report['mismatches'], keep, 10)
        if isinstance(report.get('findings'), list):
            if compact:
                kept = [compact_finding(f, keep) for f in report['findings'][:findings]]
                out['findings'] = kept
                total = report.get('findings_total')
                total = max(total if isinstance(total, int) else 0, len(report['findings']))
                if total > len(kept):
                    out['findings_not_shown'] = total - len(kept)
            else:
                out['findings'] = [_bound(f, keep, 10) for f in report['findings'][:findings]]
        if isinstance(report.get('steps'), dict):
            # Compact: a probe step is a whole check result, and keeps its error, next step and its own
            # report's findings as a single check does; a step that passed keeps at most
            # PASSED_STEP_FINDINGS of its findings (review level), so the failed step's come first.
            out['steps'] = {name: (step_fallback if compact else fallback)(step, keep, findings)
                            for name, step in report['steps'].items()}
        loops = (report.get('analysis_normalization') or {}).get('verified_refolded_loops') \
            if isinstance(report.get('analysis_normalization'), dict) else None
        if loops is not None:
            out['analysis_normalization'] = {'verified_refolded_loops': loops}
        out['bounded'] = (BOUNDED_COMPACT if compact else BOUNDED).format(budget=budget)
        return out

    def step_fallback(step, keep, findings):
        out = fallback(step, keep, findings)
        if not isinstance(step, dict):
            return out
        out.pop('bounded', None)
        for key in ('next_step', 'error'):
            if isinstance(step.get(key), str):
                out[key] = _string(step[key], keep * 2)
        if isinstance(step.get('report'), dict):
            shown = findings if step.get('status') != 'passed' else min(findings, PASSED_STEP_FINDINGS)
            out['report'] = fallback(step['report'], keep, shown)
            out['report'].pop('bounded', None)
        return out

    tiers = COMPACT_TIERS if compact else ((512, FALLBACK_FINDINGS), (128, FALLBACK_FINDINGS), (64, 0))
    for keep, findings in tiers:
        small = {k: bounded[k] for k in PROTECTED if k in bounded and not isinstance(bounded[k], (dict, list))}
        for key in ('next_step', 'error'):
            if isinstance(bounded.get(key), str):
                small[key] = _string(bounded[key], keep * 2)
        small['report'] = fallback(bounded.get('report'), keep, findings) if 'report' in bounded else None
        if small['report'] is None:
            del small['report']
        if isinstance(bounded.get('compile_diagnostic'), dict):
            small['compile_diagnostic'] = _bound(bounded['compile_diagnostic'], keep, 10)
        if isinstance(bounded.get('unclassified_finding_kinds'), list):
            small['unclassified_finding_kinds'] = bounded['unclassified_finding_kinds'][:10]
        if _size(small) <= budget:
            return small
    return {k: bounded[k] for k in PROTECTED if k in bounded and not isinstance(bounded[k], (dict, list))}


# The model's tool output shares the 16,000-byte capture of a sandbox command with its stderr.
PRINTED_BUDGET = 12_000
SAVED_BUDGET = 1_000_000


# ---- Where each finding is, for the model's own check (main) --------------------------------------
# A finding's operations record their kernel.py statement as a source span (one span, or a sequential
# list from the outer call down to the statement). An operation a finding records without a span, or
# names only by id in its message (kernel:<k>/.../source:op:<id>), is the same operation as the one with
# that kernel index and id that another finding of the same report records with a span: that is its
# line. Ids are per kernel, so an operation whose kernel index is not known is not looked up. A finding with no
# kernel.py line of an operation at all says what is known: the operation's TIR text, and the line of
# the kernel or launch the checker attributes the whole finding to. The CPU gate's results carry none.
NO_LINE = check_record.NO_LINE
# The name of the file that main checks. The texts of this file say kernel.py; for a check of /workspace/kernel2.py
# file_named puts the file's own name before their line numbers. A SwiGLU episode read "no kernel.py line recorded"
# for a wait at line 133 of its kernel2.py and changed another barrier.
KERNEL_FILE = 'kernel.py'
KERNEL_PATH = None  # its path, when the name is another: a span of the library's pipeline.py is not the model's file
KERNEL_PLACE = re.compile(r'(?<![\w/.-])kernel\.py(?=:\d)|(?<=\bno )kernel\.py(?= line recorded)')


def file_named(node, file=None):
    """A result, or a text of it, with file (KERNEL_FILE) as the file of its line numbers. The checker's own details stay."""
    file = file or KERNEL_FILE
    if file == 'kernel.py':
        return node
    if isinstance(node, dict):
        return {k: v if k == 'details' else file_named(v, file) for k, v in node.items()}
    if isinstance(node, list):
        return [file_named(value, file) for value in node]
    return KERNEL_PLACE.sub(lambda _: file, node) if isinstance(node, str) else node


def with_where(result, source):
    """The result with `where` on every finding of its report and of each probe step's report."""
    report = result.get('report')
    if not isinstance(report, dict):
        return result
    if isinstance(report.get('steps'), dict):
        for step in report['steps'].values():
            if isinstance(step, dict):
                with_where(step, source)
    findings = report.get('findings')
    if isinstance(findings, list):
        kernel = checked_kernel(source)
        operations = check_record.operation_lines(findings, kernel)

        def located(finding):
            record = check_record.finding_record(finding, kernel, operations)
            cause = say(record, 'cause')
            return {**{k: finding[k] for k in ('status', 'kind') if k in finding}, 'where': say(record, 'where'),
                    **({'cause': cause} if cause else {}), **finding, **({'message': say(record, 'message')} if finding.get('message') else {})}
        report['findings'] = [located(f) if isinstance(f, dict) else f for f in findings]
    return result


def race_next_step(result, source=''):
    """The order that the first proven finding of a failed check misses, when it is a race (of a probe's first failed step);
    None for any other result."""
    report = result.get('report') if isinstance(result.get('report'), dict) else {}
    if result.get('failure_kind') != 'checker_findings':
        return None
    if isinstance(report.get('steps'), dict):
        steps = (step for step in report['steps'].values() if isinstance(step, dict)
                 and step.get('failure_kind') == 'checker_findings')
        return race_next_step(next(steps, {}), source)
    findings = report.get('findings') if isinstance(report.get('findings'), list) else []
    kernel, known = checked_kernel(source), check_record.loops_kept(report)
    return check_record.order_step([check_record.finding_record(f, kernel, loops_known=known) for f in findings
                                    if isinstance(f, dict) and proven_defect(f)])


def stop_text_growth(result):
    """How many bytes longer a result is by the text of what stopped it (with_next_steps) than by the generic texts it
    replaces: added to the printed budget, so that the text displaces no finding."""
    steps = (result.get('report') or {}).get('steps') if isinstance(result.get('report'), dict) else None
    grown = sum(stop_text_growth(step) for step in steps.values()) if isinstance(steps, dict) else 0
    if result.get('failure_kind') == 'checker_execution' and isinstance(result.get('next_step'), str):
        grown += max(0, _size(result['next_step']) - _size(NEXT_STEPS['checker_execution']))
        said = str((result.get('report') or {}).get('summary') if isinstance(result.get('report'), dict) else '')
        grown += next((len(note) - len(INCOMPLETE) for note in check_record.NOTES.values() if note in said), 0)
        grown += _size({'reason': result['reason']}) if 'reason' in result else 0
    if result.get('failure_kind') == 'checker_findings' and isinstance(result.get('next_step'), str):
        grown += max(0, _size(result['next_step']) - _size(NEXT_STEPS['checker_findings']))
    return grown


# A check of one CTA per class (checker_compat.representative_check) counts what it ran and what the kernel launches. A causal
# prefill episode read "checked_ctas":2,"launched_ctas":64 as a limit of the simulator; 64 was its own launch grid, a quarter of
# the CTAs that the task needs. The gate and the tools that read reports keep the two numbers.
GRID = "{launched} CTAs in the kernel's own launch grid; {checked} of them {were} simulated, and every other one is equivalent to one of these"


GRID_ALL = "{launched} CTAs in the kernel's own launch grid, all of them simulated"
def with_grid(result):
    """The result with `ctas`, in words, for the two counts, in its report and in each probe step's."""
    report = result.get('report') if isinstance(result, dict) else None
    if not isinstance(report, dict):
        return result
    if isinstance(report.get('steps'), dict):
        report = {**report, 'steps': {name: with_grid(step) for name, step in report['steps'].items()}}
    counts = report.get('analysis_normalization')
    if isinstance(counts, dict) and {'checked_ctas', 'launched_ctas'} <= set(counts):
        said = (GRID_ALL if counts.get('full_run_too') else GRID).format(
            launched=counts['launched_ctas'], checked=counts['checked_ctas'], were='was' if counts['checked_ctas'] == 1 else 'were')
        report = {**report, 'analysis_normalization': {
            **{k: v for k, v in counts.items() if k not in ('checked_ctas', 'launched_ctas', 'full_run_too')}, 'ctas': said}}
    return {**result, 'report': report}


PRINTED_KEYS = ('verdict', 'findings', 'findings_total', 'findings_truncated', 'summary', 'inputs',
                'output_never_written', 'analysis_normalization')


# A check stopped_unproven has the error that stopped it and up to 65,536 notes from before it, the checker's cap: their
# number says nothing about the kernel, and the saved report has it.
COUNT_KEYS = ('findings_total', 'findings_truncated', 'findings_not_shown')
COUNT_NOTE = '; findings_not_shown counts the rest'
COUNT_SUMMARY = re.compile(r'\(\d+ findings, ')


def without_counts(result):
    """The printed result without the number of findings of each check that stopped on an unproven error."""
    report = result.get('report')
    if not isinstance(report, dict):
        return result
    if isinstance(report.get('steps'), dict):
        report = {**report, 'steps': {name: without_counts(step) if isinstance(step, dict) else step
                                      for name, step in report['steps'].items()}}
    elif stopped_unproven(result):
        report = {k: v for k, v in report.items() if k not in COUNT_KEYS}
        if isinstance(report.get('summary'), str):
            report['summary'] = COUNT_SUMMARY.sub('(', report['summary'])
    if isinstance(report.get('bounded'), str) and "'findings_not_shown'" not in repr(report):
        report = {**report, 'bounded': report['bounded'].replace(COUNT_NOTE, '')}
    return {**result, 'report': report}


def printed_report(report):
    """The part of a synccheck or racecheck report the model's command prints (the saved one is whole)."""
    return {k: report[k] for k in PRINTED_KEYS if k in report}


def without_compiler_output(result):
    """The printed result without the compiler's whole output, which the saved one has: compiler_output, and the traceback
    of that failure, which repeats it. The errors are in `error`."""
    left_out = ('compiler_output', 'traceback') if 'compiler_output' in result else ()
    result = {k: v for k, v in result.items() if k not in left_out}
    report = result.get('report')
    if isinstance(report, dict):
        report = result['report'] = {k: v for k, v in report.items() if k != 'compiler_output'}
        if isinstance(report.get('steps'), dict):
            report['steps'] = {name: without_compiler_output(step) if isinstance(step, dict) else step
                               for name, step in report['steps'].items()}
    return result


# Every result the model's command prints or saves has the same fields: `reason`, one line that says why the check
# did not pass (null when it passed), and `report`, for a check without one an empty report that says so. Added
# last, so that no other field, status or exit code depends on them.
REASON_CHARS = 300
# An error of the kernel's own code, with the DSL rule or the cause that was found, is kept whole up to here: NVFP4
# episode 19 read "Element writes in txl are calls (txl.assign for a..." in eight turns.
EXPLAINED_CHARS = 700
NO_REPORT = '{tool} produced no report (see reason).'
REPORT_LEFT_OUT = 'The report of {tool} is too large to print; it is in full_report.'
NOT_FINISHED = '{running} had not finished when this was written.'
FINDINGS_REASON = '{count} finding{s}; the first: {kind}: {message} ({where})'
NO_VERDICT_REASON = 'no verdict; the first finding: {kind}: {message} ({where})'
NOT_PASSED = '{tool} did not pass; see report.'
MISMATCH_REASON = 'the NumSim outputs differ from the expected ones{outputs}{counts}; see report.'
MISMATCH_OUTPUT = '{failed} of {checked} elements of {output} are wrong'
MISMATCH_COUNTS = '; of the wrong elements, {counts}'
MISMATCH_INITIAL = '{count} hold the same bytes as before the launch ({meaning})'
MISMATCH_NAN = '{count} were written as NaN'


def last_not_passed(report):
    """The last step of a probe's report that did not pass, which reason and the closing line name; None without one."""
    return next((step for step in reversed(list(report['steps'].values())) if isinstance(step, dict) and reason_of(step)),
                None)


def reason_of(result):
    """The result's reason: the failed step's for a probe, else its error, its first finding or its verdict."""
    if 'reason' in result:
        return result['reason']
    report, tool = result.get('report'), result.get('tool')
    report = report if isinstance(report, dict) else {}
    if result.get('status') == 'unfinished':
        return NOT_FINISHED.format(running=result.get('running') or tool)
    if result.get('failure_kind') is None and 'error' not in result and report.get('ok') is not False:
        return None
    for name, step in reversed((report.get('steps') or {}).items()):  # the last that did not pass (check)
        reason = reason_of(step) if isinstance(step, dict) else None
        if reason:
            # What stopped the check (check_record: stop_reason) stays whole, as in the step.
            whole = len(reason) > REASON_CHARS or reason.startswith('no verdict: ')
            return clip(f'{name}: {reason}', len(name) + 2 + len(reason) if whole else REASON_CHARS)
    findings = [f for f in report.get('findings') or [] if isinstance(f, dict)]
    if isinstance(result.get('error'), str) and result['error'].strip():
        # An error without a full stop ends before our sentence, which stands on a line of its own there.
        reason = re.sub(rf'(?<=[\w)\]])\n(?={re.escape(INCOMPLETE)})', '. ', endless_iteration.without_generated(result['error']).strip())
        if result.get('failure_kind') in ('source_contract', 'trace_error', 'compile_error'):
            # A longer text with a rule, up to there; without one its first line, which a compiler's output may follow.
            said = ' '.join(reason.split())
            if len(said) > EXPLAINED_CHARS and '\nRule: ' not in reason:
                said = ' '.join(reason.split('\n', 1)[0].split())
            if len(said) > REASON_CHARS:
                return clip(said, EXPLAINED_CHARS)
    elif findings:
        first = findings[0]
        record = check_record.finding_record(first, Kernel())
        if 'limit' in record['evidence']:
            return 'no verdict: ' + say(record, 'cause')
        count = max(len(findings), report.get('findings_total') or 0)
        # The place last and whole, so a long message is cut, not the place.
        place = clip(str(first.get('where', NO_LINE)), 120)
        shape = FINDINGS_REASON if result.get('failure_kind') == 'checker_findings' else NO_VERDICT_REASON
        # A race: what is missing, whole, and then as much of the two places as fits.
        missing = say(record, 'missing')
        if missing:
            place = clip(str(first.get('where', NO_LINE)), REASON_CHARS - len(missing) - 60)
        fields = dict(count=count, s='' if count == 1 else 's', kind=first.get('kind'), where=place)
        if first.get('kind') in check_record.INITIALIZED_AGAIN and first.get('cause'):
            return clip(f'{fields["count"]} finding{fields["s"]}; the first: {fields["kind"]}: {first["cause"]}', REASON_CHARS)
        room = REASON_CHARS - len(shape.format(message='', **fields))
        reason = shape.format(message=missing or clip(str(first.get('message')), max(room, 40)), **fields)
    elif result.get('failure_kind') == 'numerical_mismatch':
        parts = [part for part in report.get('mismatches') or [] if isinstance(part, dict)]
        kept = [part['still_initial'] for part in parts if 'still_initial' in part]
        counts, nan = [], sum(part['written_as_nan']['elements'] for part in parts if 'written_as_nan' in part)
        if kept:
            meanings = {part.get('meaning') for part in kept}
            if len(meanings) > 1 or None in meanings:  # outputs that began with different contents, or a stored report
                from public_case import HELD
                meanings = {HELD}  # true of every value
            counts.append(MISMATCH_INITIAL.format(count=sum(part['elements'] for part in kept), meaning=meanings.pop()))
        if nan:
            counts.append(MISMATCH_NAN.format(count=nan))
        wrong = [MISMATCH_OUTPUT.format(**part) for part in parts if part.get('failed') and {'checked', 'output'} <= part.keys()]
        reason = MISMATCH_REASON.format(outputs=': ' + ', '.join(wrong) if wrong else '',
                                        counts=MISMATCH_COUNTS.format(counts=' and '.join(counts)) if counts else '')
        return clip(reason, EXPLAINED_CHARS)
    elif isinstance(report.get('summary'), str):
        reason = report['summary']
    else:
        reason = NOT_PASSED.format(tool=tool)
    return clip(' '.join(reason.split()), REASON_CHARS)


def one_shape(result, whole=None):
    """The result with reason and report on it and on each probe step. whole: the same result before it was cut to
    the printed budget, whose reasons it keeps."""
    whole = result if whole is None else whole
    report = result.get('report')
    if not isinstance(report, dict):
        tool = result.get('tool') or 'the check'
        summary = (REPORT_LEFT_OUT if isinstance(whole.get('report'), dict) and whole is not result
                   and 'error' not in whole and whole.get('status') != 'unfinished' else NO_REPORT).format(tool=tool)
        report = ({'verdict': None, 'findings': [], 'summary': summary} if tool in ('synccheck', 'racecheck')
                  else {'ok': False, **({'steps': {}} if tool == 'probe' else {}), 'summary': summary})
    elif isinstance(report.get('steps'), dict):
        steps = whole['report']['steps'] if isinstance((whole.get('report') or {}).get('steps'), dict) else {}
        report = {**report, 'steps': {name: one_shape(step, steps.get(name)) if isinstance(step, dict) else step
                                      for name, step in report['steps'].items()}}
    first = {k: result[k] for k in ('not_the_submission', 'status') if k in result}
    if 'status' in first:
        # check() itself, whose result the CPU gate and the grade read, says failed or unsupported for a check without a
        # verdict. A SwiGLU probe read "status": "failed" and "no verdict" in one result.
        first['status'] = outcome(result)
    return {**first, 'reason': reason_of(whole), **{k: v for k, v in result.items() if k not in first and k != 'reason'},
            'report': report}


def arguments(argv=None):
    """The command's options, with --entry before or after the file: Python 3.12.3 of the image refuses
    `dump --entry NAME FILE` in parse_args, which gives the optional file its default before it reads --entry."""
    return parser().parse_intermixed_args(argv)


def parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['probe', 'synccheck', 'racecheck', 'dump', 'numsim'])
    parser.add_argument('path', nargs='?', default='/workspace/kernel.py')
    parser.add_argument('--entry', metavar='NAME', help='check the test kernel NAME of the file, with any parameters, '
                        'instead of the submission (dump, synccheck, racecheck, probe)')
    return parser


# A grouped GEMM episode read the probe-report.json of an earlier kernel three times after standalone racechecks of
# later ones: each command writes only its own report file. A report file therefore says which bytes it is about, and a
# check marks the others that are about earlier bytes of the file it checks.
OUTDATED = "When {mode} started at {started}, {name} was sha256 {now}; this report's {tool} checked sha256 {then} at {at}."


def mark_outdated(path, mode, workspace):
    """Put `outdated` first in the finished report files of `workspace` that are about other bytes of the file `path`, and
    remove it from those that are about its present bytes again."""
    try:
        file, now = str(Path(path).resolve()), hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for report in sorted(workspace.glob('*-report.json')):
            try:
                read = report.read_text()
                result = json.loads(read)
                checked = result['checked']
                current = checked['sha256'] == now
                if result['status'] == 'unfinished' or checked['file'] != file or (current and 'outdated' not in result):
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue  # not a report of this tool
            result.pop('outdated', None)
            text = OUTDATED.format(name=Path(path).name, tool=result.get('tool'), then=checked['sha256'][:12],
                                   at=checked['at'], now=now[:12], mode=mode, started=time.strftime(CHECKED_AT))
            # Its own name: checks that run at the same time mark the same reports.
            temporary = report.with_name(f'{report.name}.{os.getpid()}.tmp')
            temporary.write_text(json.dumps({**({} if current else {'outdated': text}), **result}, separators=(',', ':')))
            if report.read_text() == read:  # not a new report of a check that ended meanwhile
                os.replace(temporary, report)
            else:
                temporary.unlink()
    except OSError:
        pass


CHECKED_AT = '%Y-%m-%d %H:%M:%S'

# An MXFP8 episode read for 17 turns the kernel.cuda of an earlier source, which a dump that failed to compile had left.
DUMP_REMOVED = '{files} of an earlier dump: removed when this one started. This dump wrote none.'


def dump_files():
    """The names of the files that a dump writes, after the checked file: a dump of test.py leaves the submission's
    kernel.cuda and kernel.ptx alone (five moe_routing episodes had theirs replaced)."""
    stem = Path(KERNEL_FILE).stem
    return stem + '.cuda', stem + '.ptx'


def write_dump(texts, workspace=Path('/workspace')):
    """Write a dump's files, {name: text}."""
    for name, text in texts.items():
        (workspace / name).write_text(text)
    if STEPS:
        STEPS.dumped = dict(texts)


def remove_dump(workspace):
    """Remove the files an earlier dump of the same file wrote, so that they never stand for a source that did not compile; their names."""
    removed = []
    for name in dump_files():
        try:
            (workspace / name).unlink()
            removed.append(name)
        except OSError:
            pass
    return removed


def note_removed(result, removed, workspace):
    """Say in a dump's result, or in a probe's dump step, that remove_dump's files were not written again."""
    dump = ((result.get('report') or {}).get('steps') or {}).get('dump') if result.get('tool') == 'probe' else result
    wrote = isinstance(dump, dict) and isinstance(dump.get('report'), dict)  # it may be removed again by a dump beside it
    if removed and isinstance(dump, dict) and not wrote and not any((workspace / name).exists() for name in removed):
        dump['dump_files'] = DUMP_REMOVED.format(files=' and '.join(removed))


# ---- The steps of a check, asked for again -----------------------------------------------------------
# A check is one step, a probe up to four of them, and a step runs in the same way in both. In 20 GDN prefill episodes whole
# commands hardly ever repeated, but a racecheck followed a probe of the same bytes, or a probe the racecheck. An episode's
# sandbox with the file CHECK_REUSE (config "check_reuse", enroot_worker) therefore keeps the result of every step that ended
# with a verdict, and every command asks for its steps' results. START_STEPS holds such results of the unchanged start kernel,
# read-only, made in a sandbox like this one before the run (examples/tirx_agent/start_steps.py). The CPU gate has none of it.
CHECK_REUSE = Path('/opt/check_reuse')
START_STEPS = Path('/opt/start_steps')
STEP_STORE = '.cache/tirx-checks'  # in the workspace
REPEATED = 'This is the result of the same check of the same bytes, made {where} at {at}; the check did not run again.'
REPEATED_STEPS = 'Steps that did not run again: {steps}. Each has the result of the same check of the same bytes.'
REPEATED_STEP = '{step} (made {where} at {at})'
HERE, BEFORE = 'in this sandbox', 'before this episode'
CLOSING_REPEATED = '{tool}: {outcome}, from the same check of the same bytes at {at}; result in {file}{reason}'
CLOSING_STEPS = '{tool} finished: {outcome}; not run again: {steps}; result in {file}{reason}'
# The failures of a step that ran to its end. A step without a verdict, and one that stopped before the simulation (a
# load or compile may have met a time limit), runs again.
SETTLED_KINDS = (None, 'checker_findings', 'numerical_mismatch', 'out_of_bounds')
STEP_BYTES, STEPS_KEPT, STORE_BYTES = 8 * 1024**2, 64, 64 * 1024**2
# What a kernel file may use for its bytes alone to decide the check: nothing here reads another file, a clock or chance.
OWN_IMPORTS = frozenset(('__future__', 'collections', 'dataclasses', 'functools', 'itertools', 'math', 'operator',
                         'tirx_kernels', 'tvm_tirx', 'typing'))
OUTSIDE_NAMES = frozenset(('__import__', '__loader__', '__spec__', '__builtins__', 'compile', 'eval', 'exec', 'globals', 'hash',
                           'id', 'input', 'open', 'vars'))
# The command's deadline, which differs in every command (cut_short), and what the shell itself changes.
OTHER_ENVIRONMENT = frozenset(('TIRX_COMMAND_LIMIT', 'TIRX_TIMEOUT_LIMIT', PLACE_FILE, 'PWD', 'OLDPWD', 'SHLVL', '_'))
IMPORT_FILES, IMPORT_BYTES = 100, 64 * 1024**2
STEPS = None  # main's Steps while the model's own check runs in a sandbox with CHECK_REUSE; None in the CPU gate


def self_contained(source):
    """Whether the file's bytes alone decide what it defines, as far as its text shows: False when in doubt."""
    try:
        nodes = list(ast.walk(ast.parse(source)))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    for node in nodes:
        if isinstance(node, ast.Import) and any(name.name.split('.')[0] not in OWN_IMPORTS for name in node.names):
            return False
        if isinstance(node, ast.ImportFrom) and (node.level or node.module.split('.')[0] not in OWN_IMPORTS):
            return False
        if isinstance(node, ast.Name) and node.id in OUTSIDE_NAMES:
            return False
        # Two start kernels set kernel.__annotations__, which the source contract allows; it leads to nothing outside the file.
        if isinstance(node, ast.Attribute) and node.attr.startswith('__') and node.attr != '__annotations__':
            return False
    return True


def digests(files):
    return [[str(file), hashlib.sha256(file.read_bytes()).hexdigest()] for file in files]


def import_files(folders):
    """The files in these folders of the import path; OSError for too many or too large ones, and where an import may read more
    than this walk does: an archive in place of a folder, or a link to a folder, which rglob does not enter."""
    found, size = [], 0
    for folder in folders:
        if folder.exists() and not folder.is_dir():
            raise OSError(f'{folder} is not a folder')
        for file in folder.rglob('*'):
            if '__pycache__' in file.parts:
                continue
            if file.is_symlink() and file.is_dir():
                raise OSError(f'{file} is a link to a folder')
            if file.is_file():
                found.append(file)
                size += file.stat().st_size
            if len(found) > IMPORT_FILES or size > IMPORT_BYTES:
                raise OSError(f'more than {IMPORT_FILES} files or {IMPORT_BYTES} bytes')
    return sorted(found)


def settled(result):
    """Whether a step ran to its end with a verdict."""
    return outcome(result) in ('passed', 'failed') and result.get('failure_kind') in SETTLED_KINDS


class Steps:
    """The step results that a command can use in place of a run, and those that it keeps for later commands.

    One file for each result: the sha256 of the rest, then JSON with the step, the bytes' sha256, the entry, the seconds it
    ran (these four first, for start_steps.kept_seconds), when it ran, check()'s own result, and what else the step left for
    main: WARNINGS, MBARRIERS and the files of a dump. Main words a kept result as it words one of a step that ran.

    Trouble of the store never fails a command: a step without a name, or whose file cannot be read, runs."""

    def __init__(self, path, entry, workspace, find=True):
        """find: whether kept results are used; False where main could not word one."""
        self.path, self.entry, self.workspace, self.finds = str(path), entry, workspace, find
        self.again = {}   # {step: (where, when)} of the steps that did not run again
        self.dumped = {}  # the files of the dump that runs (write_dump)
        self.cut = False  # whether a part of the step that runs did not end by itself (cut_short)
        # As the command began: a library that a step imports may change both for the steps after it.
        self.environment = sorted(item for item in os.environ.items() if item[0] not in OTHER_ENVIRONMENT)
        try:
            folders = dict.fromkeys(Path(entry).resolve() for entry in sys.path)
            writable = [Path(top).resolve() for top in (workspace, tempfile.gettempdir())]  # the sandbox has one in the workspace
            self.imports = [folder for folder in folders if any(folder.is_relative_to(top) for top in writable)]
        except Exception:  # such as a loop of links: no step has a name (key)
            self.imports = None

    def key(self, step):
        """(the name of the step's file, the sha256 of the kernel's bytes, the kernel file's stat), or None where the step
        always runs. The name covers what the result depends on: the bytes, the file's place, the step, the entry, the
        task's files, this checker, the modules a command can write and the environment."""
        try:
            stat = os.stat(self.path)
            source = Path(self.path).read_bytes()
            if self.imports is None or not self_contained(source.decode()):
                return None
            read = [*sorted(Path(__file__).resolve().parent.glob('*.py')), *sorted(TASKS.glob('*.json')),
                    *import_files(self.imports)]
            sha256 = hashlib.sha256(source).hexdigest()
            parts = [sha256, os.path.realpath(self.path), KERNEL_FILE, step, self.entry, digests(read), self.environment]
        except Exception:  # whatever it is, the step can still run
            return None
        name = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
        return f'{name}.json', sha256, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def find(self, step):
        """The kept result of the step for the bytes that the file has now, with a dump's files written; None without one."""
        key = self.key(step) if self.finds else None
        for folder, where in ((START_STEPS, BEFORE), (self.workspace / STEP_STORE, HERE)) if key else ():
            kept = self.read(folder / key[0], step, key[1])
            if kept is None:
                continue
            try:
                write_dump(kept['files'], self.workspace)
            except OSError:
                return None
            WARNINGS[:] = kept['warnings']
            MBARRIERS.clear()
            MBARRIERS.update(kept['mbarriers'])
            self.again[step] = where, kept['at']
            return kept['result']
        return None

    def read(self, file, step, sha256):
        """The content of a step's file; None for a missing, damaged or foreign one."""
        try:
            if not file.is_file() or file.stat().st_size > STEP_BYTES:
                return None
            digest, text = file.read_text().split('\n', 1)
            if hashlib.sha256(text.encode()).hexdigest() != digest:
                return None
            kept = json.loads(text)
            result, files, kept['mbarriers'] = kept['result'], kept['files'], dict(kept['mbarriers'])
            texts = [kept['at'], *kept['warnings'], *files.values()]
            report = result.get('report', {})
            parts = [report, *(report.get('findings') or [])]
            same = (kept['step'], kept['sha256'], result['tool'], result['source_sha256']) == (step, sha256, step, sha256)
            if (same and settled(result) and all(isinstance(text, str) for text in texts)
                    and all(isinstance(part, dict) for part in parts)
                    and all(isinstance(lines, list) for lines in kept['mbarriers'].values()) and kept['path'] in (None, self.path)
                    and set(files) == set(dump_files() if step == 'dump' else ())):
                return kept
        except Exception:
            pass
        return None

    def run(self, step, check):
        """check()'s result, kept if the step ended with a verdict on these very bytes: the file and all else the key covers
        are untouched since before the step.

        A step of which a time limit ended a part is not kept (cut_short): a run of its own (in_time), the walk for warnings
        or for the size of an expression. The limits of checker_compat's two analyses (ANALYSIS_SECONDS, DATA_SECONDS) do not
        count: past one the step runs the fuller check that needs no analysis, whose verdict holds as well, so a slow machine
        can lead to that one being kept."""
        key, at, began = self.key(step), time.strftime(CHECKED_AT), time.monotonic()
        self.dumped, self.cut = {}, False
        result = check()
        seconds = round(time.monotonic() - began, 1)
        if (key is not None and settled(result) and not self.cut and key == self.key(step)
                and (result.get('tool'), result.get('source_sha256')) == (step, key[1])):
            try:
                self.keep(step, key, at, seconds, result)
            except Exception:
                pass  # the next one runs
        return result

    def keep(self, step, key, at, seconds, result):
        if step == 'dump' and dict.fromkeys(dump_files()) | self.dumped != {
                name: (self.workspace / name).read_text() for name in dump_files()}:
            return  # a dump beside this one replaced its files
        content = {'step': step, 'sha256': key[1], 'entry': self.entry, 'seconds': seconds, 'at': at, 'path': None,
                   'result': result, 'warnings': WARNINGS, 'mbarriers': sorted(MBARRIERS.items()), 'files': self.dumped}
        parts, size = [], 0
        for part in json.JSONEncoder().iterencode(content):  # a report can be too large to write out at all (bound_result)
            parts.append(part)
            size += len(part)
            if size > STEP_BYTES - 1024:
                return
        text = ''.join(parts)
        # A result that names the file as this command did is only for a command that names it so too.
        if json.dumps(self.path)[1:-1] in text:
            text = json.dumps({**content, 'path': self.path})
        folder = self.workspace / STEP_STORE
        folder.mkdir(parents=True, exist_ok=True)
        scratch = folder / f'.{key[0]}.{os.getpid()}'
        try:
            scratch.write_text(f'{hashlib.sha256(text.encode()).hexdigest()}\n{text}')
            os.replace(scratch, folder / key[0])
        finally:
            scratch.unlink(missing_ok=True)
        total = 0  # of every file: a command killed as it wrote one left its scratch file
        for count, (_, size, file) in enumerate(sorted(((one.stat().st_mtime_ns, one.stat().st_size, one)
                                                        for one in folder.iterdir() if one.is_file()), reverse=True), 1):
            total += size
            if count > STEPS_KEPT or total > STORE_BYTES:
                file.unlink(missing_ok=True)

    def note(self, mode):
        """{'repeated': which results are of an earlier run} for the command's result; empty when every step ran."""
        if not self.again:
            return {}
        if mode != 'probe':
            where, at = self.again[mode]
            return {'repeated': REPEATED.format(where=where, at=at)}
        return {'repeated': REPEATED_STEPS.format(steps=', '.join(
            REPEATED_STEP.format(step=step, where=where, at=at) for step, (where, at) in self.again.items()))}

    def closing(self, mode):
        """closing_line's text and fields for the command."""
        if not self.again:
            return {}
        if mode != 'probe':
            return {'line': CLOSING_REPEATED, 'at': self.again[mode][1]}
        return {'line': CLOSING_STEPS, 'steps': ', '.join(self.again)}


def main(argv=None, workspace=Path('/workspace'), stdout=None):
    options = arguments(argv)
    if options.entry and options.mode == 'numsim':
        parser().error(NO_TEST_NUMSIM)
    steps = Steps(options.path, options.entry, workspace) if CHECK_REUSE.is_file() else None
    try:
        return command(options, workspace, stdout, steps)
    except OSError:  # nobody reads the output, or the disk is full
        raise
    except Exception:
        if not (steps and steps.again):
            raise
        # A kept result that is none of this tool's, whatever is odd in it: the steps run, and their results replace it.
        return command(options, workspace, stdout, Steps(options.path, options.entry, workspace, find=False))


def command(options, workspace, stdout, steps):
    """The command's exit code, its result printed and saved. steps: Steps, or None without CHECK_REUSE."""
    global PROGRESS, WARNINGS, KERNEL_FILE, KERNEL_PATH, STEPS
    left = min((left for _, left in timeouts()), default=None)
    if left is not None:  # for the simulator's second run after a deadlock, like TIRX_COMMAND_LIMIT
        os.environ['TIRX_TIMEOUT_LIMIT'] = f'{left:.0f} {time.time() + left:.0f}'
    KERNEL_FILE = Path(options.path).name
    KERNEL_PATH = None if KERNEL_FILE == 'kernel.py' else os.path.realpath(options.path)
    artifact = str(workspace / (options.mode + '-report.json'))
    label = {'not_the_submission': NOT_THE_SUBMISSION.format(name=options.entry)} if options.entry else {}

    def saved(result):
        """A result as the report file holds it: up to 50 findings and bounded strings."""
        try:
            source = Path(options.path).read_text()
        except (OSError, UnicodeDecodeError):
            source = ''
        # Line text is quoted only from the bytes that were checked: kernel.py may have changed since.
        if hashlib.sha256(source.encode()).hexdigest() != result.get('source_sha256'):
            source = ''
        result = file_named(with_where(with_next_steps(with_facts(result, source), options.entry, source), source))
        return {**label, **(steps.note(options.mode) if steps else {}), **bound_result(result, SAVED_BUDGET)}
    AT.update(tool=options.mode)
    WARNINGS = warnings = []
    MBARRIERS.clear()
    started = time.strftime(CHECKED_AT)
    mark_outdated(options.path, options.mode, workspace)
    removed = remove_dump(workspace) if options.mode in ('dump', 'probe') else []
    progress = None
    try:
        STEPS = steps
        kept = steps.find(options.mode) if steps and options.mode != 'probe' else None
        PROGRESS = progress = Progress(options.mode, options.path, Path(artifact),
                                       progress_stream() if stdout is None else None, saved, runs=kept is None)
        result = kept or check(options.path, options.mode, *([options.entry] if options.entry else []))
        if kept:
            started = steps.again[options.mode][1]
    except (OSError, UnicodeDecodeError) as exc:  # the kernel file cannot be read
        result = {'status': 'failed', 'stage': options.mode, 'failure_kind': 'checker_execution', 'tool': options.mode,
                  'source_sha256': None, 'error': f'{type(exc).__name__}: {exc}'}
        if isinstance(exc, FileNotFoundError) and not os.path.lexists(options.path):
            result.update(failure_kind='missing_file', error=NO_FILE.format(path=options.path, cwd=os.getcwd()))
    finally:
        PROGRESS = WARNINGS = STEPS = None
    note_removed(result, removed, workspace)
    if warnings:
        label['warnings'] = file_named(warnings)
    # diagnostic's proven marks and unclassified kinds are for the CPU gate; the model's own check shows
    # the checker's findings as it reported them.
    result.pop('unclassified_finding_kinds', None)
    result.pop('proven_findings_total', None)
    for finding in (result.get('report') or {}).get('findings') or []:
        if isinstance(finding, dict):
            finding.pop('proven', None)
    report = result.get('report', {})
    # A check fails on its failure_kind (diagnostic): a check whose findings are all unproven passes.
    failed = 'error' in result or result.get('failure_kind') is not None or report.get('ok') is False
    result = saved(result)  # the printed result is bounded further, to fit the tool output
    reason = emit(result, options.mode, workspace, label, stdout, checked=(options.path, started))
    if progress is not None:
        progress.line(closing_line(result, reason, artifact, **(steps.closing(options.mode) if steps else {})))
    return 1 if failed else 0


def emit(result, mode, workspace, label, stdout=None, checked=None):
    """Write a result (main's saved) to its report files and print it, both with reason and report (one_shape). checked:
    the file and when its check started, which the report files say after the reason (mark_outdated). Returns the reason."""
    note = {'repeated': result.pop('repeated')} if 'repeated' in result else {}  # Steps.note
    result = with_grid(result)
    whole = one_shape(result)
    said = {'checked': {'file': str(Path(checked[0]).resolve()), 'sha256': result['source_sha256'],
                        'at': checked[1]}} if checked and result['source_sha256'] else {}
    first = {k: whole[k] for k in ('not_the_submission', 'status', 'reason') if k in whole}
    serialized = json.dumps({**first, **note, **said, **whole}, separators=(',', ':'), default=str)
    artifact = str(workspace / (mode + '-report.json'))
    Path(artifact).write_text(serialized)
    history = workspace / 'harness-reports'
    history.mkdir(exist_ok=True)
    archived = history / (mode + '-' + (result['source_sha256'] or 'unread') + '.json')
    archived.write_text(serialized)
    if 'report' in result and mode in ('synccheck', 'racecheck'):
        result['report'] = printed_report(result['report'])
    steps = (result.get('report') or {}).get('steps') if mode == 'probe' else None
    if isinstance(steps, dict):
        # A probe prints each check step's report as the check itself does.
        result['report'] = {**result['report'], 'steps': {
            name: {**step, 'report': printed_report(step['report'])}
            if name in ('synccheck', 'racecheck') and isinstance(step, dict) and isinstance(step.get('report'), dict)
            else step for name, step in steps.items()}}
    result = without_compiler_output(result)
    budget = PRINTED_BUDGET - 400 - (_size(label) if label else 0) + stop_text_growth(result)

    def printed(budget):
        shown = without_counts(one_shape({**label, **bound_result(result, budget, compact=True)}, whole))
        if note:
            shown = {**{k: shown[k] for k in first if k in shown}, **note, **shown}
        shown['full_report'] = artifact
        shown['archived_report'] = str(archived)
        return json.dumps(shown, separators=(',', ':'), default=str)
    line = printed(budget)
    if note and len(line.encode()) > PRINTED_BUDGET:  # else the note displaces nothing
        line = printed(budget - _size(note))
    show(line, stdout)
    return whole.get('reason')


def show(text, stdout=None):
    """Print the result, and tell supervise that it is out."""
    print(text, file=stdout)
    if PRINTED is not None:
        sys.stdout.flush()
        os.write(PRINTED, b'1')


# ---- A check that was killed or stopped (supervise) ------------------------------------------------
STOPPED_BY = {'SIGTERM': 'was stopped by SIGTERM (what `timeout` sends)', 'SIGINT': 'was stopped by SIGINT',
              'SIGHUP': 'was stopped by SIGHUP'}
KILLED_CPU = "was stopped at the sandbox's per-process CPU-time limit of {limit} s"
KILLED = ('was killed (SIGKILL), as the sandbox does when its memory runs out; the process had used up to {memory:.1f} '
          'GiB of memory')
CRASHED = 'ended with {signal}'
ENDED_REASON = '{tool} {how} while {running} was running, {seconds:.0f} s after it started.'
ENDED_STEPS = ' The steps before it finished ({steps}); their results are in report.steps.'
ENDED_NEXT_STEP = ('This check did not finish, so it says nothing about the kernel either way; the results of finished '
                   'steps stand.')


def ended(end, argv=None, workspace=Path('/workspace'), stdout=None):
    """Print and save the result of a check whose process was killed or stopped: what ended it, in which step, and
    the finished steps' results, which the running check kept in its report file (Progress)."""
    import resource
    options = arguments(argv)
    path = workspace / (options.mode + '-report.json')
    try:
        kept = json.loads(path.read_text()) if path.stat().st_mtime >= end['begun'] - 1 else {}
    except (OSError, ValueError):
        kept = {}
    # Another check that runs at the same time writes the same file.
    kept = kept if (kept.get('status'), kept.get('command_pid')) == ('unfinished', os.getpid()) else {}
    running = kept.get('running') or options.mode
    steps = (kept.get('report') or {}).get('steps') or {}
    undecided = [name for name, step in steps.items() if outcome(step) == 'no verdict']
    name, (limit, _) = signal.Signals(end['signal']).name, resource.getrlimit(resource.RLIMIT_CPU)
    if end['stopped']:
        how = STOPPED_BY.get(name, CRASHED.format(signal=name))
    elif limit != resource.RLIM_INFINITY and end['cpu_seconds'] >= limit - 1:
        how = KILLED_CPU.format(limit=limit)
    elif name == 'SIGKILL':
        how = KILLED.format(memory=end['memory_bytes'] / 1024**3)
    else:
        how = CRASHED.format(signal=name)
    reason = ENDED_REASON.format(tool=options.mode, how=how, running=running, seconds=end['seconds'])
    where = place()
    if where and where['check'] == running:
        reason += f' {running} {where["said"]}.'
    if steps:
        reason += ENDED_STEPS.format(steps=', '.join(name + ' without a verdict' * (name in undecided) for name in steps))
    large = kept.get('large_expression')
    if isinstance(large, str):
        reason += ' ' + large[:1].upper() + large[1:]
    try:
        sha256 = kept.get('source_sha256') or hashlib.sha256(Path(options.path).read_bytes()).hexdigest()
    except OSError:
        sha256 = None
    result = {'status': 'unfinished', 'stage': running, 'failure_kind': 'checker_execution', 'source_sha256': sha256,
              'tool': options.mode, 'running': running, 'reason': reason, 'next_step': ENDED_NEXT_STEP}
    if options.mode == 'probe':
        result['report'] = {'ok': False, 'steps': steps}
    label = {'not_the_submission': NOT_THE_SUBMISSION.format(name=options.entry)} if options.entry else {}
    note = {'repeated': kept['repeated']} if 'repeated' in kept else {}  # its finished steps may be of an earlier run
    emit({**label, **note, **result}, options.mode, workspace, label, stdout,
         checked=(options.path, time.strftime(CHECKED_AT, time.localtime(end['begun']))))
    stream = progress_stream() if stdout is None else None
    if stream is not None:
        try:
            os.write(stream, (CLOSING_ENDED.format(
                tool=options.mode, how=how, running=running, file=path,
                open=''.join(f', no verdict from {name}' for name in undecided)) + '\n').encode())
        except OSError:
            pass


if __name__ == '__main__':
    if ENDED is not None:
        try:
            ended(ENDED)
        except BrokenPipeError:
            pass
        end_by(ENDED['signal'])
    raise SystemExit(main())
