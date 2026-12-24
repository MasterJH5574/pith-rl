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


def supervise():
    global ENDED, PRINTED
    import signal
    import time
    begun, clock, parent = time.time(), time.monotonic(), os.getpid()
    reader, writer = os.pipe()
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
    _, status, usage = os.wait4(child, 0)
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
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import signal
import threading
import time
import traceback

from factory_contract import load_kernel, validate
from checker_compat import CheckerUnsupportedError, normalize_for_checks, checked_loop_form, representative_check

# Registry tasks (setup/tirx-b200/tasks, installed by rl/install_task_registry.py): every TIRX_TASK
# other than gemm and attention, whose paths below predate the registry and are unchanged.
TASKS = Path('/opt/tirx-tasks')
LEGACY_TASKS = ('gemm', 'attention')



# NumSim's untyped engine errors (finding kind engine_error) that prove the kernel breaks the PTX ISA
# whatever the checker's model: diagnostic grades them as checker findings, like a misaligned access.
# Any other engine error stays checker_execution (not graded): the checker cannot model the kernel, or
# the fault is the checker's own. Each pattern is the whole message of one engine site (tirx-harness
# 0f9c751, numsim engine-rs/src/runtime/tcgen_ops.rs) with the rule it enforces for an sm_100a kernel:
# the checks target the GPU evaluation's sm_100a, and the engine decodes every tcgen05 instruction with
# its SM100 layout. Rules: PTX ISA 9.5.
KERNEL_ENGINE_ERRORS = (
    # decode_raw_tcgen_mxf8f6f4_instruction_descriptor: a .kind::mxf8f6f4 instruction descriptor with a
    # reserved bit set (bits 0-1, 3 and 6 must be 0), a scale type other than UE8M0 (bit 23 must be 1;
    # Table 52, and Table 48 lists only .ue8m0 scales for this kind) or K=64 (bit 31, valid only for
    # sm_107f and later: section 9.7.18.4.2.1).
    r'raw mxf8f6f4 descriptor requires UE8M0 scales and valid K/reserved bits',
    # RawTcgenNarrowFormat::decode, for .kind::f8f6f4 and .kind::mxf8f6f4: an atype or btype field (bits
    # 7-9, 10-12) holding 2, 6 or 7, which neither Table 51 nor Table 52 defines (E4M3 = 0, E5M2 = 1,
    # E2M3 = 3, E3M2 = 4, E2M1 = 5).
    r'raw mxf8f6f4 [AB] format [267] is reserved',
    # The .kind::tf32 tcgen05.mma: scale-input-d above 15, outside the valid range [0, 15] of section
    # 9.7.18.10.10.1.
    r'raw TF32 scale-input-d is outside 0\.\.=15',
)
# What the engine puts before a warp's error: the failed warp, then the operation that raised it, if any.
ENGINE_ERROR_PREFIX = (r'(?:warp \d+ failed: )+(?:kernel:\d+/warp:\d+/seq:\d+/source:op:\d+/loops:\[[^\]]*\] '
                       r'kind:\w+ active_mask:0x[0-9a-fA-F]+: )?')
KERNEL_ENGINE_ERROR = re.compile(ENGINE_ERROR_PREFIX + '(?:' + '|'.join(KERNEL_ENGINE_ERRORS) + ')')


def kernel_engine_error(finding):
    """Whether an error-level engine_error finding is one of KERNEL_ENGINE_ERRORS: its whole message is
    that error after the engine's warp and operation prefix."""
    return (finding.get('kind') == 'engine_error' and finding.get('status', 'error') == 'error'
            and isinstance(finding.get('message'), str)
            and KERNEL_ENGINE_ERROR.fullmatch(finding['message']) is not None)


# Finding kinds the checker reports for its own failure or an execution it could not classify, never as
# evidence about the kernel: at any level, like an engine_error outside KERNEL_ENGINE_ERRORS, they mean the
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
# value.
CHECKER_SIDE_KINDS = frozenset({
    'engine_error', 'native_execution_error', 'execution_error', 'warp_panicked', 'worker_failed',
    'duplicate_warp_id', 'warp_outside_topology', 'native_loop_iteration_limit', 'poll_limit',
    'transition_limit', 'analysis_incomplete', 'choice_prefix_replay_divergence', 'memory_error',
    'address_space_error', 'value_analysis_incomplete'})


# Finding kinds that never prove a defect, at any level: the checker's review-level reports (the kernel is
# rejected only on proof). uninitialized_read flags a read of bytes nothing wrote, which correct kernels do
# and discard (padding rows of an M=128 MMA fed 64 valid rows, tcgen05.ld .x64 over unwritten columns, a
# vector over-read of padding); alias_stale_read flags a buffer read under a new name (a dtype .view());
# tmem_lifetime_review asks for review of a TMEM lifetime. 2026-12-18 false-reject audit
# (pith-rl/false-reject-audit). schedule_dependent_atomic_value (numsim value_analysis.py) says an atomic's
# returned value or accumulated result may depend on the schedule, as split accumulations with atomics do
# by design; it proves no defect, and the GPU tests settle the result.
REVIEW_KINDS = frozenset({'uninitialized_read', 'alias_stale_read', 'tmem_lifetime_review',
                          'schedule_dependent_atomic_value'})
# Umbrella kinds whose finding wraps another error as text, so the kind does not say which side it is on:
# completion_source_* (a completion source's operation failed, or was not quiescent at exit) and
# synchronization_collective_publication.
UMBRELLA_KIND = re.compile(r'completion_source_\w*|synchronization_collective_publication')
# oob findings that name no hardware bound (tirx-harness 0f9c751, numsim engine-rs/src/runtime/operand.rs
# shared_address_cluster_offsets): a raw shared address inside the CTA's shared memory that no declared view
# holds, which only the engine's own bookkeeping of views rejects. Older engines print the message without
# the lane and the explanation. These do not prove a defect (finding_class 'unproven').
BOOKKEEPING_OOB = (
    r'raw shared address \d+ exceeds allocation or does not name a declared shared-memory view',
    r"raw shared address \d+ \(lane \d+\) exceeds allocation or does not name a declared shared-memory view: the "
    r"address is inside the CTA's shared memory \(bytes \[0, \d+\)\) but in no declared view"
    r'(?:; the nearest declared view is bytes \[\d+, \d+\), \d+ bytes long, and the address is [^\n]*)?',
)
# oob findings the checker cannot settle, so the check did not finish (finding_class 'unfinished'): the same
# raw shared address message in any other form (past the end of the CTA's shared memory, which may be a
# hardware fault the GPU tests settle, or without the explanation), and an access outside the range of its
# tvm_access_ptr. That check (PhysicalPtr::lane_byte_offset, operand.rs:686-695) compares the access with
# the tvm_access_ptr's declared extent and returns before the buffer's own bound is checked, and its
# message carries no buffer size, so whether the access also leaves the physical buffer cannot be told.
# Every other oob finding is a proven defect.
UNSETTLED_OOB = (
    r'raw shared address \d+(?: \(lane \d+\))? exceeds allocation or does not name a declared shared-memory '
    r'view(?:[:;] [^\n]*)?',
    r'pointer byte range \[-?\d+, -?\d+\) is outside tvm_access_ptr range \[-?\d+, -?\d+\) on lane \d+',
)
OOB_PREFIX = ENGINE_ERROR_PREFIX + r'out-of-bounds access: (?:buffer [^\s:]+: )?'
BOOKKEEPING_OOB_ERROR = re.compile(OOB_PREFIX + '(?:' + '|'.join(BOOKKEEPING_OOB) + ')')
UNSETTLED_OOB_ERROR = re.compile(OOB_PREFIX + '(?:' + '|'.join(UNSETTLED_OOB) + ')')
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


def misaligned_access(finding):
    """An engine_error naming a misaligned access by its matching emitted PTX memory operation: the engine's
    validate_physical_access names the operation ("load", "store", "vector store" for st.v2/v4) and the lane
    whose physical address is not a multiple of the access width."""
    op = finding.get('details', {}).get('operation', {}).get('source', {}).get('op_name', '')
    m = re.fullmatch(r'warp \d+ failed: kernel:\d+/warp:\d+/seq:\d+/source:op:\d+/loops:\[[^\]]*\] kind:(load|store) active_mask:0x[0-9a-fA-F]+: (?:vector (?=store))?\1 requires [1-9]\d*-byte alignment on lane \d+', finding.get('message', ''))
    return bool(finding.get('kind') == 'engine_error' and m and
                op.startswith('tirx.ptx.' + ('ld' if m[1] == 'load' else 'st')))


def finding_class(finding):
    """One finding's class: 'proven' (it proves a defect of the kernel), 'unproven' (a possible issue that
    proves none: review level, REVIEW_KINDS, umbrella kinds, BOOKKEEPING_OOB), 'unfinished' (the checker
    could not finish: an incomplete-level finding, a CHECKER_SIDE_KINDS finding at any level, an engine
    error that is not a misaligned access or one of KERNEL_ENGINE_ERRORS, UNSETTLED_OOB) or 'unclassified'
    (an error-level kind in no list, which counts as unfinished)."""
    # A finding without a status is error level, as checker_report.py gives every finding one and the
    # misaligned-access rule never required it.
    kind, status = str(finding.get('kind') or ''), finding.get('status', 'error')
    message = finding.get('message') if isinstance(finding.get('message'), str) else ''
    if kind == 'engine_error':
        proven = status == 'error' and (misaligned_access(finding) or kernel_engine_error(finding))
        return 'proven' if proven else 'unfinished'
    if (status == 'incomplete' or kind in CHECKER_SIDE_KINDS or kind in ENGINE_LIMIT_KINDS
            or kind in ENGINE_INTERNAL_KINDS):
        return 'unfinished'
    if status != 'error' or kind in REVIEW_KINDS or UMBRELLA_KIND.fullmatch(kind):
        return 'unproven'
    if kind == 'oob':
        if BOOKKEEPING_OOB_ERROR.fullmatch(message):
            return 'unproven'
        return 'unfinished' if UNSETTLED_OOB_ERROR.fullmatch(message) else 'proven'
    if kind in GENERIC_KINDS:
        return 'unfinished'
    return 'proven' if kind in PROVEN_KINDS else 'unclassified'


def stopped_unproven(result):
    """Whether a check without a verdict stopped on an error of which no finding is about the check itself: each is a
    possible issue that proves nothing (diagnostic). A probe runs its next step after such a check."""
    report = result.get('report') or {}
    return (result.get('failure_kind') == 'checker_execution' and report.get('verdict') == 'error' and bool(report.get('findings'))
            and all(finding_class(f) == 'unproven' for f in report['findings'] if isinstance(f, dict)))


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
        # A check fails the kernel only on a finding that proves a defect. Without one, it did not finish
        # (checker_execution) when a finding is unfinished or unclassified, an error verdict's findings were
        # cut short, or an error verdict has no finding; otherwise its findings are all unproven and it
        # passes as a clean check does. The proven findings are moved first and marked proven, so the gate's
        # bounded output and the model's feedback keep them; the verdict is the checker's.
        findings = [f for f in report.get('findings', []) if isinstance(f, dict)]
        classes = [finding_class(f) for f in findings]
        unclassified = sorted({str(f.get('kind')) for f, c in zip(findings, classes) if c == 'unclassified'})
        if unclassified:
            extra['unclassified_finding_kinds'] = unclassified
        # Findings cut short under an error verdict: a dropped one may be the error. Under a review verdict
        # every finding is review level, so the ones dropped prove nothing either.
        cut = verdict == 'error' and (bool(report.get('findings_truncated')) or (
            isinstance(report.get('findings_total'), int) and report['findings_total'] > len(findings)))
        if 'proven' in classes:
            kind = 'checker_findings'
            extra['proven_findings_total'] = classes.count('proven')
            for f, c in zip(findings, classes):
                if c == 'proven':
                    f['proven'] = True
            if isinstance(report.get('findings'), list):
                report['findings'] = ([f for f, c in zip(findings, classes) if c == 'proven']
                                      + [f for f, c in zip(findings, classes) if c != 'proven'])
        elif cut or (verdict == 'error' and not findings) or any(c in ('unfinished', 'unclassified') for c in classes):
            kind = 'checker_execution'
        else:
            # Only unproven findings. Under a review verdict the check ran to its end. An error verdict means that the
            # checker stopped on an error, so the model's own check says that it has no verdict (stopped_unproven); the
            # CPU gate passes the kernel on to the GPU tests, as before.
            kind = 'checker_execution' if verdict == 'error' and WARNINGS is not None else None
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
# In its place for a check that ended at a barrier: what the checker saw there is the next_step (no_verdict_stop).
BARRIER_NOTE = 'What the checker saw at a barrier of the kernel kept it from a verdict (see next_step).'
DEADLOCK_NOTE = 'No thread can continue in the simulation, and the checker gives no verdict on it (see next_step).'
ACCESS_NOTE = "An access past the end of the CTA's shared memory kept the checker from a verdict (see next_step)."
ERROR_NOTE = 'The checker stopped on an error that does not prove a defect of the kernel, so there is no verdict (see next_step).'
# A check that did not finish because the engine stopped at an operation of the kernel (an engine_error the
# check does not take as proof: finding_class 'unfinished') says where it stopped and what the checker
# reported, verbatim, before INCOMPLETE. It neither says the kernel is wrong nor that the checker is.
ENGINE_STOP = 'The check stopped at an operation of the kernel ({where}). The checker reported: {message}'
ENGINE_MESSAGE_KEPT = 600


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
    'numerical_mismatch': 'The NumSim outputs differ from the expected outputs of the reported case; mismatches gives, '
                          'for each output, the failed elements per axis, a sample of them and, in still_initial, how '
                          'many of them have the same value as before the launch. numsim is a test you can use, on one '
                          'case; evaluate runs other cases on the GPU.',
}
# An analysis that ended at a limit of the checker, which records its name: NVFP4 episode 11 read "analysis incomplete
# (no kernel.py line recorded...)" and looked for an operation of its kernel that the checker does not know.
LIMIT_REACHED = ('The checker reached its own limit ({limit}) before it finished the analysis. This is not evidence for '
                 "or against the kernel's correctness.")
PASSED_STEP = 'This is a CPU result; evaluate also runs the GPU tests.'
# A check that passed with findings (a review verdict, or error-level findings none of which proves a
# defect: diagnostic) says what they are.
PASSED_WITH_FINDINGS_STEP = ('The findings are possible defects that the checker does not count as proof, such as a '
                             'read of bytes nothing wrote before it (uninitialized_read); by themselves they fail '
                             'neither this check nor evaluate, whose GPU tests decide. Such an access can be '
                             'intended, for example padding that is read and then discarded. ' + PASSED_STEP)


# The model's own check of a small test kernel (main's --entry NAME, never the CPU gate's or the GPU
# evaluation's): it skips the entry-name and parameter rules only.
TEST_KERNEL_STEP = (' To check a small test kernel with another name or other parameters, add --entry NAME (dump, '
                    'synccheck, racecheck and probe); that is not a check of the submission.')
ENTRY_REFUSALS = ('The file has no export', 'the module-level assignment to', 'the entry must have ',
                  "the entry's parameters are out of order")
NOT_THE_SUBMISSION = ('--entry {name}: this result is for the test kernel {name}, not a check of the submission. '
                      "evaluate accepts only the task's own entry.")
NO_TEST_NUMSIM = ("numsim runs the task's own numerical case on the task's buffers, so it does not take --entry; use "
                  'dump, synccheck, racecheck or probe for a test kernel')


def limit_reached(finding):
    """LIMIT_REACHED of an analysis_incomplete finding that names the checker's limit it ended at, else None."""
    details = finding.get('details') if isinstance(finding, dict) else None
    if (not isinstance(details, dict) or finding.get('kind') != 'analysis_incomplete'
            or details.get('reason') != 'resource_limit' or not isinstance(details.get('resource'), str)):
        return None
    limit = details.get('limit') if isinstance(details.get('limit'), dict) else {}
    value = '' if limit.get('value') is None else f": {limit['value']}" + (' ms' if limit.get('kind') == 'milliseconds' else '')
    return LIMIT_REACHED.format(limit=details['resource'] + value)


def limit_stop(result):
    """LIMIT_REACHED of an unsupported check whose first finding is such a limit (of a probe, its last step that did not
    pass), else None."""
    report = result.get('report') if isinstance(result.get('report'), dict) else {}
    if isinstance(report.get('steps'), dict):
        return limit_stop(last_not_passed(report) or {})
    findings = report.get('findings')
    return limit_reached(findings[0]) if result.get('failure_kind') == 'checker_unsupported' and findings else None


def with_next_steps(result, entry=None, source=''):
    """The result with next_step on it and on each probe step (from its failure_kind, or no_verdict_stop's text where it
    has one); entry: main's --entry."""
    report = result.get('report')
    if isinstance(report, dict) and isinstance(report.get('steps'), dict):
        report['steps'] = {name: with_next_steps(step, entry, source) for name, step in report['steps'].items()}
    if 'failure_kind' in result:
        found = (result['failure_kind'] is None and isinstance(report, dict)
                 and report.get('verdict') in ('review', 'error') and bool(report.get('findings')))
        result['next_step'] = no_verdict_stop(result, source) or limit_stop(result) or race_next_step(
            result) or NEXT_STEPS.get(
            result['failure_kind'], PASSED_WITH_FINDINGS_STEP if found else PASSED_STEP)
        if not entry and result['failure_kind'] == 'source_contract' and any(
                text in str(result.get('error')) for text in ENTRY_REFUSALS):
            result['next_step'] += TEST_KERNEL_STEP
    return result


def engine_stop(report, source=''):
    """ENGINE_STOP of a report's first engine_error finding that kept its check from finishing
    (finding_class 'unfinished'); None without one."""
    findings = [f for f in (report or {}).get('findings') or [] if isinstance(f, dict)]
    stop = next((f for f in findings if f.get('kind') == 'engine_error' and finding_class(f) == 'unfinished'
                 and isinstance(f.get('message'), str)), None)
    if stop is None:
        return None
    where = finding_where(stop, source.splitlines(), operation_lines(findings))
    return ENGINE_STOP.format(where=where, message=_line(stop['message'].strip(), ENGINE_MESSAGE_KEPT))


def with_facts(result, source=''):
    """The result with INCOMPLETE (after engine_stop, when there is one; stop_note in its place for a check
    that no_verdict_stop explains) appended to the error (or the report summary) of every failed or unsupported step
    whose analysis did not finish."""
    report = result.get('report')
    if isinstance(report, dict) and isinstance(report.get('steps'), dict):
        report['steps'] = {name: with_facts(step, source) for name, step in report['steps'].items()}
    if result.get('failure_kind') in ('checker_unsupported', 'checker_execution'):
        stop = engine_stop(report, source) if isinstance(report, dict) else None
        fact = f'{stop}\n{INCOMPLETE}' if stop else stop_note(no_verdict_stop(result, source)) or INCOMPLETE
        if isinstance(result.get('error'), str):
            result['error'] = result['error'].rstrip() + '\n' + fact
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


def running_line(frame, path):
    """The innermost line of the file `path` that frame runs, as name:line and its text."""
    path = Path(path)
    target = os.path.realpath(path)
    while frame is not None and os.path.realpath(frame.f_code.co_filename) != target:
        frame = frame.f_back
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
    if threading.current_thread() is not threading.main_thread():
        return load_kernel(path, entry=entry, parameters=parameters)
    started, base, active, noted = time.monotonic(), resident_bytes(), [True], [0]

    def poll(signum, frame):
        if not active[0]:
            return
        elapsed, grown = time.monotonic() - started, resident_bytes() - base
        if elapsed > seconds:
            raise _TraceStop(f'Loading the kernel did not finish: running {Path(path).name} and tracing '
                             f'`{entry}` took more than {seconds} s.')
        if grown > memory:
            raise _TraceStop(f'Loading the kernel did not finish: running {Path(path).name} and tracing '
                             f'`{entry}` used more than {memory / 1024**3:g} GiB of memory.')
        if PROGRESS and elapsed >= noted[0] + LOADING_SECONDS:
            noted[0] = elapsed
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
            func = load_kernel(path, entry=entry, parameters=parameters)
        finally:
            stop_polling()
        if PROGRESS:
            PROGRESS.loaded()
        return func
    except _TraceStop as stop:
        stop_polling()  # again, in case the poll fired before the first stop_polling took effect
        # The kernel's frames stay on the traceback: explain_trace names the line that was running.
        raise TraceLimitExceeded(str(stop)).with_traceback(stop.__traceback__) from None


# Code generation writes a shared subexpression out at every use, so an expression's size there is that
# of its tree, which can be exponential in the IR's nodes: a Python value rebuilt from itself several
# times per step (m = Select(m > x, m, x)) doubles it each step. Over 2,032 rollout kernels
# (2026-12-22, diskcheck/why) the largest tree of a kernel whose checks finished has 2,992 nodes and the
# p99 is 529; the four with a tree above EXPRESSION_NODES never finished compiling, after up to
# 70 min of checks and a build killed at 600 s of CPU time.
EXPRESSION_NODES = 2_000_000
# The walk stops here and lets the kernel through: such a kernel is large because it has many nodes,
# while the exponential ones have few (under 25,000).
EXPRESSION_SECONDS = 5
_CHILDREN = ('a', 'b', 'value', 'cond', 'condition', 'true_value', 'false_value', 'base', 'index', 'source',
             'dest', 'buffer', 'begin', 'end', 'step', 'extent', 'min')
_CHILD_LISTS = ('args', 'indices')


class ExpressionTooLarge(RuntimeError):
    """An expression of the kernel, written out, has more than EXPRESSION_NODES operations."""


def _handle(value):
    try:
        return value.__chandle__()
    except AttributeError:
        return None


def largest_expression(nodes, *, limit, seconds, clock=time.monotonic):
    """The tree size of the largest expression among ``nodes`` (children before their users), or the first
    size above ``limit``; None when the walk takes more than ``seconds``. An operand under a name not
    listed in _CHILDREN counts as nothing, so a size is never overstated."""
    started, sizes, largest = clock(), {}, 0
    for number, node in enumerate(nodes):
        if number % 1024 == 0 and clock() - started > seconds:
            return None
        size = 1
        for name in _CHILDREN:
            child = getattr(node, name, None)
            if child is not None and not isinstance(child, (int, float, str, bool)):
                size += sizes.get(_handle(child), 0)
        for name in _CHILD_LISTS:
            children = getattr(node, name, None)
            if children is not None and not callable(children):
                size += sum(sizes.get(_handle(child), 0) for child in children)
        if size > limit:
            return size
        sizes[_handle(node)] = size
        largest = max(largest, size)
    return largest


def check_expression_size(func):
    """Raise ExpressionTooLarge for a kernel no compiler run can finish. Any trouble of the walk itself
    lets the kernel through."""
    try:
        from tirx_harness.numsim.transpiler.native_frontend import post_order_nodes
        size = largest_expression(post_order_nodes(func.body), limit=EXPRESSION_NODES, seconds=EXPRESSION_SECONDS)
    except Exception:
        return
    if size is not None and size > EXPRESSION_NODES:
        raise ExpressionTooLarge(
            f'The kernel cannot be compiled: one expression has more than {EXPRESSION_NODES:,} operations once written '
            'out. A common cause is a Python value rebuilt from itself several times per step: each use repeats '
            'the whole earlier expression, so its size grows exponentially. A value stored in a TIR variable is '
            'not repeated.')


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


def location_lines(location, target):
    """The lines of the file `target` in an IR location, the statement's first, then the calls that lead to it."""
    if getattr(location, 'callee', None) is not None:
        return location_lines(location.callee, target) + location_lines(location.caller, target)
    name, line = getattr(getattr(location, 'source_name', None), 'name', None), getattr(location, 'start_line', None)
    return [int(line)] if name and line and os.path.realpath(str(name)) == target else []


def shuffle_warnings(nodes, path, seconds=EXPRESSION_SECONDS, clock=time.monotonic):
    """SHUFFLE_WARNING for each kernel statement among IR `nodes` whose constant operands leave lanes their own value."""
    started, found, target = clock(), {}, os.path.realpath(str(path))
    for number, node in enumerate(nodes):
        if number % 1024 == 0 and clock() - started > seconds:
            return []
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
        if called:
            where += CALLED_FROM.format(lines=', '.join(f'kernel.py:{caller}' for caller in called))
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
        WARNINGS[:] = shuffle_warnings(post_order_nodes(func.body), path)
    except Exception:
        return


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
                compile_kernel(func)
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
MBARRIER_SITES = 3
MBARRIER_AT = re.compile(r'(the mbarrier at shared-memory byte (\d+) of CTA \d+)(?! \(initialized)')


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
    nodes, target, lines, sites = list(nodes), os.path.realpath(str(path)), source.splitlines(), {}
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
            text = _statement(lines, line)
            if not 0 <= index < shape[0]:
                where = next(iter(location_lines(declared, target)), None)
                text += (f' with index {index}, which is outside the array\'s {shape[0]} element{"s" if shape[0] > 1 else ""}'
                         + (f' ({_statement(lines, where)})' if where else ''))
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


def initialized_at(byte):
    """'kernel.py:81 `...`' for the statements that initialize the mbarrier at this byte; '' when none is known."""
    sites = MBARRIERS.get(int(byte), [])
    more = f' and at {len(sites) - MBARRIER_SITES} more places' if len(sites) > MBARRIER_SITES else ''
    return ' and at '.join(sites[:MBARRIER_SITES]) + more


def with_mbarriers(text):
    """The text with the initializing statement after each mbarrier it names, the first time."""
    seen = set()

    def named(found):
        sites = '' if found[2] in seen else initialized_at(found[2])
        seen.add(found[2])
        return found[1] + (f' (initialized at {sites})' if sites else '')
    return MBARRIER_AT.sub(named, text)


def registry_task():
    """The installed registry entry of this sandbox's TIRX_TASK, or None for GEMM and attention."""
    task = os.environ.get('TIRX_TASK', '')
    if task in ('', *LEGACY_TASKS):
        return None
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


# Plain-language source_contract messages. explain() changes only the error text of a failed check:
# the stage, failure kind and status still come from the contract's exception, and a message it does
# not recognize (or cannot locate) is returned unchanged. The contract files themselves live in the
# image; their messages say "gemm" on every task and name no line, so this adds the task's entry,
# the line and the rule.
FACTORY_MESSAGES = ('Export ', 'Factory ', 'Unsupported factory', 'Cannot shadow DSL imports',
                    'Cannot mutate or rebind DSL imports', 'Only function pointer annotations',
                    'Tensor-map host encoding', 'Only native tensor-map')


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
            violations = getattr(exc, 'violations', None) or [(message, None)]
            if len(violations) > 1:
                return explain_violations(source, entry, tuple(parameters), violations)
            return explain_contract(source, entry, tuple(parameters), message, violations[0][1]) or message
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
    lines = source.splitlines()
    # A call on a line whose statement is refused as a whole (a raise, a module-level value) is not
    # listed again on its own.
    whole = {line for message, line in violations
             if message.startswith(('Unsupported module-level constant', 'Unsupported Python syntax',
                                    'Unsupported factory syntax'))}
    shown, rules = [], []
    for message, line in violations:
        if line in whole and message.startswith(('Unsupported authoring call', 'Unsupported factory call')):
            continue
        text = explain_contract(source, entry, parameters, message, line)
        if text is None:
            code = lines[line - 1].strip()[:160] if line and 0 < line <= len(lines) else ''
            text = f'line {line}: `{code}`: {message}' if line else message
        if (line, text) not in shown:
            shown.append((line, text))
            rules.append(message.split(':', 1)[0])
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
    the line, the keyword and how the PTX namespaces spell such names. None for other syntax errors."""
    import io
    import keyword
    import tokenize
    lines = source.splitlines()

    def keyword_attribute(text):
        try:
            tokens = [t for t in tokenize.generate_tokens(io.StringIO(text + '\n').readline)
                      if t.type not in (tokenize.NL, tokenize.NEWLINE, tokenize.COMMENT)]
        except (tokenize.TokenError, SyntaxError):
            return None
        for before, token in zip(tokens, tokens[1:]):
            if before.type == tokenize.OP and before.string == '.' and keyword.iskeyword(token.string):
                return token.string
        return None

    order = list(range(len(lines)))
    if exc.lineno and 0 < exc.lineno <= len(lines):
        order.remove(exc.lineno - 1)
        order.insert(0, exc.lineno - 1)
    for index in order:
        word = keyword_attribute(lines[index])
        if word:
            return (f'line {index + 1}: `{lines[index].strip()[:160]}`: `{word}` is a Python keyword, so `.{word}` '
                    'cannot be an attribute name and the file does not parse. In txl.ptx and T.ptx, a part of a '
                    f'PTX name that is a Python keyword is written with a trailing underscore (`.{word}_`); the '
                    'subscript form txl.ptx["<family>.<modifiers>"] takes the parts as one dotted string, '
                    'keywords as written.')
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
MISSING_MODIFIERS = re.compile(r'missing required modifier\(s\): (.*)')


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
    listed, rest = rows[:count], rows[count:]
    if len(listed) < 2:
        return message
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
ENDLESS = ('line {line}: `{code}`: `{name}` is a TIRx value, which Python cannot iterate over or unpack{how}: it has '
           'no length that Python can see, so the iteration never ends. Name its elements by index: {name}[0], '
           '{name}[1], ...')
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
        for node, value in uses:
            node = value if isinstance(node, ast.comprehension) else node
            if frame and isinstance(value, ast.Name) and node.lineno <= at <= node.end_lineno and endless(
                    frame.f_locals.get(value.id, frame.f_globals.get(value.id))):
                how = f' (`*{value.id}`)' if isinstance(node, ast.Starred) else ''
                text = ENDLESS.format(line=node.lineno, code=code(node), name=value.id, how=how)
                return f'{text}\n{message}'
    return None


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
    rule = next((text for key, text in TRACE_RULES if key in message), None) or address_space(message)
    if rule and 'ThenFrame or ElseFrame' in message:
        found = outside_branches(exc, path)
        if found:
            more = f' and {len(found) - OUTSIDE_SHOWN} more' if len(found) > OUTSIDE_SHOWN else ''
            rule += OUTSIDE_BRANCHES.format(where=', '.join(
                f'line {other}: `{code(other)}`' for other in found[:OUTSIDE_SHOWN]) + more)
    return f'line {line}: `{code(line)}`: {message}' + (f'\nRule: {rule}' if rule else '')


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


# A file with neither form of export (often a file written in parts whose last part is missing).
NO_EXPORT = ('The file has no export: no module-level `def {entry}(...)` (the inline form) and no module-level '
             '`{entry} = make(...)` assignment (the factory form); functions defined: {functions}. {end}')
FILE_ENDS = 'The file ends at line {line}{inside}.'
FILE_ENDS_INSIDE = ', inside `{kind} {name}`'
BAD_EXPORT = ('the module-level assignment to {entry} must be `{entry} = make(...)`, a call of a function defined '
              'in this file (functions defined: {functions}).')
# The preamble of a factory-form violation, said once.
FACTORY_FORM = ('There is no module-level `def {entry}(...)` (functions defined: {functions}), so the file was '
                'checked as a factory-form export ({entry} = make(...)).')
NOT_DEFINED = '`{name}` is not defined in this file, so it cannot be called.'
FACTORY_CALLS = (' The factory form also accepts tuple/list/str/bool and, any number of times, the packed host function '
                 'T.call_packed("runtime.cuTensorMapEncodeTiled", ...), the only one accepted.')
FACTORY_ONLY_PACKED = (' The tensor-map host encode T.call_packed("runtime.cuTensorMapEncodeTiled", ...) is accepted '
                       'only in the factory form.')
FUNCTIONS_SHOWN = 8
SCRIPT_NAMES_SHOWN = 8
# The deny rules of the source contract (exploration_contract.deny_violations): each text names the route.
DENIED = {
    'Denied name': ('{name} is not accepted in kernel source: it builds a host call or a host channel, or parses later '
                    'outside these checks (the call_* builders, T.Call, T.Op, func_call, printf, external_kernel, '
                    'jit, compile).'),
    'Denied host route': 'attribute .{name} is refused wherever it is read; rename this attribute.',
    'Denied builtin': ('{name} is not accepted in kernel source: it reaches dynamic code, files, reflection or the '
                       'host process. The source contract refuses eval, exec, compile, open, __import__, getattr, '
                       'setattr, delattr, globals, locals, vars, exit, quit and help wherever they are read.'),
    'Denied introspection attribute': ('attribute .{name} is not accepted: the frame or code of a generator or '
                                       'coroutine reaches the globals and builtins of other code.'),
    'Denied parser name': ("{name} is not defined in this file. Inside a @T.function, @T.macro or @T.inline it would "
                           "resolve in the parser's namespace, where it is a library module."),
    'Denied exception': ('{name} is not accepted in kernel source: it is not an Exception, so raised while the '
                         'kernel is traced it would end the evaluation without a result.'),
    'Denied class pattern': ('{name}: class patterns are not accepted in a match statement; compare values or use '
                             'isinstance instead.'),
    'Denied launch stream': ('{name} is not accepted: the evaluator times the kernel on the current stream, so the '
                             'launch must use it (leave stream unset).'),
}
# Accepted spellings of what a refused getattr or inline tensor-map call_packed was used for.
PTX_BY_NAME = (' A PTX instruction whose name is computed while tracing takes the subscript form with an f-string, '
               'such as txl.ptx[f"redux_sync.{op}.s32"](...).')
INLINE_TENSOR_MAP = (FACTORY_ONLY_PACKED + ' In the inline form use txl.cu_tensor_map_encode_tiled(descriptor, dtype, '
                     'rank, data, *operands), with the operands in the same order.')
BINDING_RULES = {
    'assign an attribute of an import': ('{name} assigns into an imported library, which would change library code '
                                         'for the rest of the evaluation; assign local names instead.'),
    'write an input': ('{name} is an input of the kernel and read-only here; write only the output and local '
                       'buffers.'),
}

def defined_names(tree):
    """Every name a file binds anywhere: functions, classes, assignment and loop targets, arguments
    and imports."""
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, ast.alias):
            names.add((n.asname or n.name).split('.')[0])
    return names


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


def explain_contract(source, entry, parameters, message, line=None):
    """The rule behind one contract message, at its line (`line`, the line the contract recorded,
    else the first node it can apply to); None when it is not recognized or cannot be located."""
    import re
    from exploration_contract import IMPORTS, dsl_aliases, dsl_chain
    tree = ast.parse(source)
    lines = source.splitlines()
    signature = f"{entry}({', '.join(parameters)})"
    imports = '; '.join(sorted(IMPORTS - {'from __future__ import annotations'}))  # FUTURE_ANNOTATIONS
    calls = 'any call but the routes the source contract denies'

    def at(node, text):
        code = lines[node.lineno - 1].strip() if 0 < node.lineno <= len(lines) else ''
        return f'line {node.lineno}: `{code[:160]}`: {text}'

    def on_line(n):
        return line is not None and (getattr(n, 'lineno', None) == line or any(
            d.lineno == line for d in getattr(n, 'decorator_list', [])))

    def located(nodes):
        """The nodes, those on the recorded line first."""
        nodes = sorted(nodes, key=lambda n: (n.lineno, n.col_offset))
        return [n for n in nodes if on_line(n)] + [n for n in nodes if not on_line(n)]

    def first(predicate):
        found = located(n for n in ast.walk(tree) if hasattr(n, 'lineno') and predicate(n))
        return found[0] if found else None

    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    fn = entries[0] if len(entries) == 1 else None
    helpers = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n is not fn}
    reserved = {'T', 'txl', entry, 'mma_shared_layout', 'SMEMPool', *parameters}
    defined = defined_names(tree)
    names = sorted({n.name for n in tree.body if isinstance(n, ast.FunctionDef)})
    functions = (', '.join(names[:FUNCTIONS_SHOWN]) + (f' and {len(names) - FUNCTIONS_SHOWN} more'
                 if len(names) > FUNCTIONS_SHOWN else '')) or 'none'

    def undefined(name):
        import builtins
        return re.fullmatch(r'[A-Za-z_]\w*', name) and name not in defined and not hasattr(builtins, name)

    if not entries and message.startswith('Export ') and message.endswith(' = native_factory(...)'):
        assigned = [n for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and any(
            isinstance(t, ast.Name) and t.id == entry for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
        if not assigned:
            return NO_EXPORT.format(entry=entry, functions=functions, end=file_end(tree, lines))
        return at(assigned[0], BAD_EXPORT.format(entry=entry, functions=functions))
    if not entries and message.startswith(FACTORY_MESSAGES):
        # Without a def of the entry, the file was checked as a pinned native-factory export.
        preamble = FACTORY_FORM.format(entry=entry, functions=functions)
        match = re.match(r'Unsupported factory (call|attribute|syntax): (.+)$', message)
        if match:
            kind, name = match.groups()
            node = first(lambda n: (kind == 'call' and isinstance(n, ast.Call) and ast.unparse(n.func) == name)
                         or (kind == 'attribute' and isinstance(n, ast.Attribute) and n.attr == name)
                         or (kind == 'syntax' and type(n).__name__ == name))
            if node is None:
                return f'{preamble} It failed: {message}.'
            if kind == 'call':
                rule = (NOT_DEFINED.format(name=name) if undefined(name)
                        else f'call {name}(...) is not allowed. Allowed: {calls}.' + FACTORY_CALLS)
            elif kind == 'attribute':
                rule = (f'attribute .{name} is refused: attributes starting with _ are, except self._x in a method of '
                        'a class defined in this file; rename this attribute.')
            else:
                rule = f'{name} is not supported in kernel source.'
            return at(node, rule) + ' ' + preamble
        node = first(lambda n: True) if line is not None else None
        if node is not None and on_line(node):
            if message.startswith(('Factory permits', 'Factory imports')) and isinstance(node, (ast.Import, ast.ImportFrom)):
                return at(node, f'this import is not allowed. The only allowed imports are: {imports}.'
                          + script_names(tree, node)) + ' ' + preamble
            if message.startswith('Factory permits'):
                return at(node, 'not allowed at module level. Module level may hold only the allowed imports, '
                                'docstrings, assignments and functions.') + ' ' + preamble
            return at(node, message + '.') + ' ' + preamble
        return f'{preamble} It failed: {message}.'
    match = re.match(r'Unsupported attribute: (.+)$', message)
    if match:
        node = first(lambda n: isinstance(n, ast.Attribute) and n.attr == match.group(1))
        return node and at(node, f'attribute .{match.group(1)} is refused: attributes starting with _ are, except '
                           'self._x in a method of a class defined in this file; rename this attribute.')
    if message.startswith('Private names are unsupported'):
        node = first(lambda n: isinstance(n, ast.Name) and n.id.startswith('__'))
        return node and at(node, f'names starting with __ (here {node.id}) are not allowed: they reach the module\'s '
                           '__builtins__ and the like.')
    if message.startswith('Imports must be module-level'):
        node = first(lambda n: isinstance(n, (ast.Import, ast.ImportFrom))
                     and (n not in tree.body or ast.unparse(n) not in IMPORTS))
        return node and at(node, f'this import is not allowed: imports must be at module level and one of: {imports}.'
                           + script_names(tree, node))
    if message.startswith('Use @T.function or @txl.kernel') and fn:
        return at(fn, f'{entry} must be decorated with exactly one of @txl.kernel() or @T.function.')
    match = re.match(r'(Denied [\w. ]+?): (.+)$', message, re.S)
    if match and match.group(1) in DENIED:
        kind, name = match.groups()
        node = first(lambda n: isinstance(n, (ast.keyword, ast.expr, ast.pattern)) and (
            ast.unparse(n)[:80] == name or getattr(n, 'attr', None) == name or getattr(n, 'id', None) == name
            or type(n).__name__ == name))
        text = DENIED[kind].format(name=name)
        call = next((n for n in ast.walk(tree) if isinstance(n, ast.Call) and n.func is node and n.args), None)
        chain = call and dsl_chain(call.args[0], dsl_aliases(tree)) or ''
        if name == 'getattr' and chain.startswith(('txl.ptx', 'T.ptx')):
            text += PTX_BY_NAME
        if call and name == 'call_packed' and getattr(call.args[0], 'value', None) == 'runtime.cuTensorMapEncodeTiled':
            text += INLINE_TENSOR_MAP
        return node and at(node, text)
    match = re.match(r'Cannot (assign an attribute of an import|write an input): (.+)$', message, re.S)
    if match:
        kind, name = match.groups()
        node = first(lambda n: (isinstance(n, ast.expr) and ast.unparse(n)[:80] == name) or getattr(n, 'arg', None) == name
                     or getattr(n, 'id', None) == name or getattr(n, 'name', None) == name)
        return node and at(node, BINDING_RULES[kind].format(name=name))
    if message.startswith('Expected exactly') and fn:
        args = fn.args
        own = [a.arg for a in args.args]
        if args.defaults or args.kw_defaults or args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs:
            return at(fn, f'the entry must have {len(parameters)} plain parameters, as in def {signature}: no defaults, '
                          '*args, **kwargs, keyword-only or positional-only parameters.')
        if len(own) != len(parameters):
            return at(fn, f'the entry must have {len(parameters)} parameters and has {len(own)}.')
        moved = [f'{name} is parameter {i} here and parameter {parameters.index(name) + 1} of the task'
                 for i, name in enumerate(own, 1) if name in parameters and parameters[i - 1] != name]
        return at(fn, f"the entry's parameters are out of order: {'; '.join(moved)}. The buffers are passed by position, "
                      f'as in def {signature}; other names are accepted.')
    if message.startswith('Export one ') and len(entries) > 1:
        return at(entries[1], f'{entry} is defined more than once at module level.')
    return None


def run_numsim(case, func, normalized, inputs):
    """The kernel simulated on the task's public case (public_case.py) and the case's report on it.

    Only output and inout buffers are read back; inputs are taken as unchanged (the GPU evaluation
    checks them). The simulator writes into the arrays it is given, so it gets copies: the report compares
    the outputs, their padding included, with `before` as it was.
    """
    import numpy as np
    from tirx_harness.numsim import Engine, transpile
    names = [str(p.name) for p in func.params]
    for name, (buffer, *_) in zip(names, case.buffers, strict=True):
        array = case.before[buffer]
        host = array.view('uint16') if str(array.dtype) == 'bfloat16' else array
        inputs[name] = host.reshape(inputs[name].shape).copy()
    written = {name: buffer for name, (buffer, _, _, role) in zip(names, case.buffers) if role != 'input'}
    result = Engine().run(transpile(normalized), inputs, outputs=list(written))
    return case.report({buffer: np.asarray(result.outputs[name]) for name, buffer in written.items()})


# The dtypes of an input that can steer a kernel: lengths, offsets, page numbers, group indices. An 8-bit input
# holds FP8, FP4 or scale codes, and a uint16 buffer in NumSim BF16 bits: data, which stays zero.
CONTROL_DTYPES = ('int32', 'uint32', 'int64', 'uint64')
INPUTS_CHECKED = 'Checked with {values}; every other buffer holds zeros.'


def control_input_runs(func, spec, zeros):
    """[(inputs, note)]: the inputs synccheck and racecheck run the kernel on, in order, and what the report says of
    them. `zeros` for a kernel without an integer parameter, whose check ends there: what it was.

    Which code a kernel runs depends on the task's control inputs (public_case.control_inputs): with lengths of 0
    its loops over them never run, and a race inside them was called clean. Its last inputs have the public case's
    values. A task may have smaller ones for a first run, which only a kernel without an error there ends with
    (checked_on). The task's entry takes its buffers by position, as the GPU evaluation passes them; a test kernel
    (--entry) takes those it declares under the task's name. Either way the dtype and element count must be the
    buffer's: any other parameter keeps the zeros."""
    task = registry_task() if any(str(param.dtype) in CONTROL_DTYPES for param in func.params) else None
    if task is None:
        return [(zeros, None)]
    from public_case import control_inputs
    runs = []
    for short in (True, False):
        inputs, given = dict(zeros), []
        for position, buffer, array in control_inputs(task, CONTROL_DTYPES, short):
            for i, param in enumerate(func.params):
                name = str(param.name)
                if ((i == position if spec['parameters'] else name == buffer)
                        and str(param.dtype) == str(array.dtype) and zeros[name].size == array.size):
                    inputs[name] = array.reshape(zeros[name].shape).copy()
                    given.append(f'{name} = {array.tolist()}' if short else name)
        if given:
            values = ', '.join(given) if short else f"the numsim case's {', '.join(given)}"
            runs.append((inputs, INPUTS_CHECKED.format(values=values)))
    return runs or [(zeros, None)]


def checked_on(runs, check):
    """(report, note) of the first of the runs (control_input_runs) whose report settles the kernel. An error, an
    unfinished check or an exception on inputs before the last says nothing: a kernel need only accept the last. A
    review report with a finding that kept the check from finishing (finding_class) is an unfinished check too. A
    run killed for its memory ends the check here: the next inputs are larger and would need more."""
    for inputs, note in runs[:-1]:
        try:
            report = check(inputs)
        except Exception:
            continue
        if report.get('verdict') in ('clean', 'review') and not any(
                finding_class(f) in ('unfinished', 'unclassified') for f in report.get('findings', [])):
            return report, note
    inputs, note = runs[-1]
    return check(inputs), note


def check_registry_task(path, mode, spec):
    """The same checks for a registry task: its entry and buffers, and its oracle's NumSim case. A test
    kernel (check's entry) has a spec of its name and parameters None: no parameter rule, no oracle."""
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode}
    entry, parameters = spec['entry'], spec['parameters'] and tuple(spec['parameters'])
    stage = 'source_contract'
    try:
        validate(source, entry=entry, parameters=parameters)
        stage = 'trace_error'
        func = bounded_load(path, entry=entry, parameters=parameters)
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
        if mode in ('synccheck', 'racecheck'):
            report, note = checked_on(control_input_runs(func, spec, inputs), lambda inputs: (
                representative_check(mode, normalized, inputs, normalization)
                or getattr(tirx_harness, mode)(normalized, inputs).to_dict()))
            report['analysis_normalization'] = normalization
            note_tensor_maps(report, func, path, source)
            if note:
                report['inputs'] = note
        elif mode == 'numsim':
            from public_case import registry_case
            report = {**run_numsim(registry_case(spec), func, normalized, inputs),
                      'analysis_normalization': normalization}
        else:
            stage = 'compile_error'
            report = dump_report(func)
        result = {**identity, 'report': report}
        return {**diagnostic(result), **result}
    except Exception as exc:
        return failure(identity, stage, exc, explain(source, entry, parameters, stage, exc, path=path))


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
    error lines, a blank line, then the whole text. NVRTC's log lists warnings before errors, so a
    bounded message keeps the errors. Any other text is returned unchanged (task_worker has a copy)."""
    lines = text.splitlines()
    head = next((line for line in lines if line.startswith('NVRTC compilation failed')), None)
    errors = [line for line in lines if NVRTC_ERROR_LINE.search(line)]
    return '\n'.join([head, *errors, '', text]) if head and errors else text


def compile_kernel(func):
    """tvm.compile for sm_100a exactly as task_worker.prepare does, then the NVRTC compile its measure
    step's load runs (compile_device_source); a failure of either is a TVMCompileError."""
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'})
    try:
        executable = tvm.compile(tvm.IRModule({'main': func}), target=target)
        if WARNINGS is not None:  # the model's own check: refuse what prepare refuses here, in the same words
            from factory_contract import module_violations
            refused = module_violations(executable)
            if refused:
                raise ModuleRefused('\n'.join(refused))
        compile_device_source(executable)
        return executable
    except (MemoryError, OSError, RecursionError, ModuleRefused):
        raise
    except Exception as exc:
        # NVRTC runs inside tvm.compile when CUDA code generation compiles the source (this image), or
        # in compile_device_source; either way its log leads with the errors.
        error = TVMCompileError(nvrtc_errors_first(str(exc).replace('\0', '')))  # NVRTC's log ends with a NUL
        error.func = func  # for scope_cause
        raise error from exc


def compile_check(path):
    """The kernel loaded and compiled as the GPU evaluation's prepare step does (load_kernel, then
    tvm.compile for sm_100a), and nothing else: no PTX/CUDA dump, no checker."""
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': 'compile'}
    spec = registry_task()
    if spec is not None:
        entry, parameters = spec['entry'], tuple(spec['parameters'])
    elif os.environ.get('TIRX_TASK') == 'attention':
        entry, parameters = 'attention', ('Q', 'K', 'V', 'O')
    else:
        entry, parameters = 'gemm', ('A', 'B', 'C')
    stage = 'trace_error'
    try:
        func = load_kernel(path, entry=entry, parameters=parameters)
        stage = 'compile_error'
        compile_kernel(func)
    except Exception as exc:
        return failure(identity, stage, exc, explain(source, entry, parameters, stage, exc, path=path))
    return {**identity, 'status': 'passed', 'stage': 'compile', 'failure_kind': None}


def dump_report(func):
    from tirx_harness.dump_kernel import dump_module
    executable = compile_kernel(func)
    dump = dump_module(executable, ptx=True, sass=False, arch='sm_100a')
    for name in ('cuda', 'ptx'):
        Path('/workspace/kernel.' + name).write_text(str(getattr(dump, name)))
    return {'ok': dump.ok, 'errors': dump.errors,
            'cuda': '/workspace/kernel.cuda', 'ptx': '/workspace/kernel.ptx',
            'has_tcgen05_mma': 'tcgen05.mma' in str(dump.ptx)}


# NumSim's error of a deadlock lists every blocked warp and wait, so its last 4,000 characters begin inside one of them:
# a blockwise FP8 episode read "ctions=0/0; warp 4075 awaits mbarrier.try_wait key ..." without the word deadlock.
ERROR_KEPT = 4000
ERROR_CUT = '\n... [{count} characters left out] ...\n'


# Four blockwise FP8 episodes looked for this check in the engine's source (raw_tcgen05_mxf8_scale_values).
REPLICAS = re.compile(r'raw TCGEN block-scale replicas disagree')
REPLICAS_SEEN = ('A block-scaled tcgen05.mma read the TMEM copies of one scale byte, and two copies differ. The simulator does '
                 'not report which scale (A or B), which cells or which kernel line.')


def simulator_error(error):
    """A checker's error text for the model's own check: a deadlock (deadlock_text) or REPLICAS in plain words first, and the
    start and the end of a long one."""
    found = deadlock_text(error) or (REPLICAS_SEEN if REPLICAS.search(error) else None)
    text = f'{found}\n{error}' if found else error
    if len(text) <= ERROR_KEPT:
        return text
    cut = ERROR_CUT.format(count=len(text))  # as long as the count of what is left out, or longer
    head = (ERROR_KEPT - len(cut)) * 3 // 4
    tail = ERROR_KEPT - len(cut) - head
    return text[:head] + ERROR_CUT.format(count=len(text) - head - tail) + text[-tail:]


def deadlock_text(error):
    """DEADLOCK_SEEN for an executor's deadlock message, with its first BLOCKED_WAITS_SHOWN different waits and the
    statements that initialize their mbarriers; None for any other text."""
    if not re.search(r'(?:^|: )executor deadlock after \d+ polls', error):
        return None
    warps, waits = DEADLOCK_WARPS.search(error), []
    for part in error.split('; warp ')[1:]:
        warp, mbarrier, named = part.split(' ', 1)[0], MBARRIER_AWAITED.search(part), NAMED_AWAITED.search(part)
        if mbarrier or named:  # the same wait in another CTA is listed once
            key = mbarrier.group(1, 3, 4, 5, 6, 7) if mbarrier else named.group(1, 3, 4)
            if key not in [one[0] for one in waits]:
                waits.append((key, f'warp {warp} waits' + (MBARRIER_HAS.format(*mbarrier.groups()) if mbarrier
                                                           else NAMED_HAS.format(*named.groups()))))
        if len(waits) == BLOCKED_WAITS_SHOWN:
            break
    text = DEADLOCK_SEEN.format(count=f': {len(warps[1].split(","))} warps were blocked' if warps else '')
    return with_mbarriers(text + (f' For example, {"; ".join(one[1] for one in waits)}.' if waits else ''))


def failure(identity, stage, exc, message=None):
    # `message` only rewords the error (explain); the stage and failure kind come from exc as before.
    if isinstance(exc, ModuleRefused):
        stage = 'source_contract'  # its failure kind in the GPU evaluation
    # A reworded source_contract error already names the line and rule; the contract's own traceback
    # (ast internals such as "malformed node or string ... <ast.BinOp>") would only repeat it.
    reworded = stage == 'source_contract' and message is not None and message != str(exc)
    error = message or str(exc)
    # A name hint (explain, NAME_HINT) leads the error; a long error keeps it and its last characters.
    head = error.split('\n', 1)[0] if 'did you mean' in error.split('\n', 1)[0] else ''
    if WARNINGS is not None and stage == 'checker_execution':
        error = simulator_error(error)
    error = error if len(error) <= 4000 else (head + '\n' + error[-(3999 - len(head)):] if head else error[-4000:])
    result = {**identity, 'stage': stage, 'failure_kind': 'checker_unsupported' if isinstance(exc, CheckerUnsupportedError) else stage,
              'error': error}
    if not reworded:
        result['traceback'] = traceback.format_exc()[-5000:]
    # Native NumSim exposes unsupported semantics as a typed exception.
    from tirx_harness.numsim import UnsupportedTIRxError
    if isinstance(exc, UnsupportedTIRxError):
        result['failure_kind'] = 'checker_unsupported'
    if isinstance(exc, TVMCompileError):
        # TVM states the diagnostic first and then prints the offending IR.
        result['compiler'] = 'tvm'
        result['error'] = (message or str(exc))[:4000]
    return {**result, **diagnostic(result)}


# How far the model's own command is (main sets it): the sandbox stops a command at its time limit, and one check
# or probe can take longer. None in the CPU gate, whose output and files are unchanged.
PROGRESS = None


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
            pid = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


class Progress:
    """The steps a running command has finished and the one it is in: a line on stream as each changes, and the report
    file, which main replaces with the final report."""

    def __init__(self, mode, path, artifact, stream, saved):
        self.mode, self.artifact, self.stream, self.saved = mode, artifact, stream, saved
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest() if Path(path).is_file() else None
        self.running, self.steps, self.seen_load = mode, {}, False
        if mode != 'probe':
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
        where = '' if steps else f'; finished steps are saved in {self.artifact}'
        self.running, self.steps = name, dict(steps)
        self.line(f'probe: {"; ".join([*done, f"running {name}"])} ({names.index(name) + 1} of {len(names)}){where}')
        self.save()

    def loaded(self):
        if not self.seen_load:
            self.seen_load = True
            self.line(f'{self.mode}: the kernel is loaded' + ('' if self.mode == 'probe' else f'; running {self.mode}'))


# The sandbox shows the progress lines after the command's stdout, so the last one stood below the printed result and
# read as a check still running (an MXFP8 episode started a second probe to wait for a failed one). One line closes them.
CLOSING_FINISHED = '{tool} finished: {outcome}; result in {file}'
CLOSING_ENDED = '{tool} did not finish: it {how} while {running} was running; result in {file}'


def outcome(result):
    """How a finished check ended, for its closing progress line; of a probe, with the step that ended it."""
    steps = (result.get('report') or {}).get('steps') if result.get('tool') == 'probe' else None
    at = [name for name, step in steps.items() if step.get('status') != 'passed'][-1:] if steps else []
    at = at[0] if at else ''
    if result['status'] == 'passed':
        return 'passed'
    if result.get('failure_kind') in NO_VERDICT_KINDS:
        return NO_VERDICT + (f' from {at}' if at else '')
    return 'failed' + (f' at {at}' if at else '')


def check(path, mode, entry=None):
    """entry: a test kernel to check instead of the task's (main's --entry); the CPU gate never passes it."""
    if mode == 'probe':
        steps = {}
        names = ('dump', 'synccheck', 'racecheck', *(() if entry else ('numsim',)))
        for name in names:
            if PROGRESS:
                PROGRESS.step(name, names, steps)
            result = check(path, name, entry)
            steps[name] = result
            if result['status'] != 'passed' and not stopped_unproven(result):
                break
        # The last step that did not pass is the probe's result: an earlier one was stopped_unproven.
        result = next((one for one in reversed(steps.values()) if one['status'] != 'passed'), result)
        return {**{k: result[k] for k in ('status', 'stage', 'failure_kind')},
                'source_sha256': result['source_sha256'], 'tool': mode,
                'report': {'ok': all(x['status'] == 'passed' for x in steps.values()),
                           'steps': steps, 'scope': 'CPU compile/checker probe of a test kernel; no numerical check'
                           if entry else 'CPU compile/checker/numerical probe; no GPU evaluation'}}
    if entry:
        return check_registry_task(path, mode, {'entry': entry, 'parameters': None})
    spec = registry_task()
    if spec is not None:
        return check_registry_task(path, mode, spec)
    source = Path(path).read_text()
    identity = {'source_sha256': hashlib.sha256(source.encode()).hexdigest(), 'tool': mode}
    stage = 'source_contract'
    try:
        attention = os.environ.get('TIRX_TASK') == 'attention'
        validate(source, entry='attention', parameters=('Q','K','V','O')) if attention else validate(source)
        stage = 'trace_error'
        func = (bounded_load(path, entry='attention', parameters=('Q','K','V','O')) if attention
                else bounded_load(path, entry='gemm', parameters=('A','B','C')))
        check_expression_size(func)
        note_warnings(func, path)
        note_mbarriers(func, path, source)
        refuse_uncompilable(func, path, source)
        import numpy as np
        import tirx_harness
        inputs = {str(param.name): np.zeros(static_shape(param), dtype='uint16')
                  for param in func.params}
        if mode in ('synccheck', 'racecheck', 'numsim'):
            stage = 'checker_execution'
            analysis_func, refolded = checked_loop_form(path, source, func,
                entry='attention' if attention else 'gemm',
                parameters=('Q','K','V','O') if attention else ('A','B','C'))
            normalized, normalization = normalize_for_checks(with_target_arch(analysis_func))
            normalization['verified_refolded_loops'] = refolded
        if mode in ('synccheck', 'racecheck'):
            stage = 'checker_execution'
            report = (representative_check(mode, normalized, inputs, normalization)
                      or getattr(tirx_harness, mode)(normalized, inputs).to_dict())
            report['analysis_normalization'] = normalization
            note_tensor_maps(report, func, path, source)
        elif mode == 'numsim':
            # One exact case is an API/numerical probe, not a substitute for the independent GPU case suite.
            from public_case import attention_case, gemm_case
            stage = 'checker_execution'
            names = [str(p.name) for p in func.params]
            case = attention_case(names) if attention else gemm_case(names, int(np.sqrt(inputs[names[0]].size)))
            report = {**run_numsim(case, func, normalized, inputs), 'analysis_normalization': normalization}
        else:
            stage = 'compile_error'
            report = dump_report(func)
        result = {**identity, 'report': report}
        return {**diagnostic(result), **result}
    except Exception as exc:
        entry, parameters = (('attention', ('Q', 'K', 'V', 'O')) if os.environ.get('TIRX_TASK') == 'attention'
                             else ('gemm', ('A', 'B', 'C')))
        return failure(identity, stage, exc, explain(source, entry, parameters, stage, exc, path=path))


# A kernel whose threads all write every output can make the checkers return hundreds of thousands
# of findings (and other huge lists or strings); serializing them exhausted the gate's memory and its
# output limit. Results are bounded by construction before anything is serialized. The verdict and
# the other identity/status fields are never altered.
LIST_KEPT = 50
STRING_KEPT = 4096
KEYS_KEPT = 200
FALLBACK_FINDINGS = 5
# proven_findings_total (diagnostic) is the CPU gate's count of a failed check's proven findings, which the
# evaluate result shows; it survives every bound, as the failure kind does.
PROTECTED = ('verdict', 'ok', 'failure_kind', 'status', 'stage', 'source_sha256', 'tool', 'proven_findings_total')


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
            or (isinstance(value[k], str) and len(value[k]) <= 1024))}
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
                   'each without its details; findings_not_shown counts the rest. The full report is the '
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
WHERE_SHOWN = 3
WHERE_ROLES = {'reader_operation': 'read', 'writer_operation': 'write', 'blocked_operations': 'wait'}
OPERATION_ID = re.compile(r'kernel:(\d+)/warp:\d+/seq:\d+/source:op:(\d+)')
MESSAGE_ACCESS = re.compile(r'\bkind:(load|store)\b')
NO_LINE = 'no kernel.py line recorded for the operation'
# The name of the file that main checks. The texts of this file say kernel.py; for a check of /workspace/kernel2.py
# file_named puts the file's own name before their line numbers. A SwiGLU episode read "no kernel.py line recorded"
# for a wait at line 133 of its kernel2.py and changed another barrier.
KERNEL_FILE = 'kernel.py'
KERNEL_PATH = None  # its path, when the name is another: a span of the library's pipeline.py is not the model's file
KERNEL_PLACE = re.compile(r'(?<![\w/.-])kernel\.py(?=:\d)|(?<=\bno )kernel\.py(?= line recorded)')
TIR_FORM = '; its TIR form: `{text}`'
CALLED_FROM = ' (called from {lines})'
ANCHOR = {'kernel': '; the finding is attributed to the whole kernel (kernel.py:{line}), not to one statement',
          'launch': '; the finding is attributed to the launch (kernel.py:{line}), not to one statement'}


def file_named(node):
    """A result, or a text of it, with KERNEL_FILE as the file of its line numbers. The checker's own details stay."""
    if KERNEL_FILE == 'kernel.py':
        return node
    if isinstance(node, dict):
        return {k: v if k == 'details' else file_named(v) for k, v in node.items()}
    if isinstance(node, list):
        return [file_named(value) for value in node]
    return KERNEL_PLACE.sub(lambda _: KERNEL_FILE, node) if isinstance(node, str) else node


def _span_chain(span):
    """The kernel.py (KERNEL_FILE) lines of a source span, outermost call first: the last is the statement itself, the
    others the lines it is called from (a helper's statement)."""
    if not isinstance(span, dict):
        return ()
    if span.get('kind') == 'sequential':
        return tuple(line for part in span.get('spans') or [] for line in _span_chain(part))
    line = span.get('line')
    named = str(span.get('source_name') or '')
    ours = (os.path.realpath(named) == KERNEL_PATH if KERNEL_PATH and '/' in named
            else named.rsplit('/', 1)[-1] == KERNEL_FILE)
    return (line,) if ours and isinstance(line, int) and line > 0 else ()


def _int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _records(node, role=None, kernel=None):
    """(role, kernel index, dict) of every dict in a finding's details: the role from the nearest access
    kind, the kernel index from the nearest record that names one."""
    if isinstance(node, dict):
        if isinstance(node.get('access_kind'), str):
            role = node['access_kind']
        kernel = _int(node.get('kernel_index')) if _int(node.get('kernel_index')) is not None else kernel
        yield role, kernel, node
        for key, value in node.items():
            yield from _records(value, WHERE_ROLES.get(key, role), kernel)
    elif isinstance(node, list):
        for value in node:
            yield from _records(value, role, kernel)


def operation_lines(findings):
    """{(kernel index, source_op_id): its kernel.py lines (_span_chain)} of every operation the findings
    record with a span."""
    lines = {}
    for finding in findings:
        if isinstance(finding, dict):
            for _, kernel, record in _records(finding.get('details')):
                chain = _span_chain(record.get('source_span'))
                op = _int(record.get('source_op_id'))
                if chain and 'scope' not in record and op is not None and kernel is not None:
                    lines.setdefault((kernel, op), chain)
    return lines


def _statement(source_lines, line, callers=()):
    text = source_lines[line - 1].strip() if 0 < line <= len(source_lines) else ''
    return (f'kernel.py:{line}' + (f' `{_line(text, 120)}`' if text else '')
            + (CALLED_FROM.format(lines=', '.join(f'kernel.py:{c}' for c in callers)) if callers else ''))


def _line(text, keep):
    return text if len(text) <= keep else text[:keep - 3] + '...'


def finding_where(finding, source_lines, operations):
    """Where a finding is in kernel.py, as one line: 'write at kernel.py:104 `A[i] = x` / read at ...';
    without an operation's line, what is known (NO_LINE, TIR_FORM, ANCHOR)."""
    details = finding.get('details')
    access = MESSAGE_ACCESS.search(str(finding.get('message') or ''))
    default = {'load': 'read', 'store': 'write'}[access[1]] if access else None
    sites, anchor, tir, named = {}, None, None, None
    for role, kernel, record in _records(details):
        chain = _span_chain(record.get('source_span'))
        if 'scope' in record:
            # An anchor of the scope operation is the statement itself, as evaluate reads it (finding_feedback.kernel_sites).
            named = named or (chain if record['scope'] == 'operation' else None)
            anchor = anchor or ((record['scope'], chain[-1]) if chain and record['scope'] in ANCHOR else None)
            continue
        if not chain and _int(record.get('source_op_id')) is not None and kernel is not None:
            chain = operations.get((kernel, record['source_op_id']), ())
        if chain:
            line = chain[-1]
            if line not in sites or (sites[line][0] is None and role):
                sites[line] = (role, chain[:-1])
        elif tir is None and isinstance(record.get('source_text'), str) and record['source_text'].strip():
            tir = ' '.join(record['source_text'].split())
    if not sites:
        for kernel, op in OPERATION_ID.findall(str(finding.get('message') or '')):
            chain = operations.get((int(kernel), int(op)))
            if chain:
                sites.setdefault(chain[-1], (None, chain[:-1]))
    if named and not sites:
        sites[named[-1]] = (None, named[:-1])
    if sites:
        parts = [(f'{role or default} at ' if role or default else '') + _statement(source_lines, line, callers)
                 for line, (role, callers) in list(sites.items())[:WHERE_SHOWN]]
        if len(sites) > WHERE_SHOWN:
            parts.append(f'{len(sites) - WHERE_SHOWN} more lines')
        return ' / '.join(parts)
    text = NO_LINE + (TIR_FORM.format(text=_line(tir, 160)) if tir else '')
    return text + (ANCHOR[anchor[0]].format(line=anchor[1]) if anchor else '')


AFTER_COMMIT = ('kernel.py:{alloc} `{code}` allocates shared memory after `{commit_code}` (line {commit}), which '
                'fixed the size of the shared memory: what is allocated later lies outside it. Call commit() after the last '
                'allocation, or leave it out: it is then called at the end of the kernel.')


def after_commit(source):
    """AFTER_COMMIT for the first allocation from a txl.smem_pool() after its commit() in the source, or None.
    finding_feedback.after_commit is the same, for evaluate."""
    try:
        functions = [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef)]
    except (SyntaxError, ValueError):
        return None
    lines = source.splitlines()
    for fn in functions:
        nodes, pools, commits = list(ast.walk(fn)), {}, {}
        for n in sorted((n for n in nodes if isinstance(n, ast.Assign)), key=lambda n: n.lineno):
            value = ast.unparse(n.value)
            for target in n.targets:  # pool = txl.smem_pool(); and pool.pool, the pool it wraps
                if value.startswith('txl.smem_pool('):
                    pools[ast.unparse(target)] = pools[ast.unparse(target) + '.pool'] = ast.unparse(target)
                elif value in pools:
                    pools[ast.unparse(target)] = pools[value]
        calls = sorted((n for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)),
                       key=lambda n: n.lineno)
        for n in calls:
            used = [ast.unparse(n.func.value)] if n.func.attr.startswith(('alloc', 'commit')) else [
                ast.unparse(arg) for arg in n.args[:1]]  # txl.Pipeline(pool, ...), txl.MBarrier(pool, ...)
            pool = next((pools[name] for name in used if name in pools), None)
            if pool and n.func.attr == 'commit' and not n.args and not n.keywords:
                commits.setdefault(pool, n.lineno)
            elif pool and n.lineno > commits.get(pool, n.lineno):
                return AFTER_COMMIT.format(alloc=n.lineno, code=lines[n.lineno - 1].strip()[:120], commit=commits[pool],
                                           commit_code=lines[commits[pool] - 1].strip()[:80])
    return None


def past_shared_memory(finding):
    """Whether a finding is an access that starts at or past the end of the kernel's shared memory."""
    found = re.search(r'pointer byte range \[(\d+), \d+\) exceeds (\d+) bytes', str(finding.get('message')))
    return bool(finding.get('kind') == 'oob' and found and int(found[1]) >= int(found[2]) <= 1 << 18
                and '\\"shared\\"' in json.dumps(finding.get('details')))


# A finding about an mbarrier initialized again names the first initialization only by an operation id ("prior event:
# kernel:0/warp:8/seq:1/source:op:146"): a blockwise FP8 episode searched its reports for that id for seven turns.
INITIALIZED_AGAIN = ('mbarrier_reinit_without_inval', 'mbarrier_reinit_while_active', 'mbarrier_reinit_before_consumption',
                     'mbarrier_causal_already_initialized')
INITIALIZED_AT = 'The mbarrier at shared-memory byte {byte} is initialized at {sites}.'


def initialized_again(finding):
    """INITIALIZED_AT for a finding about an mbarrier that is initialized again, or None."""
    place = BARRIER_PLACE.search(str(finding.get('message')))
    sites = place and finding.get('kind') in INITIALIZED_AGAIN and initialized_at(place[1])
    return INITIALIZED_AT.format(byte=place[1], sites=sites) if sites else None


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
        lines, operations, late = source.splitlines(), operation_lines(findings), after_commit(source)
        def cause(finding):
            text = limit_reached(finding) or (late if late and past_shared_memory(finding) else initialized_again(finding))
            return {'cause': text} if text else {}
        report['findings'] = [{**{k: f[k] for k in ('status', 'kind') if k in f},
                               'where': finding_where(f, lines, operations), **cause(f), **f}
                              if isinstance(f, dict) else f
                              for f in findings]
    return result


# ---- A check that ended at a barrier -------------------------------------------------------------
# A barrier finding the check does not take as proof (harness_check.ENGINE_INTERNAL_KINDS: the check ends
# without a verdict, checker_execution) is a fact about the simulated kernel, not a failure of the tool. Its
# text says what the checker saw and at which barrier, and that the checker does not know which side is at
# fault. The finding's class, the failure_kind and the grade do not depend on it. This block is the same in
# setup/tirx-b200/harness_check.py (the model's own check) and examples/tirx_agent/finding_feedback.py
# (evaluate); test_barrier_messages compares them.
BARRIER_KIND = re.compile(r'deadlock|elect_sync_named_barrier|(?:mbarrier|named_barrier|cluster_barrier|'
                          r'synchronization|fixed_sync|aligned_sync)_\w+')
BARRIER_STOP = '{tool} gives no verdict because of a barrier in the simulated kernel. {seen} {undecided}'
UNDECIDED = ('The tool did not crash. It does not know whether the kernel uses the barrier wrongly or the checker '
             'cannot follow a correct use, so this is neither a proven defect nor a clean result.')
BARRIER_ID = r'PhysicalBarrierId \{ allocation_id: \d+, byte_offset: \d+, target_global_cta_id: \d+ \}'
BARRIER_PLACE = re.compile(r'byte_offset: (\d+), target_global_cta_id: (\d+)')
BARRIER_NAME = 'the mbarrier at shared-memory byte {} of CTA {}'
BARRIER_OPERATION = r'kernel:\d+/warp:\d+/seq:\d+/source:op:\d+/loops:\[[^\]]*\]'
BARRIER_OPERATION_IDS = re.compile(r'kernel:(\d+)/warp:(\d+)/seq:\d+/source:op:(\d+)')
# (the checker's message, the same in plain words). {barrier} is the message's barrier; {op1} and {op2} are
# its operations in order, else the finding's own: the warp, and the kernel.py line if the report records it.
# A phase is the checker's generation: phases are numbered from 0 at the barrier's initialization.
BARRIER_SEEN = [(re.compile(pattern.replace('BARRIER', BARRIER_ID).replace('OPERATION', BARRIER_OPERATION)), text)
                for pattern, text in (
    (r'transaction completion targeted already-complete mbarrier BARRIER generation (?P<g>\d+)',
     '{op1} issued an asynchronous operation for phase {g} of {barrier}, and it completed when that phase was '
     'already complete: the phase had received every arrival and transaction byte it was set to expect without '
     'this operation.'),
    (r'transaction completion for mbarrier BARRIER generation (?P<g>\d+) is stale; current generation is (?P<h>\d+)',
     '{op1} issued an asynchronous operation for phase {g} of {barrier}, and it completed when the barrier was '
     'already in phase {h}.'),
    (r'mbarrier BARRIER generation (?P<g>\d+) wait OPERATION can be overtaken by generation (?P<h>\d+) completion',
     '{op1} waits for phase {g} of {barrier}. The checker found nothing that keeps phase {h}, which {op2} signals, '
     'from completing before this wait returns.'),
    (r'mbarrier wait phase for BARRIER must be 0 or 1, got (?P<g>-?\d+)',
     '{op1} waits on {barrier} with phase value {g}. The checker accepts only 0 or 1.'),
    (r'mbarrier BARRIER generation (?P<g>\d+) received (?P<n>\d+) arrivals, expected (?P<m>\d+)',
     # The count is taken after the arrive that passed {m}, whose active lanes count one by one.
     '{op1} signaled {barrier}, which then had at least {n} arrivals in phase {g}; the checker expected {m}. The check '
     'stopped at the first arrive past that count, so more may follow. An arrive executed by several threads of a warp '
     'counts for each of them.'),
    (r'mbarrier\.init does not happen before (?P<what>.+?) on BARRIER epoch \d+ generation (?P<g>\d+)',
     '{op1} uses {barrier} ({what}, phase {g}). The checker found no synchronization that orders the '
     'initialization of the barrier before this use.'),
    (r'next-generation (?P<what>arrive|mbarrier\.expect_tx) attempted on BARRIER before generation (?P<g>\d+) was '
     r'consumed; prior event: OPERATION at OPERATION',
     '{op2} started the next phase of {barrier} ({what}) before the checker saw any wait return for phase {g}, '
     'which {op1} had completed.'),
    (r'(?P<what>mbarrier[\w. ]*) on BARRIER epoch \d+ started before generation (?P<g>\d+) was consumed',
     '{op1} started the next phase of {barrier} ({what}) before the checker saw any wait return for phase {g}.'),
    (r'generation (?P<g>\d+) consumption does not happen before (?P<what>.+?) on BARRIER epoch \d+ '
     r'generation (?P<h>\d+)',
     '{op1} uses {barrier} for phase {h} ({what}). The checker found no synchronization that orders the wait for '
     'phase {g} before this use.'),
)]
BARRIER_USES = {'mbarrier completion issue': 'issue of an asynchronous operation that signals it'}
BARRIER_REPORTED = 'The checker reported: {message}'
# The fact comes first: NVFP4 episodes 2 and 9 read "gives no verdict" and evaluated a kernel that then hung on the GPU.
DEADLOCK_STOP = '{seen} {tool} gives no verdict on it. {undecided}'
DEADLOCK_SEEN = 'No thread can continue in the simulation{count}.'
DEADLOCK_COUNT = re.compile(r'(\d+) blocked warps')
DEADLOCK_WARPS = re.compile(r'blocked warps: \[([\d, ]+)\]')
# A blocked wait as the checker describes it: the barrier, the phase and what had arrived.
MBARRIER_AWAITED = re.compile(r'key mbarrier\[allocation#\d+\+(\d+)\]\[op=\d+\]@cta\[(\d+)\]\S* phase (\d+);.*?'
                              r'arrival_count=(\d+)/(\d+), transactions=(\d+)/(\d+)')
NAMED_AWAITED = re.compile(r'key named_barrier\[(\d+)\]\[op=\d+\]@cta\[(\d+)\]\S*;.*?arrival_count=(\d+)/(\d+)')
MBARRIER_HAS = ' for phase value {2} on ' + BARRIER_NAME.format('{0}', '{1}') + (
    ' (recorded: {3} of {4} arrivals, {5} of {6} transaction bytes)')
NAMED_HAS = ' at named barrier {0} of CTA {1} (recorded: {2} of {3} threads arrived)'
BLOCKED_WAITS_SHOWN = 2
BARRIER_MESSAGE_KEPT = 400
# The same for an access past the end of the CTA's shared memory (harness_check.UNSETTLED_OOB in the form that
# says so): the checker names the address, the memory's size and the nearest view, and leaves open what the GPU
# does with it.
ACCESS_STOP = '{tool} gives no verdict because of a shared-memory access in the simulated kernel. {seen} {undecided}'
ACCESS_UNDECIDED = ('The tool did not crash. It does not know whether this access faults on the GPU, so this is neither a '
                    'proven defect nor a clean result.')
ACCESS_MESSAGE = re.compile(
    r'raw shared address (?P<address>\d+) \(lane (?P<lane>\d+)\) exceeds allocation or does not name a declared '
    r"shared-memory view: the CTA's shared memory is bytes \[0, (?P<size>\d+)\) and the address is (?P<past>the first "
    r'byte past its end|\d+ bytes past its end)(?:; the nearest declared view is (?P<view>[^\n]*?\d+ bytes long), and '
    r'the address is (?P<beside>[^\n]*))?')
ACCESS_SEEN = ("Lane {lane} of {op} accessed shared-memory address {address}. The CTA's shared memory is bytes [0, {size}), "
               'so the address is {past}.')
ACCESS_VIEW = ' The nearest declared view is {view}{beside}.'


def barrier_operation(kernel, warp, op, site):
    """'warp 5 at kernel.py:524 `...`': site(kernel, op) is the operation's kernel.py line, else None."""
    line = site(kernel, op)
    return f'warp {warp}' + (f' at {line}' if line else '')


def blocked_at(details, site):
    """The first BLOCKED_WAITS_SHOWN different blocked waits a deadlock records, each a warp, its line and what
    its barrier had received; '' when it records none in a known form."""
    shown, seen = [], set()
    blocked = details.get('blocked_operations')
    for item in blocked if isinstance(blocked, list) else []:
        operation = item.get('operation') if isinstance(item, dict) else None
        text = str(item.get('description') or '') if isinstance(item, dict) else ''
        mbarrier, named = MBARRIER_AWAITED.search(text), NAMED_AWAITED.search(text)
        if not (mbarrier or named):
            continue
        operation = operation if isinstance(operation, dict) else {}
        # The same wait in another warp or CTA is listed once.
        key = (operation.get('source_op_id'), *(mbarrier.group(1, 3, 4, 5, 6, 7) if mbarrier else named.group(1, 3, 4)))
        if key in seen or len(shown) == BLOCKED_WAITS_SHOWN:
            continue
        seen.add(key)
        who = barrier_operation(operation.get('kernel_index'), item.get('warp_id'), operation.get('source_op_id'), site)
        shown.append(f' For example, {who} waits' if not shown else f'; {who} waits')
        shown[-1] += MBARRIER_HAS.format(*mbarrier.groups()) if mbarrier else NAMED_HAS.format(*named.groups())
    return ''.join(shown) + ('.' if shown else '')


def barrier_seen(finding, site, where):
    """What the checker saw at the barrier of a finding, in plain words; the checker's own message when it is in
    no known form. site gives an operation's kernel.py line (barrier_operation), where the finding's."""
    message, details = finding['message'], finding.get('details')
    details = details if isinstance(details, dict) else {}
    if finding['kind'] == 'deadlock':
        count, warps = DEADLOCK_COUNT.search(message), DEADLOCK_WARPS.search(message)
        count = count[1] if count else len(warps[1].split(',')) if warps else None
        waits = blocked_at(details, site)
        return (DEADLOCK_SEEN.format(count=f': {count} warps were blocked' if count else '')
                + (waits or f' Where: {where}.'))
    for pattern, text in BARRIER_SEEN:
        found = pattern.search(message)
        if found is None:
            continue
        ids = BARRIER_OPERATION_IDS.findall(message[found.start():])
        own = details.get('operation')
        if not ids and isinstance(own, dict):
            ids = [(own.get('kernel_index'), own.get('global_warp_id'), own.get('source_op_id'))]
        # Each operation once, in order: a wait's message repeats it.
        ids = list(dict.fromkeys(tuple(int(i) for i in one) for one in ids if None not in one))
        operations = [barrier_operation(*one, site) for one in ids] or ['a warp']
        named = {k: BARRIER_USES.get(v, v) for k, v in found.groupdict().items()}
        seen = text.format(barrier=BARRIER_NAME.format(*BARRIER_PLACE.search(found[0]).groups()), op1=operations[0],
                           op2=operations[-1], **named)
        seen = seen[0].upper() + seen[1:]
        return seen if any('kernel.py:' in one for one in operations) else f'{seen} Where: {where}.'
    text = message if len(message) <= BARRIER_MESSAGE_KEPT else message[:BARRIER_MESSAGE_KEPT - 3] + '...'
    return f'{BARRIER_REPORTED.format(message=text)}. Where: {where}.'



def access_seen(finding, site, where):
    """Which access past the end of the CTA's shared memory a finding names, in plain words, or None when its
    message is not in that form; site and where as in barrier_seen."""
    found = ACCESS_MESSAGE.search(finding['message'])
    if finding.get('kind') != 'oob' or found is None:
        return None
    details = finding.get('details')
    own = details.get('operation') if isinstance(details, dict) else None
    ids = [own.get(k) for k in ('kernel_index', 'global_warp_id', 'source_op_id')] if isinstance(own, dict) else [None]
    warp = re.match(r'warp (\d+) ', finding['message'])
    operation = (barrier_operation(*ids, site) if None not in ids else f'warp {warp[1]}' if warp else 'a warp')
    seen = ACCESS_SEEN.format(op=operation, **found.groupdict())
    if found['view']:
        beside = '' if found['beside'] == found['past'] else f'; the address is {found["beside"]}'
        seen += ACCESS_VIEW.format(view=found['view'], beside=beside)
    return seen if 'kernel.py:' in operation else f'{seen} Where: {where}.'


# An error verdict without a finding that proves a defect or names a stop above (diagnostic, UMBRELLA_KIND,
# BOOKKEEPING_OOB): a blockwise FP8 episode read it as "synccheck passed".
ERROR_START = ' gives no verdict: the checker stopped on an error that does not prove a defect. '
ERROR_REST = ' Later operations were not checked. '
ERROR_STOP = ('{tool}' + ERROR_START + '{seen}' + ERROR_REST + 'The cause may be the kernel or the checker.')
LATE_ARRIVAL = re.compile(
    r'waiter for completion action PhysicalCompletionAction \{.*?byte_offset: (\d+), target_global_cta_id: (\d+) \}, '
    r'generation: (\d+), kind: Arrival \{ warp_id: (\d+), arrival_count: \d+ \} \} did not register generation \3: '
    r'Ready \{ generation: Some\(\3\)')
LATE_ARRIVAL_SEEN = ('The checker counted an asynchronous arrive of warp {3} on ' + BARRIER_NAME.format('{0}', '{1}') + ' for phase '
                     '{2}, and that phase was already complete when the arrive took effect.')


def error_stop(first, tool, where):
    """ERROR_STOP for the unproven error `first`."""
    late, place = LATE_ARRIVAL.search(first['message']), BARRIER_PLACE.search(first['message'])
    if late:
        seen = LATE_ARRIVAL_SEEN.format(*late.groups())
    else:
        seen = BARRIER_REPORTED.format(message=_line(first['message'].strip(), BARRIER_MESSAGE_KEPT)) + '.'
        seen += f' It names {BARRIER_NAME.format(*place.groups())}.' if place else ''
    if not place or not initialized_at(place[1]):
        seen += f' Where: {where}.'
    return ERROR_STOP.format(tool=tool, seen=seen)


def no_verdict_stop(result, source=''):
    """stop_text with the statements that initialize the mbarriers it names."""
    text = stop_text(result, source)
    return text and with_mbarriers(text)


def stop_text(result, source=''):
    """What the checker saw, for a check without a verdict (checker_execution), or a probe whose last step that did not
    pass (the one its reason is about) is such a check, whose first unfinished finding is a barrier finding (BARRIER_STOP) or an access past the end of the CTA's shared
    memory (ACCESS_STOP); None otherwise."""
    report = result.get('report')
    if result.get('failure_kind') != 'checker_execution' or not isinstance(report, dict):
        return None
    if isinstance(report.get('steps'), dict):
        return stop_text(last_not_passed(report) or {}, source)
    findings = [f for f in report.get('findings') or [] if isinstance(f, dict)]
    first = next((f for f in findings if finding_class(f) in ('unfinished', 'unclassified')), None)
    unproven = first is None and stopped_unproven(result)
    if unproven:
        first = next((f for f in findings if f.get('status', 'error') == 'error'), None)
    if first is None or not isinstance(first.get('message'), str):
        return None
    lines, operations = source.splitlines(), operation_lines(findings)

    def site(kernel, op):
        chain = operations.get((kernel, op))
        return _statement(lines, chain[-1], chain[:-1]) if chain else None
    tool, where = result.get('tool') or 'check', finding_where(first, lines, operations)
    if unproven:
        return error_stop(first, tool, where)
    access = access_seen(first, site, where)
    if access:
        return ACCESS_STOP.format(tool=tool, seen=access, undecided=ACCESS_UNDECIDED)
    if first.get('kind') not in ENGINE_INTERNAL_KINDS or not BARRIER_KIND.fullmatch(first['kind']):
        return None
    shape = DEADLOCK_STOP if first['kind'] == 'deadlock' else BARRIER_STOP
    return shape.format(tool=tool, seen=barrier_seen(first, site, where), undecided=UNDECIDED)


# ---- A race says which order is missing ------------------------------------------------------------
# A data_race finding names one missing order (ordering_failure). The text states what the checker found and orders of
# steps that it accepts, never what the hardware needs; where the finding leaves open which access should come first or
# which step is missing, it says so, and a finding without the field gets no text here. This block is the same in
# setup/tirx-b200/harness_check.py (the model's own check) and examples/tirx_agent/finding_feedback.py (evaluate);
# test_finding_feedback compares them.
#
# What the checker's fields mean: missing_proxy_bridge is reported whenever the two accesses use different proxies
# and no complete chain (completion, proxy fence, synchronization) orders them, whatever part of it exists; the other
# failures are for one proxy. `prior` is only the access the checker recorded first (for global memory not even that):
# an asynchronous access is recorded when it completes but carries the identity of its issue, so a copy that is
# `current` may have been issued long before `prior`. Which was issued first is known in one warp, from
# per_warp_sequence, and nowhere else (race_first). async_lifetime_not_drained adds that the thread of `current` had
# seen the issue of `prior`. loop_frames are the loops around the operation in the checked program, outermost first,
# each with how often its body had run before (engine-rs operation.rs LoopFrame; exact per access:
# test_native_race_loop_instances).
RACE_PAGE = ' See /opt/venv/lib/python3.12/site-packages/tirx_kernels/tirx_lite/docs/{}.md.'
RACE_CAUSE = (('missing_proxy_bridge', re.compile(r'no (\w+)->(\w+) proxy bridge from (\S+) to (\S+) orders')),
              ('async_lifetime_not_drained', re.compile('an asynchronous access is not completed before')),
              ('missing_same_warp_lane_order', re.compile('different lanes in the same warp have no')),
              ('missing_inter_actor_sync', re.compile('no synchronization edge orders the actors')),
              ('missing_release_acquire', re.compile('no release/acquire edge orders')))
RACE_KINDS = re.compile(r'unordered (read|write)/(read|write) on ')
RACE_SPACES = re.compile(r'/lane:\d+ \w+ (\w+) allocation#')
RACE_PLACES = re.compile(r'/warp:(\d+)/seq:(\d+)/')
# A PTX operation's name in the report (without tirx.ptx.) -> the instruction the text names, by prefix, in order.
RACE_OPS = (('cp_async_bulk', 'cp.async.bulk'), ('cp_reduce_async_bulk', 'cp.reduce.async.bulk'),
            ('cp_async', 'cp.async'), ('tcgen05_mma', 'tcgen05.mma'), ('tcgen05_cp', 'tcgen05.cp'),
            ('tcgen05_ld', 'tcgen05.ld'), ('tcgen05_st', 'tcgen05.st'),
            ('wgmma', 'wgmma.mma_async'), ('ldmatrix', 'ldmatrix'), ('stmatrix', 'stmatrix'), ('st', 'st'), ('ld', 'ld'))
RACE_BULK = ('cp.async.bulk', 'cp.reduce.async.bulk')
# How a thread waits until its own asynchronous operation has completed.
RACE_DONE = {'cp.async': ' (cp.async.wait_group or cp.async.wait_all)',
             'tcgen05.mma': ' (its tcgen05.commit signals an mbarrier)',
             'tcgen05.cp': ' (its tcgen05.commit signals an mbarrier)',
             'tcgen05.ld': ' (tcgen05.wait::ld)', 'tcgen05.st': ' (tcgen05.wait::st)',
             **dict.fromkeys(RACE_BULK, ' (the mbarrier it signals)')}
# A bulk copy from shared to global memory (s2g in its name) signals no mbarrier: it completes through a bulk group of the
# thread that issued it. PTX puts the implicit proxy fence after the completion, which wait_group.read does not wait for.
RACE_GROUP_DONE = ' (in the thread that issued it: cp.async.bulk.commit_group, then cp.async.bulk.wait_group)'
RACE_FENCE = '`fence.proxy.async.shared::cta`'
# Accesses of different proxies to shared memory: one order when one warp issued both, else both possible orders. The
# model's command keeps a next step of up to 1,024 characters whole, so every text with its additions stays below that.
RACE_BRIDGE = ('The checker found no order from {a} ({pa} memory proxy) to {b} ({pb} proxy), which the same warp issued '
               'later; it does not take a barrier or wait alone as one. An order it accepts{thread}: {order}. '
               'The finding does not say which step is missing.')
RACE_BRIDGE_EITHER = ('The checker found no order between {w} ({pw} memory proxy) and {r} ({pr} proxy); a barrier or wait '
                      'alone does not count. {open} Orders it accepts{thread}: if the read needs this write, '
                      '{order}; if the write replaces data already read, {back}.')
RACE_OPEN = 'The finding does not say which of them should come first.'
RACE_OPEN_ASYNC = ('{X} may have been issued before or after the other access. Its completion, not '
                   'its issue, has to be ordered.')
RACE_COPY_FENCE = ' A fence executed before the copies have finished does not cover them.'
RACE_STORE_SIGNAL = " cp.async.mbarrier.arrive signals that a thread's cp.async copies have finished; it does not cover this store."
RACE_PROXIES = ('The checker found no order between the two accesses, which use different memory proxies (generic and async). An '
                'order it accepts has a proxy fence (`fence.proxy.async`) as well as a synchronization of the threads; the '
                'completion of an earlier bulk copy includes that fence.')
RACE_UNFINISHED = ('{A} was issued before {b}, but nothing shows that it had completed by then; a barrier between threads '
                   'does not wait for that. The missing order is from its completion{done} to {b}.{signal}')
RACE_COPY_SIGNAL = " cp.async.mbarrier.arrive signals to an mbarrier that a thread's cp.async copies have finished."
RACE_UNORDERED = 'The checker found no order between {a} and {b}. '
RACE_UNSYNCED = ('No synchronization between threads, such as a barrier or an mbarrier signal and wait, orders {a} and '
                 '{b}.')
RACE_COMPLETION = (' {X} is asynchronous: if it comes first, the missing order is from its completion{done}, not only from '
                   'its issue.')
RACE_GLOBAL = ('No synchronization orders {a} and {b}. A barrier of one CTA orders only accesses of that CTA\'s threads; no '
               'barrier or mbarrier orders accesses of CTAs in different clusters.')
RACE_SAME = 'Two threads write overlapping bytes with the same statement, and nothing orders the writes.'
RACE_LANES = 'Different threads of one warp execute {a} and {b}, and nothing orders them.'
RACE_ACQUIRE = ('No synchronization orders the two accesses, at least one of which is atomic. A signal through memory orders '
                'them only with release semantics or a fence on the writing side and acquire semantics or a fence on the '
                'reading side; within one CTA, a barrier between them also does.')
RACE_FIRST = 'About the first finding: '
# What is missing in a few words, to stand before the two accesses in a line that may be cut.
RACE_MISSING = {'missing_proxy_bridge': 'no generic/async proxy bridge orders the two accesses (see memory_proxies.md)',
                'async_lifetime_not_drained': 'the completion of an asynchronous access is not ordered with the other access',
                'missing_same_warp_lane_order': 'nothing orders two threads of one warp',
                'missing_inter_actor_sync': 'no synchronization orders the two accesses',
                'missing_release_acquire': 'no release/acquire pair orders the two accesses'}
RACE_LOOPS = (' First finding: {} (from 0, outermost first; Python loops are not counted; an asynchronous access: '
              'when issued).')


def race_failure(finding):
    """The ordering_failure of a data_race finding, from its details, else its message; None when it has none."""
    details = finding.get('details') if isinstance(finding.get('details'), dict) else {}
    message = str(finding.get('message') or '')
    return details.get('ordering_failure') or next((name for name, cause in RACE_CAUSE if cause.search(message)), None)


def race_missing(finding):
    """RACE_MISSING of a data_race finding; None when it does not say what is missing."""
    return RACE_MISSING.get(race_failure(finding)) if isinstance(finding, dict) and finding.get('kind') == 'data_race' else None


def race_loops(finding, report):
    """RACE_LOOPS with the txl loop iterations of a race's two accesses (the checked program holds no Python loop: tracing
    ran it); '' when neither is in a txl loop, or when the checker
    changed the loops of the program it ran (analysis_normalization), whose iterations are then not the kernel's."""
    changed = (report or {}).get('analysis_normalization')
    if not isinstance(changed, dict) or changed.get('verified_refolded_loops') != 0 or changed.get(
            'vectorized_loops_scalarized') != 0 or not isinstance(finding.get('details'), dict):
        return ''
    texts, looped = [], False
    for side in (finding['details'].get(key) for key in ('prior', 'current')):
        frames = ((side or {}).get('operation') or {}).get('loop_frames')
        if not isinstance(frames, list) or side.get('access_kind') not in ('read', 'write'):
            return ''
        passes = '/'.join(str(frame.get('iteration_ordinal')) for frame in frames)
        looped = looped or bool(frames)
        other = 'other ' if texts and texts[0].startswith(side["access_kind"]) else ''
        texts.append(f'{other}{side["access_kind"]} ' + (f'in txl loop iteration {passes}' if frames else 'in no txl loop'))
    return RACE_LOOPS.format(', '.join(texts)) if looped else ''


def race_sides(finding):
    """The two accesses of a data_race finding, prior first, from its details, else its message: each its kind, op, proxy,
    space, warp and sequence (one operation of the warp), loop iterations and source, None for what is not said."""
    details = finding.get('details') if isinstance(finding.get('details'), dict) else {}
    message = str(finding.get('message') or '')
    bridge = details.get('proxy_bridge') if isinstance(details.get('proxy_bridge'), dict) else {}
    kinds, cause = RACE_KINDS.search(message), RACE_CAUSE[0][1].search(message)
    spaces, places, sides = RACE_SPACES.findall(message), RACE_PLACES.findall(message), []
    for i, key in enumerate(('prior', 'current')):
        side = details.get(key) if isinstance(details.get(key), dict) else {}
        operation = side.get('operation') if isinstance(side.get('operation'), dict) else {}
        source = operation.get('source') if isinstance(operation.get('source'), dict) else {}
        name = str(source.get('op_name') or '').removeprefix('tirx.ptx.')
        place = [int(number) for number in places[i]] if len(places) == 2 else [None, None]
        frames = operation.get('loop_frames')
        kind = side.get('access_kind') or (kinds[i + 1] if kinds else None)
        op = next((op for prefix, op in RACE_OPS if name == prefix or name.startswith(prefix + '_')), None)
        grouped = op in RACE_BULK and 's2g' in name.split('_')
        sides.append({
            'op': op, 'grouped': grouped, 'done': RACE_GROUP_DONE if grouped else RACE_DONE.get(op, ''),
            'kind': kind if kind in ('read', 'write') else 'access',
            'proxy': bridge.get(f'{key}_proxy') or (cause[i + 1] if cause else None),
            'space': side.get('space') or (spaces[i] if len(spaces) == 2 else None),
            'warp': operation.get('global_warp_id', place[0]), 'seq': operation.get('per_warp_sequence', place[1]),
            'loops': [frame.get('iteration_ordinal') for frame in frames] if isinstance(frames, list) else None,
            'source': source.get('source_span')})
    return sides


def race_first(prior, current):
    """The two accesses in the order in which their warp issued them; None when two warps, or one operation, did."""
    if None in (prior['warp'], prior['seq'], current['seq']) or prior['warp'] != current['warp'] or prior['seq'] == current['seq']:
        return None
    return (prior, current) if prior['seq'] < current['seq'] else (current, prior)


def race_bridge(first, second, name='name'):
    """The steps from `first` to `second`, of different proxies, that the checker accepts as an order in shared memory;
    name: 'short' when their kinds tell them apart."""
    if first['proxy'] == 'generic':
        done = (f'wait until its copies have finished{first["done"]}, then ' if first['op'] == 'cp.async' else
                '' if first['op'] else f'wait until {first[name]} has completed, if it is asynchronous, then ')
        return f'{done}{RACE_FENCE}, then synchronize with the thread that issues {second["op"] or second[name]}'
    done = f'wait until {first[name]} has completed{first["done"]}, '
    if first['grouped']:
        return (f'{done}which includes the proxy fence, then synchronize with the thread of {second[name]} if it is another '
                f'one, then {second[name]}')
    if first['op'] in RACE_BULK:
        return f'{done}which includes the proxy fence, then {second[name]}'
    return f'{done}then {RACE_FENCE}, then {second[name]}'


def race_order(finding):
    """Which order a data_race finding shows missing and an order that works; None when it does not say."""
    if not isinstance(finding, dict) or finding.get('kind') != 'data_race':
        return None
    failure, (prior, current) = race_failure(finding), race_sides(finding)
    sides, page = (prior, current), None
    for side in sides:
        side['short'] = f'the {side["kind"]}'
        side['name'] = side['short'] + (f' by {side["op"]}' if side['op'] else '')
    if prior['name'] == current['name']:
        prior['name'], current['name'] = f'one {prior["name"][4:]}', f'the other {current["name"][4:]}'
    capital = lambda side: side['name'][0].upper() + side['name'][1:]
    first = race_first(prior, current)
    shared = prior['space'] == current['space'] == 'shared'
    pending = [side for side in sides if side['op'] in RACE_DONE]
    one = prior['seq'] is not None and prior['seq'] == current['seq'] and (
        prior['warp'] == current['warp'] or prior['source'] and prior['source'] == current['source']
        and prior['op'] == current['op'] and prior['loops'] is not None and prior['loops'] == current['loops'])
    if failure in RACE_MISSING and one and prior['kind'] == current['kind'] == 'write':
        return RACE_SAME
    if failure == 'missing_proxy_bridge':
        text, page = RACE_PROXIES, 'memory_proxies'
        if shared and {prior['proxy'], current['proxy']} == {'generic', 'async'}:
            generic = prior if prior['proxy'] == 'generic' else current
            notes = generic['op'] == 'cp.async' and RACE_COPY_FENCE or generic['op'] == 'st' and RACE_STORE_SIGNAL or ''
            # The thread of the generic access runs every step, except the wait for a bulk group.
            grouped, thread = prior['grouped'] or current['grouped'], f', in the thread of {generic["short"]}'
            if first:
                a, b = first
                text = RACE_BRIDGE.format(a=a['name'], b=b['name'], pa=a['proxy'], pb=b['proxy'],
                                          thread='' if a['grouped'] else thread,
                                          order=race_bridge(a, b)) + (notes if a is generic else '')
            elif {prior['kind'], current['kind']} == {'read', 'write'}:
                write, read = (prior, current) if prior['kind'] == 'write' else (current, prior)
                copy = next((side for side in sides if side['op'] == 'cp.async'), None)
                text = RACE_BRIDGE_EITHER.format(
                    w=write['name'], r=read['name'], pw=write['proxy'], pr=read['proxy'], thread='' if grouped else thread,
                    open=RACE_OPEN_ASYNC.format(X=capital(copy)) if copy else RACE_OPEN,
                    order=(thread[2:] + ', ' if grouped else '') + race_bridge(write, read, 'short'),
                    back=race_bridge(read, write, 'short')) + (notes if write is generic and not copy else '')
    elif failure == 'async_lifetime_not_drained':
        page = 'mbarrier'
        a, b = first or (prior, current)
        if a in pending and (first or b not in pending):
            text = RACE_UNFINISHED.format(A=capital(a), b=b['name'], done=a['done'],
                                          signal=RACE_COPY_SIGNAL if a['op'] == 'cp.async' else '')
        else:
            text = RACE_UNORDERED.format(a=prior['name'], b=current['name']) + RACE_OPEN_ASYNC.format(
                X=capital(pending[0]) if len(pending) == 1 else 'An asynchronous access')
    elif failure in ('missing_inter_actor_sync', 'missing_same_warp_lane_order'):
        lanes = failure == 'missing_same_warp_lane_order'
        text = RACE_LANES if lanes else RACE_GLOBAL if prior['space'] == 'global' else RACE_UNSYNCED
        text = text.format(a=prior['name'], b=current['name'])
        page = None if lanes or prior['space'] == 'global' else 'mbarrier'
        ways = dict.fromkeys((side['op'], side['done']) for side in pending)
        for op, done in ways:  # two bulk copies that complete in different ways: each is named with its access
            side = next(side for side in pending if (side['op'], side['done']) == (op, done))
            text += RACE_COMPLETION.format(X=op if len(ways) == len({op for op, _ in ways}) else capital(side), done=done)
    elif failure == 'missing_release_acquire':
        text = RACE_ACQUIRE
    else:
        return None
    return text + (RACE_PAGE.format(page) if page else '')


def race_step(findings, report=None):
    """race_order of the first of the shown findings, marked as such when another of them needs another text, with
    its race_loops; report: the check's report."""
    text = race_order(findings[0]) if findings else None
    if text and any(race_order(finding) != text for finding in findings[1:]):
        text = RACE_FIRST + text[0].lower() + text[1:]
    return text and text + race_loops(findings[0], report)


def race_next_step(result):
    """race_step's text of a failed check whose first proven finding is a race (of a probe's first failed step); None for
    any other result."""
    report = result.get('report') if isinstance(result.get('report'), dict) else {}
    if result.get('failure_kind') != 'checker_findings':
        return None
    if isinstance(report.get('steps'), dict):
        steps = (step for step in report['steps'].values() if isinstance(step, dict)
                 and step.get('failure_kind') == 'checker_findings')
        return race_next_step(next(steps, {}))
    findings = report.get('findings') if isinstance(report.get('findings'), list) else []
    return race_step([f for f in findings if isinstance(f, dict) and proven_defect(f)], report)


def stop_note(stop):
    """The summary's sentence for a no_verdict_stop text; None for any other text."""
    if ERROR_START in str(stop):
        return ERROR_NOTE
    if str(stop).startswith(DEADLOCK_SEEN.split('{')[0]):
        return DEADLOCK_NOTE
    return (BARRIER_NOTE if str(stop).endswith(UNDECIDED) else ACCESS_NOTE if str(stop).endswith(ACCESS_UNDECIDED)
            else None)


def stop_text_growth(result):
    """How many bytes longer a result is by no_verdict_stop's or race_next_step's text than by the generic texts it
    replaces: added to the printed budget, so that the text displaces no finding."""
    steps = (result.get('report') or {}).get('steps') if isinstance(result.get('report'), dict) else None
    grown = sum(stop_text_growth(step) for step in steps.values()) if isinstance(steps, dict) else 0
    note = stop_note(result.get('next_step'))
    if note:
        grown += _size(result['next_step']) - _size(NEXT_STEPS['checker_execution'])
        grown += len(note) - len(INCOMPLETE) if result.get('tool') != 'probe' else 0
    if result.get('failure_kind') == 'checker_findings' and isinstance(result.get('next_step'), str):
        grown += max(0, _size(result['next_step']) - _size(NEXT_STEPS['checker_findings']))
    return grown


PRINTED_KEYS = ('verdict', 'findings', 'findings_total', 'findings_truncated', 'summary', 'inputs',
                'analysis_normalization')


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
MISMATCH_REASON = 'the NumSim outputs differ from the expected ones; see report.'
MISMATCH_INITIAL = ('the NumSim outputs differ from the expected ones: {count} of the {failed} wrong elements have the same '
                    'value as before the launch; see report.')


# The status of a check that ended without a verdict, as the model's command prints and saves it (one_shape). check() itself,
# whose result the CPU gate and the grade read, says failed or unsupported. A SwiGLU probe read "status": "failed" and
# "no verdict" in one result.
NO_VERDICT = 'no verdict'
NO_VERDICT_KINDS = ('checker_unsupported', 'checker_execution')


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
            return _line(f'{name}: {reason}', REASON_CHARS if len(reason) <= REASON_CHARS else len(name) + 2 + len(reason))
    findings = [f for f in report.get('findings') or [] if isinstance(f, dict)]
    if isinstance(result.get('error'), str) and result['error'].strip():
        reason = result['error'].strip()
        if result.get('failure_kind') in ('source_contract', 'trace_error', 'compile_error'):
            # A longer text with a rule, up to there; without one its first line, which a compiler's output may follow.
            said = ' '.join(reason.split())
            if len(said) > EXPLAINED_CHARS and '\nRule: ' not in reason:
                said = ' '.join(reason.split('\n', 1)[0].split())
            if len(said) > REASON_CHARS:
                return _line(said, EXPLAINED_CHARS)
    elif ERROR_START in str(result.get('next_step')):
        reason = 'no verdict: ' + result['next_step'].split(ERROR_START, 1)[1].split(ERROR_REST)[0]
    elif stop_note(result.get('next_step')):
        reason = stop_note(result['next_step'])
    elif findings:
        first = findings[0]
        if limit_reached(first):
            return 'no verdict: ' + limit_reached(first)
        count = max(len(findings), _int(report.get('findings_total')) or 0)
        # The place last and whole, so a long message is cut, not the place.
        place = _line(str(first.get('where', NO_LINE)), 120)
        shape = FINDINGS_REASON if result.get('failure_kind') == 'checker_findings' else NO_VERDICT_REASON
        # A race: what is missing, whole, and then as much of the two places as fits.
        missing = race_missing(first)
        if missing:
            place = _line(str(first.get('where', NO_LINE)), REASON_CHARS - len(missing) - 60)
        fields = dict(count=count, s='' if count == 1 else 's', kind=first.get('kind'), where=place)
        if first.get('kind') in INITIALIZED_AGAIN and first.get('cause'):
            return _line(f'{fields["count"]} finding{fields["s"]}; the first: {fields["kind"]}: {first["cause"]}', REASON_CHARS)
        room = REASON_CHARS - len(shape.format(message='', **fields))
        reason = shape.format(message=missing or _line(str(first.get('message')), max(room, 40)), **fields)
    elif result.get('failure_kind') == 'numerical_mismatch':
        parts = [part for part in report.get('mismatches') or [] if isinstance(part, dict)]
        count = sum(part['still_initial']['elements'] for part in parts if 'still_initial' in part)
        reason = MISMATCH_INITIAL.format(count=count, failed=sum(part['failed'] for part in parts)) if count else MISMATCH_REASON
    elif isinstance(report.get('summary'), str):
        reason = report['summary']
    else:
        reason = NOT_PASSED.format(tool=tool)
    return _line(' '.join(reason.split()), REASON_CHARS)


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
    if first.get('status') in ('failed', 'unsupported') and result.get('failure_kind') in NO_VERDICT_KINDS:
        first['status'] = NO_VERDICT
    return {**first, 'reason': reason_of(whole), **{k: v for k, v in result.items() if k not in first and k != 'reason'},
            'report': report}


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
DUMP_FILES = ('kernel.cuda', 'kernel.ptx')
DUMP_REMOVED = '{files} of an earlier dump: removed when this one started. This dump wrote none.'


def remove_dump(workspace):
    """Remove the files an earlier dump wrote, so that they never stand for a source that did not compile; their names."""
    removed = []
    for name in DUMP_FILES:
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


def main(argv=None, workspace=Path('/workspace'), stdout=None):
    options = parser().parse_args(argv)
    if options.entry and options.mode == 'numsim':
        parser().error(NO_TEST_NUMSIM)
    global PROGRESS, WARNINGS, KERNEL_FILE, KERNEL_PATH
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
        return {**label, **bound_result(result, SAVED_BUDGET)}
    WARNINGS = warnings = []
    MBARRIERS.clear()
    started = time.strftime(CHECKED_AT)
    mark_outdated(options.path, options.mode, workspace)
    removed = remove_dump(workspace) if options.mode in ('dump', 'probe') else []
    progress = None
    try:
        PROGRESS = progress = Progress(options.mode, options.path, Path(artifact),
                                       progress_stream() if stdout is None else None, saved)
        result = check(options.path, options.mode, *([options.entry] if options.entry else []))
    except (OSError, UnicodeDecodeError) as exc:  # the kernel file cannot be read
        result = {'status': 'failed', 'stage': options.mode, 'failure_kind': 'checker_execution', 'tool': options.mode,
                  'source_sha256': None, 'error': f'{type(exc).__name__}: {exc}'}
    finally:
        PROGRESS = WARNINGS = None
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
    emit(result, options.mode, workspace, label, stdout, checked=(options.path, started))
    if progress is not None:
        progress.line(CLOSING_FINISHED.format(tool=options.mode, outcome=outcome(result), file=artifact))
    return 1 if failed else 0


def emit(result, mode, workspace, label, stdout=None, checked=None):
    """Write a result (main's saved) to its report files and print it, both with reason and report (one_shape). checked:
    the file and when its check started, which the report files say after the reason (mark_outdated)."""
    whole = one_shape(result)
    said = {'checked': {'file': str(Path(checked[0]).resolve()), 'sha256': result['source_sha256'],
                        'at': checked[1]}} if checked and result['source_sha256'] else {}
    first = {k: whole[k] for k in ('not_the_submission', 'status', 'reason') if k in whole}
    serialized = json.dumps({**first, **said, **whole}, separators=(',', ':'), default=str)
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
    budget = PRINTED_BUDGET - 400 - (_size(label) if label else 0) + stop_text_growth(result)
    printed = without_counts(one_shape({**label, **bound_result(result, budget, compact=True)}, whole))
    printed['full_report'] = artifact
    printed['archived_report'] = str(archived)
    print(json.dumps(printed, separators=(',', ':'), default=str), file=stdout)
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
    options = parser().parse_args(argv)
    path = workspace / (options.mode + '-report.json')
    try:
        kept = json.loads(path.read_text()) if path.stat().st_mtime >= end['begun'] - 1 else {}
    except (OSError, ValueError):
        kept = {}
    # Another check that runs at the same time writes the same file.
    kept = kept if (kept.get('status'), kept.get('command_pid')) == ('unfinished', os.getpid()) else {}
    running = kept.get('running') or options.mode
    steps = (kept.get('report') or {}).get('steps') or {}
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
    if steps:
        reason += ENDED_STEPS.format(steps=', '.join(steps))
    try:
        sha256 = kept.get('source_sha256') or hashlib.sha256(Path(options.path).read_bytes()).hexdigest()
    except OSError:
        sha256 = None
    result = {'status': 'unfinished', 'stage': running, 'failure_kind': 'checker_execution', 'source_sha256': sha256,
              'tool': options.mode, 'running': running, 'reason': reason, 'next_step': ENDED_NEXT_STEP}
    if options.mode == 'probe':
        result['report'] = {'ok': False, 'steps': steps}
    label = {'not_the_submission': NOT_THE_SUBMISSION.format(name=options.entry)} if options.entry else {}
    emit({**label, **result}, options.mode, workspace, label, stdout,
         checked=(options.path, time.strftime(CHECKED_AT, time.localtime(end['begun']))))
    stream = progress_stream() if stdout is None else None
    if stream is not None:
        try:
            os.write(stream, (CLOSING_ENDED.format(tool=options.mode, how=how, running=running, file=path) + '\n').encode())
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
