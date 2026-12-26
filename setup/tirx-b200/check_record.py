"""One record for each check result, and the only code that turns a record into sentences.

A CPU check's result is read in two places: the model's own command (harness_check.py, in the sandbox) and evaluate
(examples/tirx_agent, in the controller). Both get their facts and their sentences here:

  finding_record(finding, kernel, ...)   the facts of one finding
  check_record(result, kernel, classify) the outcome of one check, and where and why it stopped without a verdict
  candidate_record(report, credit)       the outcome of one evaluated candidate, and whether it is scored
  say(record, part)                      the sentences: where, order, cause, stop, ... (TEXTS)

A record holds facts, never sentences:

  kind      the checker's name for the finding
  places    [{role, line, code, called_from, library_op}] of its operations in the kernel, the caller outermost first
  anchor    {scope, line, code}: the whole kernel or its launch, where the checker names no statement
  tir       {text, what}: an operation without a line, as TIRx prints it
  evidence  the numbers and names behind the kind, by topic: race, deadlock, barrier, error, late_arrive, limit, ...
  unknown   the facts that the checker did not give and a reader would look for
  guessed   the topics of evidence that are read out of the wording of the checker's message or out of the kernel's
            source, because the report has no field for them: they can break when the wording changes
  raw       the checker's own message

Records and sentences change no verdict: diagnostic (harness_check.py) and failure_credit (performance_reward.py) never
read them. This file uses only the standard library, since it runs in the sandbox and in the controller.
"""
import ast
import json
import os
import re


class Kernel:
    """The checked file: its source, its name and path (path None: any kernel.py), and {byte: [statement]} of the
    statements that initialize an mbarrier, where the caller knows them (harness_check.note_mbarriers)."""

    def __init__(self, source='', file='kernel.py', path=None, mbarriers=None):
        self.source, self.lines = source or '', (source or '').splitlines()
        self.file, self.path, self.mbarriers = file, path, mbarriers or {}

    def owns(self, name):
        """Whether a span's source_name is this file: a span of the library's pipeline.py is not the model's."""
        name = str(name or '')
        return os.path.realpath(name) == self.path if self.path and '/' in name else name.rsplit('/', 1)[-1] == self.file

    def chain(self, span):
        """The lines of a source span in this file, outermost call first: the last is the statement itself, the others the
        lines it is called from."""
        if not isinstance(span, dict):
            return ()
        if span.get('kind') == 'sequential':
            return tuple(line for part in span.get('spans') or [] for line in self.chain(part))
        line = _int(span.get('line'))
        return (line,) if line and line > 0 and self.owns(span.get('source_name')) else ()

    def ends_outside(self, span):
        """Whether the innermost part of a span is in another file: an operation of a library call made at the line."""
        while isinstance(span, dict) and span.get('kind') == 'sequential':
            parts = [part for part in span.get('spans') or [] if isinstance(part, dict)]
            span = parts[-1] if parts else None
        return isinstance(span, dict) and bool(span.get('source_name')) and not self.owns(span['source_name'])

    def code(self, line):
        return self.lines[line - 1].strip() if 0 < line <= len(self.lines) else ''

    def place(self, chain, role=None, library_op=None):
        return {'role': role, 'line': chain[-1], 'code': self.code(chain[-1]), 'called_from': list(chain[:-1]),
                'library_op': library_op}


def _int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _dict(value):
    return value if isinstance(value, dict) else {}


MORE = ' (more in next_step)'


def clip_sentences(text, keep):
    """The first sentences of a text that is longer than keep characters, and MORE. A period in `code` ends none."""
    if len(text) <= keep:
        return text
    ends = [m.end() - 1 for m in re.finditer(r'\. ', text) if m.end() - 1 <= keep - len(MORE) and text[:m.start()].count('`') % 2 == 0]
    return (text[:ends[-1]] if ends else clip(text, keep - len(MORE))) + MORE


def clip(text, keep):
    """The start of a text that is longer than keep characters."""
    return text if len(text) <= keep else text[:keep - 3] + '...'


# ---- Where: the operations of a finding ------------------------------------------------------------
# An operation records its source as {op_name, source_text, source_span}; an access names its kind (access_kind), an alias
# read its reader_operation and writer_operation, a deadlock its blocked_operations. A finding that the checker could
# only attribute to the kernel or its launch has a source_anchor with that scope; the scope 'operation' is a statement.
ROLES = {'reader_operation': 'read', 'writer_operation': 'write', 'blocked_operations': 'wait', 'released_by': 'release'}
ANCHORS = {'kernel': 'whole kernel', 'launch': 'launch'}
MESSAGE_ACCESS = re.compile(r'\bkind:(load|store)\b')
MESSAGE_OPERATION = re.compile(r'kernel:(\d+)/warp:(\d+)/seq:\d+/source:op:(\d+)')
TIR_KINDS = {'TensorLoad': 'an element read', 'TensorStore': 'an element write'}


def _records(node, role=None, kernel=None):
    """(role, kernel index, dict) of every dict in a finding's details: the role from the nearest access kind or key, the
    kernel index from the nearest dict that names one."""
    if isinstance(node, dict):
        if isinstance(node.get('access_kind'), str):
            role = node['access_kind']
        kernel = _int(node.get('kernel_index')) if _int(node.get('kernel_index')) is not None else kernel
        yield role, kernel, node
        for key, value in node.items():
            yield from _records(value, ROLES.get(key, role), kernel)
    elif isinstance(node, list):
        for value in node:
            yield from _records(value, role, kernel)


def operation_lines(findings, kernel):
    """{(kernel index, source_op_id): its lines (Kernel.chain)} of every operation that the findings of one report record
    with a span. The ids belong to one run of the checker and to one kernel of the module."""
    lines = {}
    for finding in findings or []:
        for _, index, record in _records(finding.get('details')) if isinstance(finding, dict) else ():
            chain, op = kernel.chain(record.get('source_span')), _int(record.get('source_op_id'))
            if chain and 'scope' not in record and op is not None and index is not None:
                lines.setdefault((index, op), chain)
    return lines


def _find_places(finding, kernel, operations):
    """(places, anchor, tir) of a finding."""
    message = str(finding.get('message') or '')
    access, details = MESSAGE_ACCESS.search(message), _dict(finding.get('details'))
    default = ({'load': 'read', 'store': 'write'}[access[1]] if access
               else details.get('effect') if isinstance(details.get('effect'), str) else None)
    race, found, anchor, tir, named = finding.get('kind') == 'data_race', {}, None, None, None
    for role, index, record in _records(details):
        span = record.get('source_span')
        chain, op = kernel.chain(span), record.get('op_name')
        if 'scope' in record:
            if chain and record['scope'] in ANCHORS:
                anchor = anchor or {'scope': record['scope'], 'line': chain[-1], 'code': kernel.code(chain[-1])}
            elif record['scope'] == 'operation':
                named = named or chain
            continue
        inside = op.removeprefix('tirx.') if chain and isinstance(op, str) and kernel.ends_outside(span) else None
        if not chain and _int(record.get('source_op_id')) is not None and index is not None:
            chain = operations.get((index, record['source_op_id']), ())
        if chain:
            # The two accesses of a race may be one statement of a helper that two lines call.
            key = chain if race else chain[-1]
            known = found.get(key)
            if known is None or (known['role'] is None and role):
                known = found[key] = kernel.place(chain, role, known and known['library_op'])
            known['library_op'] = known['library_op'] or inside
        elif tir is None and isinstance(record.get('source_text'), str) and record['source_text'].strip():
            tir = {'text': ' '.join(record['source_text'].split()), 'what': TIR_KINDS.get(record.get('kind')) or (
                f'a call of {op.removeprefix("tirx.")}' if isinstance(op, str) else None)}
    if not found:
        for index, _, op in MESSAGE_OPERATION.findall(message):
            chain = operations.get((int(index), int(op)))
            if chain:
                found.setdefault(chain[-1], kernel.place(chain))
    if not found and named:
        found[named[-1]] = kernel.place(named)
    for place in found.values():
        place['role'] = place['role'] or default
    # What ended a lifetime comes after the access that needed it.
    return sorted(found.values(), key=lambda place: place['role'] == 'release'), anchor, tir


NO_LINE = 'no kernel.py line recorded for the operation'
NO_LINE_OF = '{role}: no kernel.py line recorded'
TIR_FORM = '; its TIR form: `{text}`{what}'
ANCHORED = '; the finding is attributed to the {what} ({site}), not to one statement'
PLACES_SHOWN = 3


def called_from(lines):
    return ' (called from ' + ', '.join(f'kernel.py:{line}' for line in lines) + ')' if lines else ''


def statement(place):
    """kernel.py:104 `A[i] = x` [cuda.mbarrier_wait] (called from kernel.py:95)."""
    return (f'kernel.py:{place["line"]}' + (f' `{clip(place["code"], 120)}`' if place.get('code') else '')
            + (f' [{place["library_op"]}]' if place.get('library_op') else '')
            + called_from(place.get('called_from')))


def _where(record):
    """'write at kernel.py:104 `A[i] = x` / read at ...'; without an operation's line, what is known."""
    parts = [(f'{place["role"]} at ' if place['role'] else '') + statement(place) for place in record['places'][:PLACES_SHOWN]]
    if len(record['places']) > PLACES_SHOWN:
        more = len(record['places']) - PLACES_SHOWN
        parts.append(f'{more} more line{"s" if more > 1 else ""}')
    if parts:
        return ' / '.join(parts + [NO_LINE_OF.format(role=role) for role in record['evidence'].get('race', {}).get('no_line', [])])
    tir, anchor = record['tir'], record['anchor']
    return (NO_LINE + (TIR_FORM.format(text=clip(tir['text'], 160), what=f' ({tir["what"]})' if tir['what'] else '') if tir else '')
            + (ANCHORED.format(what=ANCHORS[anchor['scope']], site=statement(anchor)) if anchor else ''))


# ---- What a simulated run saw, whatever its verdict -------------------------------------------------
# One sentence each, the same beside a pass, a wrong result, and a crash or hang on the GPU: what happened and where.
REGISTER_NEVER_SET = 'The CPU simulation read a register that nothing had set, at {where}; it used 0.'
OUTPUT_NEVER_WRITTEN = 'The check ran to its end, and no thread wrote to output {names}.'


def register_reads(result, module):
    """One uninitialized_read finding per operation that read a register nothing had set, of an ordinary simulation (its
    NumSimResult, whose diagnostics name the operation by id; module: what was simulated, whose source_map has the lines)."""
    found = {}
    for item in getattr(result, 'diagnostics', None) or []:
        if not (isinstance(item, dict) and item.get('kind') == 'uninitialized_read' and item.get('space') == 'register'):
            continue
        index, op = item.get('kernel_index'), item.get('source_op_id')
        if (index, op) not in found:
            entry = next((entry for entry in module.spec.kernels[index].source_map if entry.op_id == op), None) if op is not None else None
            found[index, op] = {**{k: item.get(k) for k in ('status', 'kind', 'message')},
                                'details': {**item, **({'source': entry.site()} if entry else {})}}
    return list(found.values())


def register_never_set(findings, kernel):
    """REGISTER_NEVER_SET for the uninitialized_read findings of a register among these; None without one."""
    findings = [f for f in findings or [] if isinstance(f, dict)]
    reads = [f for f in findings if f.get('kind') == 'uninitialized_read' and _dict(f.get('details')).get('space') == 'register']
    if not reads:
        return None
    operations = operation_lines(findings, kernel)
    lines = list(dict.fromkeys(statement(place) for f in reads for place in _find_places(f, kernel, operations)[0]))
    more = ' / other lines' if len(lines) > PLACES_SHOWN else ''
    return REGISTER_NEVER_SET.format(where=' / '.join(lines[:PLACES_SHOWN]) + more if lines else NO_LINE)


# ---- A check that ended at a barrier -------------------------------------------------------------
# A barrier finding that the check does not take as proof (harness_check.ENGINE_INTERNAL_KINDS: the check ends without a
# verdict) is a fact about the simulated kernel, not a failure of the tool. Its text says what the checker saw and at
# which barrier, and that the checker does not know which side is at fault.
BARRIER_KIND = re.compile(r'deadlock|elect_sync_named_barrier|(?:mbarrier|named_barrier|cluster_barrier|'
                          r'synchronization|fixed_sync|aligned_sync)_\w+')
BARRIER_STOP = '{tool} gives no verdict because of a barrier in the simulated kernel. {seen} {undecided}'
UNDECIDED = ('The tool did not crash. It does not know whether the kernel uses the barrier wrongly or the checker '
             'cannot follow a correct use, so this is neither a proven defect nor a clean result.')
BARRIER_ID = r'PhysicalBarrierId \{ allocation_id: \d+, byte_offset: \d+, target_global_cta_id: \d+ \}'
BARRIER_PLACE = re.compile(r'byte_offset: (\d+), target_global_cta_id: (\d+)')
BARRIER_NAME = 'the mbarrier at shared-memory byte {} of {}'
BARRIER_OPERATION = r'kernel:\d+/warp:\d+/seq:\d+/source:op:\d+/loops:\[[^\]]*\]'
# {event: (the checker's message, the same in plain words)}. {barrier} is the message's barrier; {op1} and {op2} are
# its operations in order, else the finding's own: the warp, and the kernel.py line if the report records it.
# A phase is the checker's generation: phases are numbered from 0 at the barrier's initialization.
BARRIER_SEEN = {event: (re.compile(pattern.replace('BARRIER', BARRIER_ID).replace('OPERATION', BARRIER_OPERATION)), said)
                for event, pattern, said in (
    ('arrive after completion',
     r'transaction completion targeted already-complete mbarrier BARRIER generation (?P<g>\d+)',
     '{op1} issued an asynchronous operation for phase {g} of {barrier}, and it completed when that phase was '
     'already complete: the phase had received every arrival and transaction byte it was set to expect without '
     'this operation.'),
    ('arrive for an old phase',
     r'transaction completion for mbarrier BARRIER generation (?P<g>\d+) is stale; current generation is (?P<h>\d+)',
     '{op1} issued an asynchronous operation for phase {g} of {barrier}, and it completed when the barrier was '
     'already in phase {h}.'),
    ('wait overtaken',
     r'mbarrier BARRIER generation (?P<g>\d+) wait OPERATION can be overtaken by generation (?P<h>\d+) completion',
     '{op1} waits for phase {g} of {barrier}. The checker found nothing that keeps phase {h}, which {op2} signals, '
     'from completing before this wait returns.'),
    ('phase value',
     r'mbarrier wait phase for BARRIER must be 0 or 1, got (?P<g>-?\d+)',
     '{op1} waits on {barrier} with phase value {g}. The checker accepts only 0 or 1.'),
    ('too many arrivals',
     r'mbarrier BARRIER generation (?P<g>\d+) received (?P<n>\d+) arrivals, expected (?P<m>\d+)',
     # The count is taken after the arrive that passed {m}, whose active lanes count one by one.
     '{op1} signaled {barrier}, which then had at least {n} arrivals in phase {g}; the checker expected {m}. The check '
     'stopped at the first arrive past that count, so more may follow. An arrive executed by several threads of a warp '
     'counts for each of them.'),
    ('initialization not ordered',
     r'mbarrier\.init does not happen before (?P<what>.+?) on BARRIER epoch \d+ generation (?P<g>\d+)',
     '{op1} uses {barrier} ({what}, phase {g}). The checker found no synchronization that orders the '
     'initialization of the barrier before this use.'),
    ('next phase after a completed one',
     r'next-generation (?P<what>arrive|mbarrier\.expect_tx) attempted on BARRIER before generation (?P<g>\d+) was '
     r'consumed; prior event: OPERATION at OPERATION',
     '{op2} started the next phase of {barrier} ({what}) before the checker saw any wait return for phase {g}, '
     'which {op1} had completed.'),
    ('next phase too early',
     r'(?P<what>mbarrier[\w. ]*) on BARRIER epoch \d+ started before generation (?P<g>\d+) was consumed',
     '{op1} started the next phase of {barrier} ({what}) before the checker saw any wait return for phase {g}.'),
    ('consumption not ordered',
     r'generation (?P<g>\d+) consumption does not happen before (?P<what>.+?) on BARRIER epoch \d+ '
     r'generation (?P<h>\d+)',
     '{op1} uses {barrier} for phase {h} ({what}). The checker found no synchronization that orders the wait for '
     'phase {g} before this use.'),
)}
# mbarrier waits compare the phase's parity: once phases g and g+1 are complete, a wait for g reads as one for g+2. Single-stage
# pipelines of an MXFP8 run waited so at their end, and the models took it for a limit of the checker.
OVERTAKEN_NEXT = ' If phase {h} completes first, this wait returns only after phase {next} has completed too.'
BARRIER_USES = {'mbarrier completion issue': 'issue of an asynchronous operation that signals it'}
REPORTED = 'The checker reported: {message}'
# An error of the checker's own names, in plain words: "completion source async_groups is not quiescent at kernel exit: warp 0
# lane 0 cp.async has 56 uncommitted issue(s); ..." told two grouped FP8 episodes nothing. An issue is one copy of one thread.
OPEN_COPIES = re.compile(r'completion source async_groups is not quiescent at kernel exit: .*?warp (?P<warp>\d+) lane (?P<lane>\d+) '
                         r'(?P<op>cp\.async(?:\.bulk)?) has (?P<count>\d+) uncommitted issue', re.S)
OPEN_COPIES_SEEN = ('the kernel ended with {op} copies that no {op}.commit_group followed (the first thread listed: warp {warp}, '
                    'lane {lane}, with {count} such {copies})')
# The fact comes first: NVFP4 episodes 2 and 9 read "gives no verdict" and evaluated a kernel that then hung on the GPU.
DEADLOCK_STOP = '{seen} {tool} gives no verdict on it. {undecided}'
DEADLOCK_SEEN = "No thread can continue in the simulation: {warps} blocked in the kernel's own waits."
# A SwiGLU episode took a deadlock for a limit of the checker and evaluated a kernel that then hung twice.
DEADLOCK_UNDECIDED = UNDECIDED.replace('The tool did not crash.', 'The tool did not crash or reach a time or size limit.')
# The checker runs a deadlock again in another order of a warp's lanes (tirx-harness second_run.py) and records why that run
# did not settle it. It may have reached a limit, so DEADLOCK_UNDECIDED would be false beside it.
SECOND_RUN = ' The checker ran the kernel again, with the lanes of a warp in turns; {outcome}.'
SECOND_RUN_KEPT = 300
SECOND_RUN_UNDECIDED = UNDECIDED.replace('The tool did not crash. It', 'The checker')
DEADLOCK_COUNT = re.compile(r'(\d+) blocked warps')
DEADLOCK_WARPS = re.compile(r'blocked warps: \[([\d, ]+)\]')
# A blocked wait as the checker describes it: the barrier, the phase and what had arrived.
MBARRIER_AWAITED = re.compile(r'key mbarrier\[allocation#\d+\+(\d+)\]\[op=\d+\]@cta\[(\d+)\]\S* phase (\d+);.*?'
                              r'arrival_count=(\d+)/(\d+), transactions=(\d+)/(\d+)')
NAMED_AWAITED = re.compile(r'key named_barrier\[(\d+)\]\[op=\d+\]@cta\[(\d+)\]\S*;.*?arrival_count=(\d+)/(\d+)')
MBARRIER_HAS = (' for phase value {phase} on {barrier} ({recorded}: {arrived} of {expected} arrivals, {bytes} of '
                '{bytes_expected} transaction bytes{now})')
# The checker's counts are those of the phase the barrier is in, which stays the completed one until an arrive or an
# expect_tx starts the next (engine-rs hardware_barriers.rs: CountedPhase, begin_next_generation). A wait that is blocked at
# complete counts names the other phase value; whether an arrive is missing or the value is wrong, the checker does not
# know. The same episode read "waits for phase value 1 (recorded: 1 of 1 arrivals)" as a fault of the checker.
MBARRIER_LAST = (' for phase value {phase} on {barrier} ({recorded}: the last completed phase has value {other}, with {arrived} of '
                 '{expected} arrivals and {bytes} of {bytes_expected} transaction bytes; no arrive since then for the next '
                 'phase, which has value {phase})')
NAMED_HAS = ' at named barrier {named_barrier} of {owner} ({recorded}: {arrived} of {expected} threads arrived)'
CLUSTER_AWAITED = re.compile(r'key barrier\.cluster\[op=\d+\]@cluster\[(\d+)\]\S*.*?arrived=\[([\d, ]*)\], missing=\[([\d, ]*)\]')
CLUSTER_HAS = ' at a barrier of {owner} ({recorded}: {arrived} of {expected} warps arrived)'
AWAITED = re.compile(r'\bawaits (\S+) key ')
OTHER_AWAITED = ' for what the checker calls {awaited}'
# A run that takes the two sides of a waiting branch in turns (engine-rs completion.rs, AwaitedOperation::LaneGroup*): part of a
# warp waits for the rest of it, at a statement that all its threads run together, or only because the simulation joins them.
LANE_GROUP, LANES_JOIN = 'key engine.lane_group[', 'simulation.join'
LANES_HELD = ('the simulation holds back some threads of {who} until the other threads of their warp arrive; on the GPU nothing here '
              'makes them wait')
LANES_WAIT = ('some threads of {who} wait for the other threads of their warp at what the checker calls {awaited}, which all threads '
              'of a warp execute together')
# A warp in a loop that makes no progress waits for no barrier itself: the checker stops it until something changes.
# NVFP4 episode 16 read only of the warps at a barrier behind such a loop, and searched for the fault there.
LOOP = 'engine.semantic_progress'
LOOP_POLLS = ' in a loop that tests{tests}'
LOOP_BARRIER = (' phase value {phase} of {barrier} ({recorded}: {arrived} of {expected} arrivals, {bytes} of {bytes_expected} '
                'transaction bytes{now})')
LOOP_LAST = (' phase value {phase} of {barrier} ({recorded}: the last completed phase has value {other}, with {arrived} of {expected} '
             'arrivals and {bytes} of {bytes_expected} transaction bytes; no arrive since then for the next phase, which has value {phase})')
LOOP_REPEATS = ' in a loop whose repetitions change nothing{last}'
LOOP_LATEST = '; the last operation recorded of {it} is at {place}'
LOOP_NO_LINE = '; no kernel.py line recorded'
# The phases of a barrier count from 1 at its initialization, their values alternate from 0.
PHASE_NOW = '; the barrier is in phase {number} since its initialization, which has value {value}'
GROUPS_SEEN = ' {all}: {groups}.'  # all: GROUPS_ALL where the listed groups hold every blocked warp, else GROUPS_SOME
GROUPS_ALL, GROUPS_SOME = 'All of them, by wait', 'By wait'
GROUPS_MORE = '. {more} more group{s} of waits {are} not listed'
GROUP_WARPS = '{count} warps (the first: warp {warp})'
BLOCKED_WAITS_SHOWN = 3  # without the checker's groups: of the first waits that it kept
BLOCKED_GROUPS_SHOWN = 8
MESSAGE_KEPT = 400
# An error verdict without a finding that proves a defect or names a stop above (harness_check.stopped_unproven): a
# blockwise FP8 episode read it as "synccheck passed".
ERROR_STOP = ('{tool} gives no verdict: the checker stopped on an error that does not prove a defect. {seen} Operations '
              'after that point, if any, were not checked. The cause may be the kernel or the checker.')
# The one form of every error that stops the simulation, and of a read of bytes that nothing wrote: ERROR_PARTS that are
# known, then the simulator's own reason. The engine records the parts (engine-rs executor.rs EngineError::text_with_facts and
# synccheck's engine_error_to_py); a part it does not know is left out.
ERROR_PARTS = ('{operation}', 'line {line}', 'operand {operand}', 'position {position}')
RELEASED = '; released by {operation}'
# What the engine puts before a warp's error, for a checker that records no reason: the failed warp, then the operation.
ENGINE_ERROR_PREFIX = re.compile(r'(?:warp \d+ failed: )+(?:kernel:\d+/warp:\d+/seq:\d+/source:op:\d+/loops:\[[^\]]*\] '
                                 r'kind:\w+ active_mask:0x[0-9a-fA-F]+: )?')
# racecheck ran to its end and lists the writes whose values were equal on zeros and may differ on other data
# (harness_check.without_verdict): the one race of status incomplete.
EQUAL_WRITES_STOP = '{seen} The check could not show that the values are always equal, so it gives no verdict.'
EQUAL_WRITES_SEEN = 'Two unordered writes to one address stored equal values in the check on zeros: {where}.'
# synccheck's run where the buffers end stopped on an error, and the run that decides has no result (harness_check.undecided_end).
END_WHY = {'late': 'a check with {own}, which decides, was stopped at its time limit',
           'failed': 'a check with {own}, which decides, ended without a result',
           'no time': 'there was no time left for a check with {own}, which decides',
           None: 'a check with {own}, which decides, stopped before its end'}
END_STOP = '{seen} So {tool} gives no verdict.'
END_SEEN = ('With {values}, a sequence that ends where the buffers end, the check stopped on an error. {error} That proves no defect, '
            'because a kernel need not accept these values, but {why}.')
LATE_ARRIVAL = re.compile(
    r'waiter for completion action PhysicalCompletionAction \{.*?byte_offset: (\d+), target_global_cta_id: (\d+) \}, '
    r'generation: (\d+), kind: Arrival \{ warp_id: (\d+), arrival_count: \d+ \} \} did not register generation \3: '
    r'Ready \{ generation: Some\(\3\)')
LATE_ARRIVAL_SEEN = ('The checker counted an asynchronous arrive of warp {warp} on {barrier} for phase {phase}, and that phase '
                     'was already complete when the arrive took effect.')
# The same stops in one sentence, for the report's summary, beside a next_step that holds the whole text.
NOTES = {'barrier': 'What the checker saw at a barrier of the kernel kept it from a verdict (see next_step).',
         'deadlock': 'No thread can continue in the simulation, and the checker gives no verdict on it (see next_step).',
         'buffer_end': 'The check stopped on an error at the end of the buffers, and the check that decides about it has no result (see '
                       'next_step).',
         'error': 'The checker stopped on an error that does not prove a defect of the kernel, so there is no verdict (see next_step).',
         'equal_writes': 'Unordered writes stored equal values on zeros, which does not settle whether they always do, so there is no '
                         'verdict (see next_step).'}
# An engine error at an operation of the kernel that the check does not take as proof. It neither says that the kernel is
# wrong nor that the checker is.
ENGINE_STOP = '{tool} stopped with an error: {error}'
ENGINE_KEPT = 600
# An analysis that ended at a limit of the checker, which records its name: NVFP4 episode 11 read "analysis incomplete
# (no kernel.py line recorded...)" and looked for an operation of its kernel that the checker does not know.
LIMIT_REACHED = 'The checker reached its own limit ({limit}) before it finished the analysis. '
NO_EVIDENCE = "This is not evidence for or against the kernel's correctness."
# Kinds that never keep a check from its verdict (harness_check.UMBRELLA_KIND), and barrier kinds that are the checker's
# own capacity or lost state, not about the kernel (harness_check.ENGINE_LIMIT_KINDS).
UMBRELLA = re.compile(r'completion_source_\w*|synchronization_collective_publication')
BARRIER_LIMITS = frozenset({
    'mbarrier_causal_completion_token_space_exhausted', 'mbarrier_causal_completion_token_unknown',
    'mbarrier_causal_epoch_overflow', 'mbarrier_completion_token_space_exhausted',
    'mbarrier_future_completion_not_bufferable', 'mbarrier_unknown_completion_token'})
AFTER_COMMIT = ('kernel.py:{alloc} `{code}` allocates shared memory after `{commit_code}` (line {commit}), which '
                'fixed the size of the shared memory: what is allocated later lies outside it. Call commit() after the last '
                'allocation, or leave it out: it is then called at the end of the kernel.')
# A finding about an mbarrier initialized again names the first initialization only by an operation id ("prior event:
# kernel:0/warp:8/seq:1/source:op:146"): a blockwise FP8 episode searched its reports for that id for seven turns.
INITIALIZED_AGAIN = ('mbarrier_reinit_without_inval', 'mbarrier_reinit_while_active', 'mbarrier_reinit_before_consumption',
                     'mbarrier_causal_already_initialized')
INITIALIZED_AT = 'The mbarrier at shared-memory byte {byte} is initialized at {sites}.'
MBARRIER_SITES = 3


# ---- A race says which order is missing ------------------------------------------------------------
# A data_race finding names one missing order (ordering_failure). The text states what the checker found and orders of
# steps that it accepts, never what the hardware needs; where the finding leaves open which access should come first or
# which step is missing, it says so, and a finding without the field gets no text here.
#
# What the checker's fields mean: missing_proxy_bridge is reported whenever the two accesses use different proxies
# and no complete chain (completion, proxy fence, synchronization) orders them, whatever part of it exists; the other
# failures are for one proxy. `prior` is only the access the checker recorded first (for global memory not even that):
# an asynchronous access is recorded when it completes but carries the identity of its issue, so a copy that is
# `current` may have been issued long before `prior`. Which was issued first is known in one warp, from
# per_warp_sequence, and nowhere else (_race: first). async_lifetime_not_drained adds that the thread of `current` had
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
# wait_group waits only for closed groups: a window attention episode had the wait and no commit_group before it, read only
# "cp.async.wait_group or cp.async.wait_all", and spent 78,000 tokens on the idea that the checker cannot count groups.
RACE_DONE = {'cp.async': " (cp.async.wait_all, or cp.async.wait_group after the cp.async.commit_group that closes the copy's group)",
             'tcgen05.mma': ' (its tcgen05.commit signals an mbarrier)',
             'tcgen05.cp': ' (its tcgen05.commit signals an mbarrier)',
             'tcgen05.ld': ' (tcgen05.wait::ld)', 'tcgen05.st': ' (tcgen05.wait::st)',
             **dict.fromkeys(RACE_BULK, ' (the mbarrier it signals)')}
# A bulk copy from shared to global memory (s2g in its name) signals no mbarrier: it completes through a bulk group of the
# thread that issued it. PTX puts the implicit proxy fence after the completion, which wait_group.read does not wait for.
RACE_GROUP_DONE = ' (in the thread that issued it: cp.async.bulk.commit_group, then cp.async.bulk.wait_group)'
RACE_FENCE = '`fence.proxy.async.shared::cta`'
# Accesses of different proxies to shared memory: one order when one warp issued both, else both possible orders. The
# model's command keeps a next step of up to 1,280 characters whole, so every text with its additions stays below that.
RACE_BRIDGE = ('The checker found no order from {a} ({pa} memory proxy) to {b} ({pb} proxy), which the same warp issued '
               'later; it does not take a barrier or wait alone as one. An order it accepts{thread}: {order}. {missing}')
# issued_first: the checker saw a synchronization that puts the issue of `prior` before `current` (race_shadow.rs), so the order
# of two warps' accesses is known. What a plain store then still lacks is the fence; an asynchronous access can lack its completion too.
RACE_BRIDGE_SYNCED = ('{A} ({pa} memory proxy) was issued before {b} ({pb} proxy) by the ordering rules of the checker. '
                      'That order is not complete: the checker does not take a barrier or wait alone as one. An '
                      'order it accepts{thread}: {order}. {missing}')
RACE_STEP_OPEN = 'The finding does not say which step is missing.'
# A fence of another scope, or of a thread that did not store, does not count; the text must not deny that there is one.
RACE_STEP_FENCE = ('The checker found no proxy fence that covers this store (' + RACE_FENCE + ', executed by the thread that stored) '
                   'between the store and the step that puts the two in this order.')
RACE_BRIDGE_EITHER = ('The checker found no order between {w} ({pw} memory proxy) and {r} ({pr} proxy); a barrier, a '
                      'wait or a proxy fence alone may not be enough. {open} Orders it accepts{thread}: if the read needs this write, '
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
# The traced kernel has no commit_group at all (harness_check.note_groups): the only case that a finding proves.
RACE_NO_GROUP = (' The kernel has no cp.async.commit_group, so this copy is in no group, and cp.async.wait_group does not wait '
                 'for it.')
RACE_GLOBAL = ('No synchronization orders {a} and {b}. A barrier of one CTA orders only accesses of that CTA\'s threads; no '
               'barrier or mbarrier orders accesses of CTAs in different clusters.')
RACE_SAME = 'Two threads write overlapping bytes with the same statement, and nothing orders the writes.'
RACE_LANES = 'Different threads of one warp execute {a} and {b}, and nothing orders them.'
RACE_ACQUIRE = ('No synchronization orders the two accesses, at least one of which is atomic. A signal through memory orders '
                'them only with release semantics or a fence on the writing side and acquire semantics or a fence on the '
                'reading side; within one CTA, a barrier between them also does.')
RACE_FIRST = 'About the first finding: '
# What is missing in a few words, to stand before the two accesses in a line that may be cut.
# A missing bridge says nothing of whether the threads are synchronized: a gemv_decode kernel had the proxy fence and no
# barrier between the readers and the refill, and "no proxy bridge" named the step that was there.
RACE_MISSING = {'missing_proxy_bridge': 'no complete order found between the two accesses (see memory_proxies.md)',
                'async_lifetime_not_drained': 'the completion of an asynchronous access is not ordered with the other access',
                'missing_same_warp_lane_order': 'nothing orders two threads of one warp',
                'missing_inter_actor_sync': 'no synchronization orders the two accesses',
                'missing_release_acquire': 'no release/acquire pair orders the two accesses'}
RACE_LOOPS = (' First finding: {} (from 0, outermost first; Python loops are not counted; an asynchronous access: '
              'when issued).')


def _race(finding, kernel, operations, places, loops_known):
    """{failure, prior, current, first, synced, same, passes, no_line} of a race. Each side is an access: its kind, op, proxy, space,
    warp and sequence (one operation of the warp), None for what is not said. first: the sides in the order in which one
    warp issued them or synchronization of two warps puts them, or None. synced: the latter. same: one statement that two threads execute. passes: [(kind, iterations of the txl loops
    around it)] of the two sides, None when not known. no_line: the kinds of the sides that have no line."""
    details, message = _dict(finding.get('details')), str(finding.get('message') or '')
    failure = details.get('ordering_failure') or next((name for name, cause in RACE_CAUSE if cause.search(message)), None)
    bridge, kinds = _dict(details.get('proxy_bridge')), RACE_KINDS.search(message)
    cause = RACE_CAUSE[0][1].search(message)
    spaces, numbers, sides, sources, passes, no_line = RACE_SPACES.findall(message), RACE_PLACES.findall(message), {}, [], [], []
    for i, key in enumerate(('prior', 'current')):
        side = _dict(details.get(key))
        operation = _dict(side.get('operation'))
        source = _dict(operation.get('source'))
        name = str(source.get('op_name') or '').removeprefix('tirx.ptx.')
        number = [int(n) for n in numbers[i]] if len(numbers) == 2 else [None, None]
        kind = side.get('access_kind') or (kinds[i + 1] if kinds else None)
        op = next((op for prefix, op in RACE_OPS if name == prefix or name.startswith(prefix + '_')), None)
        frames = operation.get('loop_frames')
        frames = [_dict(frame).get('iteration_ordinal') for frame in frames] if isinstance(frames, list) else None
        sides[key] = {'kind': kind if kind in ('read', 'write') else 'access', 'op': op,
                      'grouped': op in RACE_BULK and 's2g' in name.split('_'), 'no_group': side.get('kernel_commits_groups') is False,
                      'proxy': bridge.get(f'{key}_proxy') or (cause[i + 1] if cause else None),
                      'space': side.get('space') or (spaces[i] if len(spaces) == 2 else None),
                      'warp': operation.get('global_warp_id', number[0]), 'seq': operation.get('per_warp_sequence', number[1])}
        sources.append((source.get('source_span'), op, frames))
        passes.append((side.get('access_kind'), frames))
        if places and operation and not (kernel.chain(source.get('source_span'))
                                         or operations.get((operation.get('kernel_index'), operation.get('source_op_id')))):
            no_line.append(sides[key]['kind'])
    prior, current = sides['prior'], sides['current']
    first = None  # two warps, or one operation
    if None not in (prior['warp'], prior['seq'], current['seq']) and prior['warp'] == current['warp'] and prior['seq'] != current['seq']:
        first = ['prior', 'current'] if prior['seq'] < current['seq'] else ['current', 'prior']
    synced = details.get('issued_first') == 'prior' and None not in (prior['warp'], current['warp']) and prior['warp'] != current['warp']
    if synced:
        first = ['prior', 'current']
    same = prior['seq'] is not None and prior['seq'] == current['seq'] and prior['kind'] == current['kind'] == 'write' and bool(
        prior['warp'] == current['warp'] or sources[0][0] and sources[0] == sources[1] and sources[0][2] is not None)
    known = loops_known and all(kind in ('read', 'write') and frames is not None for kind, frames in passes)
    return {'failure': failure, **sides, 'first': first, 'synced': synced, 'same': same,
            'passes': passes if known else None, 'no_line': no_line}


def _missing(record):
    """What is missing between a race's accesses, in a few words."""
    return RACE_MISSING.get(_dict(record['evidence'].get('race')).get('failure'))


def _loops(record):
    """RACE_LOOPS with the txl loop iterations of a race's two accesses (the checked program holds no Python loop: tracing
    ran it); '' when neither is in a txl loop or they are not known."""
    passes = _dict(record['evidence'].get('race')).get('passes')
    if not passes or not any(frames for _, frames in passes):
        return ''
    texts = []
    for kind, frames in passes:
        other = 'other ' if texts and texts[0].startswith(kind) else ''
        texts.append(f'{other}{kind} ' + (f'in txl loop iteration {"/".join(map(str, frames))}' if frames else 'in no txl loop'))
    return RACE_LOOPS.format(', '.join(texts))


def _race_bridge(first, second, name='name'):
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


def _order(record):
    """Which order a race shows missing and an order that works; None when it does not say."""
    facts = record['evidence'].get('race')
    if facts is None:
        return None
    failure, page = facts['failure'], None
    prior, current = sides = [{**facts[key], 'done': RACE_GROUP_DONE if facts[key]['grouped'] else RACE_DONE.get(facts[key]['op'], '')}
                              for key in ('prior', 'current')]
    for side in sides:
        side['short'] = f'the {side["kind"]}'
        side['name'] = side['short'] + (f' by {side["op"]}' if side['op'] else '')
    if prior['name'] == current['name']:
        prior['name'], current['name'] = f'one {prior["name"][4:]}', f'the other {current["name"][4:]}'
    capital = lambda side: side['name'][0].upper() + side['name'][1:]
    first = facts['first'] and [prior if key == 'prior' else current for key in facts['first']]
    shared = prior['space'] == current['space'] == 'shared'
    pending = [side for side in sides if side['op'] in RACE_DONE]
    if failure in RACE_MISSING and facts['same']:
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
                shape = RACE_BRIDGE_SYNCED if facts.get('synced') else RACE_BRIDGE
                missing = RACE_STEP_FENCE if facts.get('synced') and a['op'] == 'st' else RACE_STEP_OPEN
                text = shape.format(a=a['name'], A=capital(a), b=b['name'], pa=a['proxy'], pb=b['proxy'],
                                    thread='' if a['grouped'] else thread, order=_race_bridge(a, b),
                                    missing=missing) + (notes if a is generic else '')
            elif {prior['kind'], current['kind']} == {'read', 'write'}:
                write, read = (prior, current) if prior['kind'] == 'write' else (current, prior)
                copy = next((side for side in sides if side['op'] == 'cp.async'), None)
                text = RACE_BRIDGE_EITHER.format(
                    w=write['name'], r=read['name'], pw=write['proxy'], pr=read['proxy'], thread='' if grouped else thread,
                    open=RACE_OPEN_ASYNC.format(X=capital(copy)) if copy else RACE_OPEN,
                    order=(thread[2:] + ', ' if grouped else '') + _race_bridge(write, read, 'short'),
                    back=_race_bridge(read, write, 'short')) + (notes if write is generic and not copy else '')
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
    if any(side['no_group'] for side in pending):
        text += RACE_NO_GROUP
    return text + (RACE_PAGE.format(page) if page else '')


# ---- The record of a finding -----------------------------------------------------------------------
def finding_record(finding, kernel, operations=None, loops_known=False):
    """The facts of one finding of a report (see the top of this file). operations: operation_lines of the report;
    loops_known: loops_kept of the report."""
    operations = operations or {}
    message = str(finding.get('message') or '')
    places, anchor, tir = _find_places(finding, kernel, operations)
    record = {'kind': finding.get('kind'), 'places': places, 'anchor': anchor, 'tir': tir, 'evidence': {}, 'unknown': [],
              'guessed': [], 'raw': message}

    def note(topic, facts, guessed=True):
        if facts:
            record['evidence'][topic] = facts
            if guessed:
                record['guessed'].append(topic)

    def warp(index, number, op):
        chain = operations.get((index, op))
        return {'warp': number, 'place': kernel.place(chain) if chain else None}

    def barrier(byte, cta):
        return {'byte': int(byte), 'cta': int(cta), 'initialized': kernel.mbarriers.get(int(byte), [])}
    kind = str(finding.get('kind') or '')
    if not places:
        record['unknown'].append('line')
    if kind == 'data_race':
        note('race', _race(finding, kernel, operations, places, loops_known), 'ordering_failure' not in _dict(finding.get('details')))
        if record['evidence']['race']['passes'] is None:
            record['unknown'].append('loop iterations')
    elif kind == 'deadlock':
        note('deadlock', _deadlock(finding, warp, barrier))
        if all('awaited' in one and 'tests' not in one for one in record['evidence']['deadlock']['waits']):
            record['unknown'].append('blocked waits')
    elif kind == 'analysis_incomplete':
        note('limit', _limit(finding), guessed=False)
        note('unsupported', _unsupported(finding))
    elif kind == 'oob':
        note('late_allocation', late_allocation(kernel) if _past_shared_memory(finding) else None)
    else:
        note('barrier', _barrier(finding, warp, barrier))
    note('end_run', finding.get('end_run'), guessed=False)
    if finding.get('status') == 'incomplete' and kind not in ('analysis_incomplete', 'data_race'):
        note('unsupported', _unsupported(finding))
    if kind not in ('data_race', 'deadlock'):
        note('error', _error(finding, kernel, operations, places), guessed=False)
    late, named = LATE_ARRIVAL.search(message), BARRIER_PLACE.search(message)
    if late:
        note('late_arrive', {'barrier': barrier(late[1], late[2]), 'phase': int(late[3]), 'warp': int(late[4])})
    if named:
        note('barrier_named', barrier(*named.groups()))
    return record


ARRAY_ACCESSES = {'TensorLoad': 'load', 'TensorStore': 'store'}  # the node that an access written as x[i] is


def instruction(op_name):
    """The instruction that an operation's name in the report stands for: tcgen05.mma for tirx.ptx.tcgen05_mma_ss."""
    if not isinstance(op_name, str) or not op_name:
        return None
    name = op_name.removeprefix('tirx.').removeprefix('ptx.')
    return next((op for prefix, op in RACE_OPS if name == prefix or name.startswith(prefix + '_')), name)


def _error(finding, kernel, operations, places):
    """The parts of ERROR_PARTS and the reason that the checker recorded. recorded: whether it recorded the reason apart from
    its message, as an engine that stops does."""
    details, message = _dict(finding.get('details')), str(finding.get('message') or '')

    def operation(record):
        source, ids = _dict(record.get('source')) or record, (record.get('kernel_index'), record.get('source_op_id'))
        chain = kernel.chain(source.get('source_span')) or operations.get(ids, ())
        name = source.get('op_name') or ARRAY_ACCESSES.get(source.get('kind'))
        return {'operation': instruction(name), 'place': kernel.place(chain) if chain else None}
    # An uninitialized_read names its operation in the finding itself.
    own, subject = _dict(details.get('operation')) or details, _dict(details.get('subject'))
    # Of an unfinished analysis the reason is a name of the checker's.
    recorded = isinstance(details.get('reason'), str) and finding.get('status', 'error') == 'error'
    released, at = _dict(details.get('released_by')), operation(own)
    # An operation that only the message names by its id.
    at['place'] = at['place'] or next((place for place in places if place['role'] != 'release'), None)
    reason = (details['reason'] if recorded else ENGINE_ERROR_PREFIX.sub('', message, count=1)).strip()
    copies = OPEN_COPIES.search(reason)
    if copies:
        reason = OPEN_COPIES_SEEN.format(**copies.groupdict(), copies='copy' if copies['count'] == '1' else 'copies')
    return {**at, 'operand': subject.get('operand'), 'index': subject.get('index'),
            'cells': [cell for cell in subject.get('cells') or [] if isinstance(cell, dict)],
            'warp': _int(own.get('global_warp_id')), 'lane': _int(details.get('lane')), 'type': details.get('error_type'),
            'reason': reason,
            'released_by': operation(released) if released else None, 'recorded': recorded}


def _deadlock(finding, warp, barrier):
    """How many warps are blocked, and their different waits: the first warp of each, its barrier and what had arrived."""
    message, waits = str(finding.get('message') or ''), {}
    count, warps = DEADLOCK_COUNT.search(message), DEADLOCK_WARPS.search(message)
    details = _dict(finding.get('details'))
    groups = details.get('blocked_groups') if isinstance(details.get('blocked_groups'), list) else None
    blocked = groups if groups is not None else details.get('blocked_operations')
    if not isinstance(blocked, list):  # an executor's error, which lists the waits as text
        blocked = [{'warp_id': part.split(' ', 1)[0], 'description': part} for part in message.split('; warp ')[1:]]
    for item in map(_dict, blocked):
        polled = item.get('polled') if isinstance(item.get('polled'), list) else []
        facts = [_wait(one, warp, barrier) for one in map(_dict, polled or [item])]
        key = tuple(one.pop('key') for one in facts)
        if any(one.get('awaited', '') is None for one in facts):  # a text in no known form
            continue
        if groups is None and key in waits:  # the same wait in another warp or CTA is listed once
            continue
        latest = _dict(item.get('latest_operation'))
        waits[len(waits) if groups is not None else key] = {
            **facts[0], 'count': _int(item.get('warp_count')), **({'tests': facts} if polled else {}),
            **({'latest': warp(latest.get('kernel_index'), None, latest.get('source_op_id'))['place']} if latest else {})}
    total = _int(details.get('blocked_group_count')) if groups is not None else None
    return {'warps': int(count[1]) if count else len(warps[1].split(',')) if warps else None, 'waits': list(waits.values()),
            'groups': total, 'second_run': details.get('second_run') if isinstance(details.get('second_run'), str) else None}


def _wait(item, warp, barrier):
    """One blocked wait, or one test of a loop, by the checker's description of it; key: what makes it another wait."""
    described, operation = str(item.get('description') or ''), _dict(item.get('operation'))
    mbarrier, named, cluster = (form.search(described) for form in (MBARRIER_AWAITED, NAMED_AWAITED, CLUSTER_AWAITED))
    awaited = AWAITED.search(described)
    wait = warp(operation.get('kernel_index'), item.get('warp_id'), operation.get('source_op_id'))
    if mbarrier:
        numbers = mbarrier.group(1, 3, 4, 5, 6, 7)
        wait.update(barrier=barrier(mbarrier[1], mbarrier[2]), **dict(zip(('phase', 'arrived', 'expected', 'bytes', 'bytes_expected'),
                                                                          map(int, numbers[1:]))))
        if _int(item.get('barrier_generation')) is not None:
            wait['generation'] = item['barrier_generation']
    elif named:
        numbers = named.group(1, 3, 4)
        wait.update(named_barrier=int(named[1]), cta=int(named[2]), arrived=int(named[3]), expected=int(named[4]))
    elif cluster:
        arrived, missing = (len(part.split(',')) if part.strip() else 0 for part in cluster.group(2, 3))
        numbers = ('cluster', arrived, missing)
        wait.update(cluster=int(cluster[1]), arrived=arrived, expected=arrived + missing)
    else:
        name = item.get('awaited_operation') or (awaited[1] if awaited else None)
        numbers = (name,)
        wait.update(awaited=name, **({'part': True} if LANE_GROUP in described else {}))
    return {**wait, 'key': (operation.get('source_op_id'), *numbers)}


def _barrier(finding, warp, barrier):
    """What the checker saw at a barrier: the event (BARRIER_SEEN), its numbers, and the warps that took part, in order."""
    for event, (pattern, _) in BARRIER_SEEN.items():
        found = pattern.search(str(finding.get('message') or ''))
        if found is None:
            continue
        ids = MESSAGE_OPERATION.findall(finding['message'][found.start():])
        own = _dict(_dict(finding.get('details')).get('operation'))
        if not ids and own:
            ids = [(own.get('kernel_index'), own.get('global_warp_id'), own.get('source_op_id'))]
        # Each operation once: a wait's message repeats it.
        ids = list(dict.fromkeys(tuple(int(i) for i in one) for one in ids if None not in one))
        return {'event': event, 'barrier': barrier(*BARRIER_PLACE.search(found[0]).groups()), 'numbers': found.groupdict(),
                'warps': [warp(*one) for one in ids]}
    return None


def _limit(finding):
    """The checker's own limit that an analysis_incomplete finding ended at, 'wall_time: 5000 ms'."""
    details = _dict(finding.get('details'))
    if details.get('reason') != 'resource_limit' or not isinstance(details.get('resource'), str):
        return None
    limit = _dict(details.get('limit'))
    if _int(details['limit'] if 'limit' in details else None) is not None:
        return f"{details['resource']}: {details['limit']}"
    return details['resource'] + ('' if limit.get('value') is None else f": {limit['value']}" + (
        ' ms' if limit.get('kind') == 'milliseconds' else ''))


def _unsupported(finding):
    """The operation that the checker could not analyze, and why."""
    details = _dict(finding.get('details'))
    message, reason = str(finding.get('message') or details.get('message') or ''), details.get('reason')
    called = re.search(r'Call\(([A-Za-z_][\w.]*)\(', message)
    tail = re.search(r'\)->[^)]*\):\s*(.+)$', message)
    return {'operation': _dict(_dict(details.get('operation')).get('source')).get('op_name') or (called[1] if called else None),
            'reason': tail[1] if reason == 'native_frontend_unsupported' and tail else reason}


def _past_shared_memory(finding):
    """Whether a finding is an access that starts at or past the end of the kernel's shared memory."""
    found = re.search(r'pointer byte range \[(\d+), \d+\) exceeds (\d+) bytes', str(finding.get('message')))
    return bool(found and int(found[1]) >= int(found[2]) <= 1 << 18 and '\\"shared\\"' in json.dumps(finding.get('details')))


def late_allocation(kernel):
    """{allocation, commit}: the places of the first allocation from a txl.smem_pool() after its commit(), or None."""
    try:
        functions = [n for n in ast.walk(ast.parse(kernel.source)) if isinstance(n, ast.FunctionDef)]
    except (SyntaxError, ValueError):
        return None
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
                return {'allocation': kernel.place((n.lineno,)), 'commit': kernel.place((commits[pool],))}
    return None


# ---- Sentences about a barrier, an access or an error ----------------------------------------------
def _barrier_name(barrier, named, owner=None):
    """The barrier, the first time with the statements that initialize it; named: the bytes named so far."""
    sites, name = barrier['initialized'], BARRIER_NAME.format(barrier['byte'], owner or f'CTA {barrier["cta"]}')
    if not sites or barrier['byte'] in named:
        return name
    named.add(barrier['byte'])
    return f'{name} (initialized at {_initialized(sites)})'


def _initialized(sites):
    more = len(sites) - MBARRIER_SITES
    return ' and at '.join(sites[:MBARRIER_SITES]) + (f' and at {more} more place{"s" if more > 1 else ""}' if more > 0 else '')


def _warp(one):
    return ('a warp' if one['warp'] is None else f'warp {one["warp"]}') + (f' at {statement(one["place"])}' if one['place'] else '')


def _sentence(text, warps, record):
    """The text, with the finding's place after it where none of the warps it names has a line."""
    text = text[0].upper() + text[1:]
    return text if any(one['place'] for one in warps) else f'{text} Where: {_where(record)}.'


def _completed(wait):
    """Whether the counts of a blocked mbarrier wait are those of a completed phase; 0 expected arrivals say nothing."""
    return 0 < wait['expected'] == wait['arrived'] and wait['bytes'] == wait['bytes_expected']


def _now(one):
    """The phase an mbarrier is in, where the checker gives it."""
    return PHASE_NOW.format(number=one['generation'] + 1, value=one['generation'] % 2) if 'generation' in one else ''


def _recorded(group, unit, number):
    """Whose barrier it is and whose counts: those of the one warp, or for a group's warps, which can be of several CTAs,
    each its own, with the counts at the first warp's."""
    if group is None:
        return {'owner': f'{unit} {number}', 'recorded': 'recorded'}
    return {'owner': f'its {unit}', 'recorded': f'recorded for warp {group}, {unit} {number}'}


def _mbarrier_wait(one, named, last, has, group):
    facts = {k: v for k, v in one.items() if k != 'barrier'}
    whose = _recorded(group, 'CTA', one['barrier']['cta'])
    return (last if _completed(one) else has).format(barrier=_barrier_name(one['barrier'], named, whose['owner']), other=1 - one['phase'],
                                                     now=_now(one), recorded=whose['recorded'], **facts)


def _blocked(one, named):
    """'warp 1 at kernel.py:134 `...` waits at named barrier 0 ...'; a group of the checker starts with its count."""
    count = one['count']
    group = None if count in (None, 1) else one['warp']
    who = _warp(one) if group is None else GROUP_WARPS.format(count=count, warp=one['warp']) + (
        f' at {statement(one["place"])}' if one['place'] else '')
    if 'part' in one:
        return (LANES_HELD if one['awaited'] == LANES_JOIN else LANES_WAIT).format(who=who, awaited=one['awaited'])
    verb, be = (' waits', ' is') if group is None else (' each wait', ' are each')
    if 'tests' in one:
        return who + be + LOOP_POLLS.format(tests=' and'.join(
            _mbarrier_wait(test, named, LOOP_LAST, LOOP_BARRIER, group) if 'barrier' in test else OTHER_AWAITED.format(**test)
            for test in one['tests']))
    if one.get('awaited') == LOOP:
        latest = one.get('latest')
        return who + be + LOOP_REPEATS.format(last=LOOP_LATEST.format(
            it='it' if group is None else f'warp {group}', place=statement(latest)) if latest else LOOP_NO_LINE)
    if 'barrier' in one:
        return who + verb + _mbarrier_wait(one, named, MBARRIER_LAST, MBARRIER_HAS, group)
    if 'named_barrier' in one:
        return who + verb + NAMED_HAS.format(**one, **_recorded(group, 'CTA', one['cta']))
    if 'cluster' in one:
        return who + verb + CLUSTER_HAS.format(**one, **_recorded(group, 'cluster', one['cluster']))
    return who + verb + OTHER_AWAITED.format(**one)


def _deadlock_seen(record):
    again = (record['evidence']['deadlock']['second_run'] or '').partition('\n')[0][:SECOND_RUN_KEPT].rstrip('. ')
    return _deadlock_waits(record) + (SECOND_RUN.format(outcome=again) if again else '')


def _deadlock_waits(record):
    facts, named = record['evidence']['deadlock'], set()
    warps, groups = facts['warps'], facts['groups']
    seen = DEADLOCK_SEEN.format(warps=f'{warps} {"warp was" if warps == 1 else "warps were"}' if warps else 'the warps were')
    waits = [_blocked(one, named) for one in facts['waits'][:BLOCKED_WAITS_SHOWN if groups is None else BLOCKED_GROUPS_SHOWN]]
    if not waits:
        return f'{seen} Where: {_where(record)}.'
    listed = '. '.join([waits[0], *(w[0].upper() + w[1:] for w in waits[1:])])
    if groups is None:
        return f'{seen} For example, {listed}.'
    if groups > len(waits):
        more = groups - len(waits)
        listed += GROUPS_MORE.format(more=more, s='s' if more > 1 else '', are='are' if more > 1 else 'is')
    counts = [one['count'] or 0 for one in facts['waits'][:BLOCKED_GROUPS_SHOWN]]
    return seen + GROUPS_SEEN.format(all=GROUPS_ALL if sum(counts) == warps else GROUPS_SOME, groups=listed)


def _barrier_seen(record):
    facts = record['evidence'].get('barrier')
    if facts is None:  # a message in no known form
        return f'{REPORTED.format(message=clip(record["raw"], MESSAGE_KEPT))}. Where: {_where(record)}.'
    warps = facts['warps'] or [{'warp': None, 'place': None}]
    numbers = {k: BARRIER_USES.get(v, v) for k, v in facts['numbers'].items()}
    return _sentence(BARRIER_SEEN[facts['event']][1].format(
        barrier=_barrier_name(facts['barrier'], set()), op1=_warp(warps[0]), op2=_warp(warps[-1]), **numbers) + (
            OVERTAKEN_NEXT.format(h=numbers['h'], next=int(numbers['h']) + 1)
            if facts['event'] == 'wait overtaken' and int(numbers['h']) == int(numbers['g']) + 1 else ''), warps, record)


def _operation(facts):
    """'tcgen05.ld at line 312 (called from line 95)', without what is not known."""
    place = facts['place']
    line = place and f'line {place["line"]}' + (
        f' (called from {", ".join(f"line {line}" for line in place["called_from"])})' if place['called_from'] else '')
    return ' at '.join(filter(None, [facts['operation'], line]))


def _error_form(record, kept=MESSAGE_KEPT):
    """The error in the one form that every error has: tcgen05.ld at line 312, operand taddr, position warp 5, lane 3: reason."""
    facts = record['evidence']['error']
    ctas = len({cell.get('cta_in_cluster') for cell in facts['cells']}) > 1
    cells = ' and '.join(f'lane {cell["lane"]} column {cell["column"]} byte {cell["byte"]}'
                         + (f' of CTA {cell["cta_in_cluster"]}' if ctas else '') for cell in facts['cells'])
    position = ', '.join(filter(None, [
        None if facts['warp'] is None else f'warp {facts["warp"]}', None if facts['lane'] is None else f'lane {facts["lane"]}',
        None if facts['index'] is None else f'element {facts["index"]}', cells]))
    parts = ', '.join(filter(None, [_operation(facts), facts['operand'] and f'operand {facts["operand"]}',
                                    position and f'position {position}']))
    reason = clip(facts['reason'], kept)
    released = facts['released_by'] and _operation(facts['released_by'])
    return (f'{parts}: ' if parts else '') + reason + (RELEASED.format(operation=released) if released else '')


def stopped_at(finding, kernel):
    """The error that an ordinary simulation stopped at (NumSimExecutionError.finding) in the form of every error."""
    return _error_form(finding_record(finding, kernel), ENGINE_KEPT)


def _message(record):
    """A finding's message: in the form of every error where the checker stopped with it or read bytes that nothing wrote."""
    error = record['evidence'].get('error')
    own = error and (error['recorded'] or record['kind'] == 'uninitialized_read')
    return _error_form(record, len(record['raw']) + len(error['reason'])) if own else record['raw']


def equal_writes(finding):
    """Whether a finding is an open race (EQUAL_WRITES_STOP), which no unfinished analysis is."""
    return finding.get('kind') == 'data_race' and finding.get('status') == 'incomplete'


def _equal_writes_seen(record):
    return EQUAL_WRITES_SEEN.format(where=_where(record))


def _end_seen(record):
    end = record['evidence']['end_run']
    return END_SEEN.format(values=end['values'], error=_error_seen(record), why=END_WHY[end['why']].format(own=end['own']))


def _error_seen(record):
    late, barrier = record['evidence'].get('late_arrive'), record['evidence'].get('barrier_named')
    if late:
        seen = LATE_ARRIVAL_SEEN.format(warp=late['warp'], phase=late['phase'], barrier=_barrier_name(late['barrier'], set()))
    else:
        seen = REPORTED.format(message=_error_form(record)) + '.' + (f' It names {_barrier_name(barrier, set())}.' if barrier else '')
        if record['places']:
            return seen
    return seen if barrier and barrier['initialized'] else f'{seen} Where: {_where(record)}.'


def _cause(record):
    """A cause that the checker's own message does not say; None without one."""
    evidence = record['evidence']
    barrier, late = evidence.get('barrier_named'), evidence.get('late_allocation')
    if 'limit' in evidence:
        looped = 'error' in evidence and evidence['error']['place']
        return (_error_form(record) + '. ' if looped else LIMIT_REACHED.format(limit=evidence['limit'])) + NO_EVIDENCE
    if late:
        return AFTER_COMMIT.format(alloc=late['allocation']['line'], code=late['allocation']['code'][:120],
                                   commit=late['commit']['line'], commit_code=late['commit']['code'][:80])
    if barrier and record['kind'] in INITIALIZED_AGAIN and barrier['initialized']:
        return INITIALIZED_AT.format(byte=barrier['byte'], sites=_initialized(barrier['initialized']))
    return None


# ---- The record of a check, and of a candidate -----------------------------------------------------
OUTCOMES = ('passed', 'failed', 'no verdict', 'unfinished')
NO_VERDICT_KINDS = ('checker_unsupported', 'checker_execution')


def outcome(result):
    """How a check ended, one of OUTCOMES: 'no verdict' when the checker stopped without deciding, 'unfinished' when it was
    killed or still runs."""
    if result.get('status') == 'unfinished':
        return 'unfinished'
    kind = result.get('failure_kind')
    return 'passed' if kind is None and result.get('status', 'passed') == 'passed' else (
        'no verdict' if kind in NO_VERDICT_KINDS else 'failed')


def likely_class(finding):
    """harness_check.finding_class for a stopped check, for a reader that does not have it (evaluate): a guess from the kind
    and level. Test: test_check_record compares the two on every kind."""
    kind, status = str(finding.get('kind')), finding.get('status', 'error')
    if status == 'incomplete' or kind == 'engine_error':
        return 'unfinished'
    return 'unproven' if status != 'error' or UMBRELLA.fullmatch(kind) else 'unfinished'


def loops_kept(report):
    """Whether the checker ran the kernel's own loops (analysis_normalization), so that their iterations are the kernel's."""
    changed = _dict(report).get('analysis_normalization')
    return (isinstance(changed, dict) and changed.get('verified_refolded_loops') == 0
            and changed.get('vectorized_loops_scalarized') == 0)


def check_record(result, kernel, classify=likely_class):
    """{tool, outcome, kind, engine, stop, finding}: engine is the record of the engine error that a check without a
    verdict stopped at, in its report or before it had one; stop says what else kept it from one (deadlock, barrier, limit, equal_writes, buffer_end, or
    error: an error that proves nothing) and finding is that finding's record. classify gives a finding's class (harness_check.finding_class)."""
    report = _dict(result.get('report'))
    findings = [f for f in report.get('findings') or [] if isinstance(f, dict)]
    record = {'tool': result.get('tool') or 'check', 'outcome': outcome(result), 'kind': result.get('failure_kind'),
              'engine': None, 'stop': None, 'finding': None}
    if record['outcome'] == 'no verdict' and not findings and isinstance(result.get('error_finding'), dict):
        # An error that ended the check without a report, such as a TensorMap larger than its buffer (harness_check.failure).
        found = finding_record(result['error_finding'], kernel)
        return {**record, 'engine': found if 'error' in found['evidence'] else None}
    if record['outcome'] != 'no verdict' or not findings:
        return record
    operations = operation_lines(findings, kernel)
    stopped = [f for f in findings if classify(f) in ('unfinished', 'unclassified') and isinstance(f.get('message'), str)]
    engine = next((f for f in stopped if f.get('kind') == 'engine_error'), None)
    record['engine'] = finding_record(engine, kernel, operations) if engine else None
    if record['kind'] == 'checker_unsupported':
        found = finding_record(findings[0], kernel, operations)
        if equal_writes(findings[0]):
            return {**record, 'finding': found, 'stop': 'equal_writes'}
        if 'end_run' in found['evidence']:  # its error is the run's at the buffers' end, not one this check stopped at
            return {**record, 'engine': None, 'finding': found, 'stop': 'buffer_end'}
        return {**record, 'finding': found, 'stop': 'limit' if 'limit' in found['evidence'] else None}
    first, kind = (stopped[0], str(stopped[0].get('kind'))) if stopped else (None, '')
    if first is None:
        # A dropped finding may be the error that stopped the check, or one that proves a defect.
        cut = report.get('findings_truncated') or (report.get('findings_total') or 0) > len(findings)
        if report.get('verdict') != 'error' or cut or any(classify(f) != 'unproven' for f in findings):
            return record
        first = next((f for f in findings if f.get('status', 'error') == 'error' and isinstance(f.get('message'), str)), None)
        return record if first is None else {**record, 'stop': 'error', 'finding': finding_record(first, kernel, operations)}
    found = finding_record(first, kernel, operations)
    stop = ('error' if kind == 'oob' else 'deadlock' if kind == 'deadlock' else
            'barrier' if BARRIER_KIND.fullmatch(kind) and kind not in BARRIER_LIMITS else None)
    return {**record, 'stop': stop, 'finding': found if stop else None}


def candidate_record(report, credit):
    """{outcome, scored, unscored_pass} of an evaluated candidate. credit: performance_reward.failure_credit of its report,
    -1 for a proven failure. unscored_pass: the GPU report of a candidate that passed the GPU tests while the CPU checks
    reached no verdict on it (checked_evaluator's gpu_unchecked_pass): it is not scored."""
    passed = bool(report.get('correct') and report.get('eligible', True))
    gpu = report.get('gpu_unchecked_pass')
    return {'outcome': 'passed' if passed else 'failed' if credit == -1 else 'no verdict', 'scored': passed or credit == -1,
            'unscored_pass': gpu if isinstance(gpu, dict) and not report.get('correct') else None}


# ---- The one function that writes text -------------------------------------------------------------
def _stop(record):
    """Why a check gave no verdict, from its record; None when there is nothing to add to that."""
    if record['stop'] is None:
        return None
    shape, seen, undecided = STOPS[record['stop']]
    if record['stop'] == 'limit':
        return _cause(record['finding'])
    if record['stop'] == 'deadlock' and record['finding']['evidence']['deadlock']['second_run']:
        undecided = SECOND_RUN_UNDECIDED
    return shape.format(tool=record['tool'], seen=seen(record['finding']), undecided=undecided)


def _stop_reason(record):
    """What the checker saw, for a reason: scripts often print only that, and "(see next_step)" told them nothing."""
    seen = STOPS[record['stop']][1] if record['stop'] else None
    return seen and 'no verdict: ' + seen(record['finding'])


def _engine(record):
    found = record['engine']
    return found and ENGINE_STOP.format(tool=record['tool'], error=_error_form(found, ENGINE_KEPT))


STOPS = {'deadlock': (DEADLOCK_STOP, _deadlock_seen, DEADLOCK_UNDECIDED), 'barrier': (BARRIER_STOP, _barrier_seen, UNDECIDED),
         'error': (ERROR_STOP, _error_seen, ''),
         'equal_writes': (EQUAL_WRITES_STOP, _equal_writes_seen, ''), 'buffer_end': (END_STOP, _end_seen, ''),
         'limit': ('', None, '')}
TEXTS = {'where': _where, 'message': _message, 'cause': _cause, 'order': _order, 'missing': _missing, 'loops': _loops,
         'deadlock': _deadlock_seen,  # these are of a finding, the next of a check
         'stop': _stop, 'stop_reason': _stop_reason, 'stop_note': lambda record: NOTES.get(record['stop']),
         'engine': _engine}


def say(record, part):
    """The text of one part (TEXTS) of a record, or None when the record has no fact for it."""
    return TEXTS[part](record)


def order_step(records):
    """The order that the first race of these shown findings misses, marked as the first's when another misses another."""
    order = say(records[0], 'order') if records else None
    if order and any(say(record, 'order') != order for record in records[1:]):
        order = RACE_FIRST + order[0].lower() + order[1:]
    return order and order + say(records[0], 'loops')
