"""How CPU-gate findings are shown to the model ("finding_feedback" in TIRX_RL_CONFIG; off by default).

Presentation only: the verdict, the failure_kind, the grade and the credit of a report never depend on
it, and training and the logs keep the full report. Each part can be switched on alone:

  severity     the check shown is the one with the most severe verdict (error before review), and its
               findings are listed most severe first;
  where        each finding leads with the kernel.py lines (and their source text) of its accesses,
               taken from the whole finding before anything is clipped, instead of internal ids, and
               the op when it runs inside a DSL library call made at that line; an operation with no
               kernel.py line is named by its TIR text; a deadlock lists its blocked waits with the
               barrier's state (blocked_waits); a long message is cut before its cause clause;
  group        near-duplicate findings are grouped (kind, memory, source lines or buffer) with a count,
               at most GROUPS_SHOWN groups, under a plain statement that they block the evaluation;
  next_step    the next_step names what to repair for the shown finding's kind (NEXT_STEPS_BY_KIND);
  report_file  the full report of each check with findings is written into the sandbox
               (REPORT_FILE) and the result and its next_step point at it.

Nothing here explains how the checks work; it describes the kernel's defect and where it is.
"""
import ast
import json
import re

PARTS = ('severity', 'where', 'group', 'next_step', 'report_file')


def unscored_pass(report):
    """The GPU report of a candidate that passed the GPU tests but is not scored, because the CPU checks reached no
    verdict on it (checked_evaluator's gpu_unchecked_pass); else None. evaluate, its best, the budget warning and the
    record of a compaction all ask this, so that they say the same about one candidate."""
    gpu = report.get('gpu_unchecked_pass')
    return gpu if isinstance(gpu, dict) and not report.get('correct') else None


UNSCORED_PASSES = '{which} passed the GPU tests, but the CPU checks reached no verdict on {it}'
SAME_BYTES_FAILED = ' (the same bytes failed as candidate {candidate})'


def unscored_passes(candidates):
    """UNSCORED_PASSES for the candidates of an episode (tirx_candidates) that are an unscored_pass, or None."""
    from .performance_reward import failure_credit
    failed = {c.get('sha256'): c.get('id') for c in candidates or [] if failure_credit(c.get('report') or {}) == -1}
    ids = [str(c.get('id')) + (SAME_BYTES_FAILED.format(candidate=failed[c.get('sha256')]) if c.get('sha256') in failed else '')
           for c in candidates or [] if unscored_pass(c.get('report') or {})]
    if not ids:
        return None
    which = f'candidate {ids[0]}' if len(ids) == 1 else f'candidates {", ".join(ids[:-1])} and {ids[-1]}'
    return UNSCORED_PASSES.format(which=which, it='it' if len(ids) == 1 else 'them')


def finding_feedback_setting(config):
    """The parts of finding_feedback an RL config turns on: frozenset() when absent or false, every
    part for true, else the listed parts."""
    value = config.get('finding_feedback', False)
    if value is False or value is None:
        return frozenset()
    if value is True:
        return frozenset(PARTS)
    if isinstance(value, (list, tuple)) and value and all(isinstance(part, str) for part in value):
        unknown = sorted(set(value) - set(PARTS))
        if not unknown:
            return frozenset(value)
    raise ValueError(f'finding_feedback must be false, true or a list of {list(PARTS)}, not {value!r}')


# Severity of a check's verdict and of a finding's status: lower is more severe.
SEVERITY = {'error': 0, 'review': 1}


def _severity(value):
    return SEVERITY.get(value, 2)


def blocking_check(report, severity=False):
    """(tool, item) of the CPU check that ended this evaluation, else (None, {}): the first check that
    is not clean and has the report's failure_kind. With severity, the one among those whose verdict
    is the most severe (error before review); ties keep the report's order."""
    blocked = [(tool, item) for tool, item in (report.get('cpu_checks') or {}).items()
               if isinstance(item, dict) and (item.get('report') or {}).get('verdict') != 'clean'
               and not (item.get('failure_kind') is None and item.get('status') == 'passed')]
    matching = [(tool, item) for tool, item in blocked if item.get('failure_kind') == report.get('failure_kind')]
    if severity and matching:
        return min(matching, key=lambda pair: _severity((pair[1].get('report') or {}).get('verdict')))
    return matching[0] if matching else (blocked[0] if blocked else (None, {}))


def proven_findings(check):
    """(the findings of a CPU check to show, their count as text): the ones the gate marked proven
    (harness_check.diagnostic), when it marked any, else all of them. The count is the gate's count of
    proven findings (proven_findings_total), else the number listed: "at least" that number when the
    gate's bounded list was cut; unmarked findings are counted by the report's findings_total."""
    report = (check or {}).get('report') or {}
    findings = [f for f in report.get('findings') or [] if isinstance(f, dict)]
    proven = [f for f in findings if f.get('proven') is True]
    if not proven:
        return findings, _count(report.get('findings_total') or len(findings), 'finding')
    total = (check or {}).get('proven_findings_total')
    if isinstance(total, int) and total >= len(proven):
        return proven, _count(total, 'finding')
    cut = bool(report.get('findings_truncated')) or (
        isinstance(report.get('findings_total'), int) and report['findings_total'] > len(findings))
    return proven, ('at least ' if cut else '') + _count(len(proven), 'finding')


def ordered_findings(findings, severity=False):
    """The findings, most severe status first with severity (stable), else as reported."""
    findings = [f for f in findings or [] if isinstance(f, dict)]
    return sorted(findings, key=lambda f: _severity(f.get('status'))) if severity else findings


# ---------------------------------------------------------------------------------------------
# Where: the kernel.py sites of a finding.
#
# An operation records its source as {op_name, source_text, source_span}; the span is one 'span'
# {source_name, line, ...} or a 'sequential' list of them, the call chain from the outer call down to
# the statement itself. An access names its kind (prior/current access_kind); an alias read names its
# reader_operation and writer_operation; a deadlock lists blocked_operations; a finding the checker
# could only attribute to the kernel or its launch has a source_anchor with that scope.

KERNEL_NAME = re.compile(r'(?:^|/)kernel\.py$')
# A key whose operation has this role in the finding.
KEY_ROLES = {'reader_operation': 'read', 'writer_operation': 'write', 'blocked_operations': 'wait'}
ANCHOR_ROLES = {'kernel': 'in the kernel at', 'launch': 'launch at'}
# The access kind a failed warp's message names (kind:load / kind:store).
MESSAGE_ROLE = re.compile(r'\bkind:(load|store)\b')


def _span_lines(span):
    """The kernel.py lines of a source span, outermost call first."""
    if not isinstance(span, dict):
        return []
    if span.get('kind') == 'sequential':
        return [line for part in span.get('spans') or [] for line in _span_lines(part)]
    line = span.get('line')
    if KERNEL_NAME.search(str(span.get('source_name', ''))) and isinstance(line, int) and line > 0:
        return [line]
    return []


def _ends_outside_kernel(span):
    """Whether the innermost part of a source span is outside kernel.py (a DSL library frame)."""
    if isinstance(span, dict) and span.get('kind') == 'sequential':
        parts = [part for part in span.get('spans') or [] if isinstance(part, dict)]
        return bool(parts) and _ends_outside_kernel(parts[-1])
    return isinstance(span, dict) and bool(span.get('source_name')) and not KERNEL_NAME.search(str(span['source_name']))


def kernel_sites(details, role=None):
    """[(role, line, callers, anchored, op)] of every kernel.py site in a finding's details, in order:
    the statement's line, the lines it is called from (outermost first), whether it is only an anchor
    (the kernel or its launch) rather than the operation itself, and the operation's name when the
    operation itself runs inside a DSL library call made at that line (else None). The role is the
    nearest enclosing record's access kind (read, write, wait, ...), else None."""
    sites = []
    if isinstance(details, dict):
        if isinstance(details.get('access_kind'), str):
            role = details['access_kind']
        lines = _span_lines(details.get('source_span'))
        if lines:
            scope = details.get('scope')
            anchored = scope in ANCHOR_ROLES
            op = (details['op_name'] if isinstance(details.get('op_name'), str)
                  and _ends_outside_kernel(details.get('source_span')) else None)
            sites.append((ANCHOR_ROLES[scope] if anchored else role, lines[-1], tuple(lines[:-1]), anchored, op))
        for key, value in details.items():
            if key != 'source_span':
                sites.extend(kernel_sites(value, KEY_ROLES.get(key, role)))
    elif isinstance(details, list):
        for value in details:
            sites.extend(kernel_sites(value, role))
    return sites


def finding_sites(finding):
    """kernel_sites of a finding, one per line (the first with a role wins), the default role taken
    from the finding's message (a failed load or store) or its effect."""
    details = finding.get('details') or {}
    named = MESSAGE_ROLE.search(str(finding.get('message', '')))
    default = ({'load': 'read', 'store': 'write'}[named[1]] if named
               else details.get('effect') if isinstance(details.get('effect'), str) else None)
    merged = {}
    for role, line, callers, anchored, op in kernel_sites(details):
        role = role or default
        if line not in merged or (merged[line][0] is None and role):
            merged[line] = (role, line, callers, anchored, op)
    return list(merged.values())


def source_text(source, line):
    """Line `line` of the kernel source, stripped, or None."""
    if not source:
        return None
    lines = source.splitlines()
    return lines[line - 1].strip() if 0 < line <= len(lines) and lines[line - 1].strip() else None


def _op_name(op):
    """A TIRx op name as the kernel author knows it (tirx.cuda.mbarrier_wait -> cuda.mbarrier_wait)."""
    return str(op).removeprefix('tirx.')


def _site(role, line, callers, source, op=None):
    text = source_text(source, line)
    part = (f'{role} at ' if role and not role.endswith(' at') else f'{role} ' if role else '') + f'kernel.py:{line}'
    if text:
        part += f' `{_clip(text, 120)}`'
    if op:
        part += f' [{_op_name(op)}]'
    if callers:
        part += ' (called from ' + ', '.join(f'kernel.py:{c}' for c in callers) + ')'
    return part


# An operation a finding records without a span, or names only by id in its message
# (kernel:<k>/.../source:op:<id>), is the operation with that kernel index and id that another finding of
# the same report records with a span: the ids of one report belong to one run of the checker, and are
# per kernel, so an operation whose kernel index is not known is not looked up. harness_check.py gives
# the model's own check the same.
OPERATION_REF = re.compile(r'kernel:(\d+)/warp:\d+/seq:\d+/source:op:(\d+)')
NO_LINE = 'no kernel.py line recorded for the operation'
ANCHORED = '; the finding is attributed to the {what} ({site}), not to one statement'
ANCHOR_WHAT = {'kernel': 'whole kernel', 'launch': 'launch'}
TIR_FORM = '; its TIR form: `{text}`'


def _int(value):
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _records(node, kernel=None, role=None):
    """(kernel index, role, dict) of every dict in node: the kernel index from the nearest record naming
    one, the role (read, write, wait, ...) from the nearest access kind or key, as kernel_sites."""
    if isinstance(node, dict):
        kernel = _int(node.get('kernel_index')) if _int(node.get('kernel_index')) is not None else kernel
        if isinstance(node.get('access_kind'), str):
            role = node['access_kind']
        yield kernel, role, node
        for key, value in node.items():
            yield from _records(value, kernel, KEY_ROLES.get(key, role))
    elif isinstance(node, list):
        for value in node:
            yield from _records(value, kernel, role)


def operation_lines(findings):
    """{(kernel index, source_op_id): its kernel.py lines, outermost call first} of every operation the
    findings record with a span (the last line is the statement itself)."""
    lines = {}
    for finding in findings or []:
        if isinstance(finding, dict):
            for kernel, _, record in _records(finding.get('details')):
                spans = _span_lines(record.get('source_span'))
                op = _int(record.get('source_op_id'))
                if spans and 'scope' not in record and op is not None and kernel is not None:
                    lines.setdefault((kernel, op), tuple(spans))
    return lines


def _operation_ids(finding):
    """[((kernel index, source_op_id), role)] of the operations a finding records without a kernel.py line,
    each with its record's role, then of those its message names (no role)."""
    ids = [((kernel, record['source_op_id']), role) for kernel, role, record in _records(finding.get('details'))
           if _int(record.get('source_op_id')) is not None and kernel is not None and 'scope' not in record
           and not _span_lines(record.get('source_span'))]
    return ids + [((int(k), int(op)), None) for k, op in OPERATION_REF.findall(str(finding.get('message') or ''))]


def where(finding, source=None, limit=3, operations=None):
    """The kernel.py sites of a finding as one line, e.g. 'write at kernel.py:104 `A[i] = x` / read at
    kernel.py:192 `y = A[j]`'; None when the finding names no kernel.py line. Without the line of any
    operation, the lines operations ({(kernel, source_op_id): lines}, operation_lines of its report) gives
    the operations it names by id (each with its record's role, else the message's access), else the
    kernel or launch it is attributed to (ANCHORED)."""
    sites = finding_sites(finding)
    if not any(not anchored for _, _, _, anchored, _ in sites):
        named = MESSAGE_ROLE.search(str(finding.get('message', '')))
        default = {'load': 'read', 'store': 'write'}[named[1]] if named else None
        found = {}
        for key, role in _operation_ids(finding):
            chain = (operations or {}).get(key)
            if chain and (chain[-1] not in found or (found[chain[-1]][0] is None and role)):
                found[chain[-1]] = (role, chain[:-1])
        if found:
            sites = [(role or default, line, callers, False, None) for line, (role, callers) in found.items()]
        elif sites:
            scope = next((s for s, r in ANCHOR_ROLES.items() if r == sites[0][0]), 'kernel')
            unlocated = unlocated_operation(finding)
            return (NO_LINE + (TIR_FORM.format(**unlocated) if unlocated else '')
                    + ANCHORED.format(what=ANCHOR_WHAT[scope], site=_site(None, sites[0][1], (), source)))
    parts = [_site(role, line, callers, source, op) for role, line, callers, _, op in sites[:limit]]
    if len(sites) > limit:
        parts.append(f'{len(sites) - limit} more lines')
    return ' / '.join(parts) or None


# An operation the checker recorded without any kernel.py line (an element access of a tensor the
# trace unrolled, say) still has its TIR text; this names it instead of saying nothing.
UNLOCATED = '`{text}` ({what} in TIR form; the checker recorded no kernel.py line for it)'
UNLOCATED_KINDS = {'TensorLoad': 'an element read', 'TensorStore': 'an element write'}


def unlocated_operation(finding):
    """{'text', 'what'} of the first operation in a finding that has TIR source text and no kernel.py
    line, when the finding names no kernel.py line of an operation at all; else None."""
    if any(not site[3] for site in finding_sites(finding)):
        return None

    def first(node):
        if isinstance(node, dict):
            if (isinstance(node.get('source_text'), str) and node['source_text'].strip()
                    and 'scope' not in node and not _span_lines(node.get('source_span'))):
                op = node.get('op_name')
                what = UNLOCATED_KINDS.get(node.get('kind')) or (
                    f'a call of {_op_name(op)}' if isinstance(op, str) else 'an operation')
                return {'text': _clip(' '.join(node['source_text'].split()), 160), 'what': what}
            node = list(node.values())
        if isinstance(node, list):
            for value in node:
                found = first(value)
                if found:
                    return found
        return None
    return first(finding.get('details') or {})


def location(finding, source=None, operations=None):
    """Where a finding is, as where() says, else its operation's TIR text (UNLOCATED), else NO_LINE."""
    site = where(finding, source, operations=operations)
    if site:
        return site
    unlocated = unlocated_operation(finding)
    return UNLOCATED.format(**unlocated) if unlocated else NO_LINE


# A deadlock's blocked waits as the checker describes them: an mbarrier wait names the barrier, the
# phase it waits for, its arrivals and transaction bytes so far; a named-barrier sync the threads that
# arrived. The CTA is left out of the text so that the same wait in many CTAs is listed once.
BLOCKED_MBARRIER = re.compile(r'awaits mbarrier\.try_wait key mbarrier\[allocation#\d+\+(\d+)\]\[op=\d+\]@cta\[(\d+)\]'
                              r'\S* phase (\d+);.*?arrival_count=(\d+)/(\d+), transactions=(\d+)/(\d+)')
BLOCKED_NAMED = re.compile(r'awaits bar\.sync key named_barrier\[(\d+)\]\[op=\d+\]@cta\[(\d+)\]\S*; '
                           r'.*?arrival_count=(\d+)/(\d+)')
MBARRIER_WAIT = ('mbarrier at byte {offset} waits for phase {phase}: {arrived}/{expected} arrivals, '
                 '{tx}/{tx_expected} transaction bytes')
NAMED_WAIT = 'named barrier {barrier}: {arrived}/{expected} threads arrived'
BLOCKED_HERE = '; {warps} of the {listed} blocked warps listed wait here, in CTA {cta}{more}'
MORE_CTAS = ' and {count} more'
BLOCKED_SHOWN = 4


def blocked_state(description):
    """(the barrier state a deadlock's blocked operation records, in plain words, and its CTA); None
    when it is not an mbarrier wait or a named-barrier sync."""
    text = str(description or '')
    found = BLOCKED_MBARRIER.search(text)
    if found:
        offset, cta, phase, arrived, expected, tx, tx_expected = found.groups()
        return MBARRIER_WAIT.format(offset=offset, phase=phase, arrived=arrived, expected=expected,
                                    tx=tx, tx_expected=tx_expected), cta
    found = BLOCKED_NAMED.search(text)
    if found:
        barrier, cta, arrived, expected = found.groups()
        return NAMED_WAIT.format(barrier=barrier, arrived=arrived, expected=expected), cta
    return None


def blocked_waits(finding, source=None, limit=BLOCKED_SHOWN):
    """A deadlock's blocked waits, one text per distinct (kernel.py site, barrier state) among the
    blocked operations the report retained: the wait's site, the barrier state, how many of those warps
    wait there and in which CTAs. [] when the finding records none the checker described."""
    blocked = (finding.get('details') or {}).get('blocked_operations')
    order, warps, ctas = [], {}, {}
    for item in blocked if isinstance(blocked, list) else []:
        described = blocked_state(item.get('description')) if isinstance(item, dict) else None
        if described is None:
            continue
        state, cta = described
        sites = [(line, callers, op) for _, line, callers, anchored, op in kernel_sites(item) if not anchored]
        key = (_site(None, sites[0][0], sites[0][1], source, sites[0][2]) if sites else None, state)
        if key not in warps:
            order.append(key)
            warps[key], ctas[key] = 0, []
        warps[key] += 1
        if cta not in ctas[key]:
            ctas[key].append(cta)
    shown, listed = [], sum(warps.values())
    for key in order[:limit]:
        site, state = key
        more = MORE_CTAS.format(count=len(ctas[key]) - 1) if len(ctas[key]) > 1 else ''
        shown.append((f'{site}: ' if site else '') + state + BLOCKED_HERE.format(
            warps=warps[key], listed=listed, cta=ctas[key][0], more=more))
    return shown


# ---------------------------------------------------------------------------------------------
# Plain messages: the checker's message without its internal ids.

OPERATION_ID = r'kernel:\d+/warp:(\d+)/seq:\d+/source:op:\d+/loops:\[[^\]]*\]'
INTERNAL_IDS = [
    (re.compile(r'warp (\d+) failed: ' + OPERATION_ID + r' kind:(\w+) active_mask:0x[0-9a-fA-F]+: '),
     lambda m: f'warp {m[1]} {m[3]} failed: '),
    (re.compile(OPERATION_ID + r'(?:/lane:(\d+))?'), lambda m: f'warp {m[1]}' + (f' lane {m[2]}' if m[2] else '')),
    (re.compile(r'allocation#\d+:\[(\d+), (\d+)\)'), lambda m: f'bytes [{m[1]}, {m[2]})'),
    (re.compile(r'PhysicalBarrierId \{ allocation_id: \d+, byte_offset: (\d+), target_global_cta_id: (\d+) \}'),
     lambda m: f'at byte {m[1]} of CTA {m[2]}'),
    (re.compile(r'allocation#(\d+)'), lambda m: f'allocation {m[1]}'),
    (re.compile(r'executor deadlock after \d+ polls'), lambda m: 'deadlock'),
    (re.compile(r'; structured details are retained as a bounded summary'), lambda m: ''),
    (re.compile(r'\s*\[op=\d+\]'), lambda m: ''),
    (re.compile(r'source:op:\d+'), lambda m: 'an operation'),
    (re.compile(r'op#\d+:'), lambda m: ''),
]


def plain(message):
    """A finding's message with the checker's internal operation, allocation and barrier ids replaced."""
    text = str(message or '')
    for pattern, replace in INTERNAL_IDS:
        text = pattern.sub(replace, text)
    return text


def _clip(text, limit):
    text = str(text).strip()
    return text if len(text) <= limit else text[:limit - 30].rstrip() + f' [... {len(text) - limit + 30} chars cut]'


# A finding message ends with its cause ("...; memory ordering failure: no generic->async proxy bridge
# ..."); a message too long to show whole is cut in the middle so that clause stays.
CAUSE = re.compile(r'; ([a-z ]*(?:ordering|synchronization) failure: .*)$')


def clip_message(text, limit):
    """A finding's message within limit characters, keeping its trailing cause clause whole."""
    text = str(text).strip()
    cause = CAUSE.search(text)
    if len(text) <= limit or not cause or len(cause[1]) > limit // 2:
        return _clip(text, limit)
    head = text[:cause.start()]
    cut = len(head) - (limit - len(cause[1]) - 40)
    return head[:len(head) - cut].rstrip() + f' [... {cut} chars cut]; ' + cause[1]


# ---------------------------------------------------------------------------------------------
# Groups.

GROUPS_SHOWN = 3


def _find(node, key):
    """The first string value of key anywhere in node."""
    if isinstance(node, dict):
        if isinstance(node.get(key), str):
            return node[key]
        node = list(node.values())
    if isinstance(node, list):
        for value in node:
            found = _find(value, key)
            if found:
                return found
    return None


def buffer_of(finding):
    """The memory a finding is about (its allocation), or None."""
    details = finding.get('details') or {}
    for key in ('allocation', 'allocation_id'):
        if isinstance(details.get(key), int):
            return f'allocation {details[key]}'
    found = re.search(r'allocation#(\d+)', str(finding.get('message', '')))
    return f'allocation {found[1]}' if found else None


def memory_of(finding):
    return _find(finding.get('details'), 'space')


def group_key(finding):
    """(kind, memory space, the kernel.py lines of its operations, else its buffer)."""
    lines = tuple(sorted(line for _, line, _, anchored, _ in finding_sites(finding) if not anchored))
    unlocated = None if lines else unlocated_operation(finding)
    return (finding.get('kind'), memory_of(finding), lines or (unlocated or {}).get('text') or buffer_of(finding))


def groups(findings):
    """[(representative, count)] of findings grouped by group_key: the most severe status first, then
    the largest group, then first seen."""
    order, counts = {}, {}
    for finding in findings:
        key = group_key(finding)
        if key not in order:
            order[key] = finding
            counts[key] = 0
        counts[key] += 1
    grouped = [(order[key], counts[key]) for key in order]
    return sorted(grouped, key=lambda pair: (_severity(pair[0].get('status')), -pair[1]))


# ---------------------------------------------------------------------------------------------
# A CPU check that stopped at an operation of the kernel.
#
# An engine_error in a check that did not finish (checker_execution: none of its findings proves a defect,
# harness_check.finding_class) is shown as where the check stopped and what the checker reported, verbatim,
# as harness_check.ENGINE_STOP does for the model's own check. It neither says the kernel is wrong nor that
# the checker is; the verdict and grade are unchanged.
ENGINE_STOP = 'The CPU check stopped at an operation of the kernel ({where}). The checker reported: {message}'
ENGINE_MESSAGE_KEPT = 600


def engine_stop(checks, source=None):
    """ENGINE_STOP of the first engine_error finding of the CPU checks ({tool: item}) that did not finish
    (checker_execution); None without one."""
    for item in (checks or {}).values():
        if not isinstance(item, dict) or item.get('failure_kind') != 'checker_execution':
            continue
        findings = [f for f in (item.get('report') or {}).get('findings') or [] if isinstance(f, dict)]
        for finding in findings:
            if finding.get('kind') == 'engine_error' and isinstance(finding.get('message'), str):
                return ENGINE_STOP.format(where=location(finding, source, operation_lines(findings)),
                                          message=_clip(finding['message'], ENGINE_MESSAGE_KEPT))
    return None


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


# As harness_check.no_verdict_stop: the umbrella kinds, which never keep a check from its verdict, are passed over
# (harness_check.UMBRELLA_KIND), and the barrier kinds that are the checker's own capacity or lost state are not
# about the kernel (harness_check.ENGINE_LIMIT_KINDS). A report with a proven finding is not checker_execution.
BARRIER_UMBRELLA = re.compile(r'completion_source_\w*|synchronization_collective_publication')
BARRIER_OTHER = frozenset({
    'mbarrier_causal_completion_token_space_exhausted', 'mbarrier_causal_completion_token_unknown',
    'mbarrier_causal_epoch_overflow', 'mbarrier_completion_token_space_exhausted',
    'mbarrier_future_completion_not_bufferable', 'mbarrier_unknown_completion_token'})


def no_verdict_stop(checks, source=None):
    """BARRIER_STOP or ACCESS_STOP of the first CPU check ({tool: item}) without a verdict (checker_execution) whose
    first error-level finding is a barrier finding or an access past the end of the CTA's shared memory; None
    without one. harness_check.no_verdict_stop is the same for the
    model's own check."""
    for tool, item in (checks or {}).items():
        if not isinstance(item, dict) or item.get('failure_kind') != 'checker_execution':
            continue
        findings = [f for f in (item.get('report') or {}).get('findings') or [] if isinstance(f, dict)]
        first = next((f for f in findings if f.get('status', 'error') == 'error'
                      and not BARRIER_UMBRELLA.fullmatch(str(f.get('kind')))), {})
        kind = str(first.get('kind') or '')
        if not isinstance(first.get('message'), str) or not (
                kind == 'oob' or (BARRIER_KIND.fullmatch(kind) and kind not in BARRIER_OTHER)):
            continue
        operations = operation_lines(findings)

        def site(kernel, op):
            chain = operations.get((kernel, op))
            return _site(None, chain[-1], chain[:-1], source) if chain else None
        place = location(first, source, operations)
        access = access_seen(first, site, place)
        if access:
            return ACCESS_STOP.format(tool=tool, seen=access, undecided=ACCESS_UNDECIDED)
        if kind != 'oob':
            shape = DEADLOCK_STOP if kind == 'deadlock' else BARRIER_STOP
            return shape.format(tool=tool, seen=barrier_seen(first, site, place), undecided=UNDECIDED)
    return None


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


# ---------------------------------------------------------------------------------------------
# Next steps by kind of defect: what is wrong in the kernel, never how the checker works, and not which fix to
# choose where several are possible.

KIND_CLASSES = {
    'data_race': 'race', 'alias_stale_read': 'race',
    'oob': 'oob',
    'uninitialized_read': 'uninitialized',
    'deadlock': 'deadlock',
    'invalid_launch': 'launch',
    'engine_error': 'alignment',
    'warp_collective_divergence': 'divergence', 'setmaxnreg_divergence': 'divergence',
    'tcgen_partial_warp_participation': 'divergence',
}
KIND_PREFIXES = (('mbarrier', 'barrier'), ('completion', 'barrier'), ('synchronization_collective', 'barrier'),
                 ('fixed_sync', 'barrier'))


def kind_class(kind):
    kind = str(kind or '')
    if kind in KIND_CLASSES:
        return KIND_CLASSES[kind]
    return next((cls for prefix, cls in KIND_PREFIXES if kind.startswith(prefix)), 'other')


# The engine_error findings a CPU check grades (harness_check.diagnostic) are misaligned accesses and the
# invalid instruction encodings of harness_check.KERNEL_ENGINE_ERRORS; only the first are about alignment.
ALIGNMENT_ERROR = re.compile(r'requires [1-9]\d*-byte alignment on lane \d+$')


def finding_class(finding):
    """The NEXT_STEPS_BY_KIND class of a finding (None: other): its kind's, except that an engine_error
    whose message is not a misaligned access is other."""
    kind = finding.get('kind') if finding else None
    if kind == 'engine_error' and not ALIGNMENT_ERROR.search(str(finding.get('message') or '')):
        return 'other'
    return kind_class(kind)


NEXT_STEPS_BY_KIND = {
    # race_order's text takes this one's place when the finding says which order is missing.
    'race': 'Two accesses to the same memory, at least one a write, are not ordered.',
    'oob': 'An access at the reported line reaches outside its buffer. Check its index and the loop or '
           'thread range that produces it against the buffer\'s shape.',
    'uninitialized': 'The kernel reads memory (the reported byte range) that nothing has written before the '
                     'read.',
    'deadlock': 'The kernel stops making progress: threads wait at a barrier or wait operation that is never '
                'completed. Check that every thread expected at that wait reaches it and that every arrival '
                'or transfer it waits for is issued.',
    'barrier': 'A barrier is used out of protocol (arrival counts, phases or initialization do not match how '
               'it is waited on). Check its initialization count, the arrivals per phase and the phase each '
               'wait expects at the reported lines.',
    'divergence': 'An operation that every thread of a warp must execute together is reached by only part '
                  'of the warp.',
    'launch': 'The launch configuration is invalid for this kernel (grid, block or shared-memory size). '
              'Check the launch parameters against the kernel\'s requirements.',
    'alignment': 'An access at the reported line is not aligned to its width. Check the address computation '
                 'and the alignment of the buffer offset for that access.',
    'other': '',  # the finding's own message says all there is
}
DEADLOCK_SITE = ' The warps are blocked waiting at {site}.'
REPORT_POINTER = ' The full report is in {path}.'
# Without a report file: the command that shows the check's report.
RECHECK = {'synccheck': ' python /opt/harness_check.py synccheck /workspace/kernel.py runs the same check.',
           'racecheck': ' python /opt/harness_check.py racecheck /workspace/kernel.py runs the same check.'}


def blocked_wait_sites(finding, source=None, limit=2):
    """The kernel.py sites where a deadlock's warps are blocked (its blocked_operations, else its
    operation), each once, as one text; None when the finding records none."""
    details = finding.get('details') or {}
    blocked = details.get('blocked_operations') or [{'operation': details.get('operation')}]
    seen = []
    for item in blocked if isinstance(blocked, list) else []:
        for _, line, callers, anchored, _ in kernel_sites(item):
            if not anchored and line not in [s[0] for s in seen]:
                seen.append((line, callers))
    if not seen:
        return None
    text = ' and '.join(_site(None, line, callers, source) for line, callers in seen[:limit])
    return text + (f' (and {len(seen) - limit} more)' if len(seen) > limit else '')


AFTER_COMMIT = ('kernel.py:{alloc} `{code}` allocates shared memory after `{commit_code}` (line {commit}), which '
                'fixed the size of the shared memory: what is allocated later lies outside it. Call commit() after the last '
                'allocation, or leave it out: it is then called at the end of the kernel.')


def after_commit(source):
    """AFTER_COMMIT for the first allocation from a txl.smem_pool() after its commit() in the source, or None.
    harness_check.after_commit is the same, for the model's own check."""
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


def finding_next_step(tool, finding, source=None, report_file=None, others=(), report=None):
    """The next_step of a failed CPU check whose first shown finding is `finding`; `others` are the others shown and
    `report` the check's report."""
    text = race_step([finding, *others], report) or NEXT_STEPS_BY_KIND[finding_class(finding)]
    if finding_class(finding) == 'deadlock':
        site = blocked_wait_sites(finding, source)
        if site:
            text += DEADLOCK_SITE.format(site=site)
    late = after_commit(source or '') if finding and past_shared_memory(finding) else None
    if late:
        text = late
    if report_file:
        return (text + REPORT_POINTER.format(path=report_file)).strip()
    return (text + RECHECK.get(tool, '')).strip()


# Without the next_step part, the stage's generic text, pointing at the report file instead of a rerun.
GENERIC_STEPS = {'synccheck': 'Inspect the finding and its source sites; repair the reported synchronization hazard.',
                 'racecheck': 'Inspect the finding and its source sites; repair the reported memory hazard.'}


def checker_next_step(tool, check, parts, source=None, report_file=None):
    """The next_step of a failed CPU check under the finding_feedback parts (next_step, report_file)."""
    findings = ordered_findings(proven_findings(check)[0], 'severity' in parts)
    if 'next_step' in parts:
        # The findings in the order present shows them.
        shown = [finding for finding, _ in groups(findings)[:GROUPS_SHOWN]] if 'group' in parts else findings
        return finding_next_step(tool, shown[0] if shown else None, source, report_file, shown[1:],
                                 check.get('report'))
    text = GENERIC_STEPS.get(tool, NEXT_STEPS_BY_KIND['other'])
    if report_file:
        return (text + REPORT_POINTER.format(path=report_file)).strip()
    return (text + RECHECK.get(tool, '')).strip()


# ---------------------------------------------------------------------------------------------
# The shown message and details of a checker_findings result.

BLOCKS = '{tool} found {total} in the kernel. These findings block the evaluation.'
# With severity: another check that also has findings (its own count); it blocks as well.
ALSO = '{tool}: {total}'



def _count(n, word):
    return f'{n:,} {word}' + ('' if n == 1 else 's')


def present(tool, check, parts, source=None, report_file=None, finding_chars=400, findings_shown=10,
            others=None):
    """(message, details) of a checker_findings result under the finding_feedback parts; others are
    the {tool: item} of the other CPU checks."""
    checked = check.get('report') or {}
    listed, counted = proven_findings(check)
    findings = ordered_findings(listed, 'severity' in parts)
    operations = operation_lines(checked.get('findings'))
    if any(f.get('proven') is True for f in listed):
        total = check.get('proven_findings_total', len(listed))
    else:
        total = checked.get('findings_total', len(findings))
    details = {}
    if 'group' in parts:
        grouped = groups(findings)
        shown = []
        for finding, count in grouped[:GROUPS_SHOWN]:
            item = {'kind': finding.get('kind'), 'count': count}
            item.update(_shown(finding, parts, source, finding_chars, operations))
            shown.append(item)
        details['findings'] = shown
        more = len(grouped) - GROUPS_SHOWN
        if more > 0:
            details['more_groups'] = more
        if total and total > len(findings):
            details['findings_listed'] = len(findings)
        details['findings_total'] = total
        message = BLOCKS.format(tool=tool, total=counted)
    else:
        details['findings'] = [{'kind': f.get('kind'), **_shown(f, parts, source, finding_chars, operations)}
                               for f in findings[:findings_shown]]
        details['findings_total'] = total
        message = None
    if 'severity' in parts:
        also = [ALSO.format(tool=name, total=proven_findings(item)[1])
                for name, item in (others or {}).items()
                if name != tool and isinstance(item, dict) and item.get('failure_kind') == 'checker_findings'
                and (item.get('report') or {}).get('verdict') not in (None, 'clean')]
        if also:
            details['also_found'] = '; '.join(also)
    if report_file:
        details['full_report'] = report_file
    return message, details


def message_of(finding):
    """The finding's message; for a race, after what is missing (race_missing), which a cut must not drop."""
    missing, message = race_missing(finding), str(finding.get('message', ''))
    return f'{missing}: {message}' if missing else message


def _shown(finding, parts, source, finding_chars, operations=None):
    shown = {}
    if 'where' in parts:
        site = where(finding, source, operations=operations)
        if site:
            shown['where'] = site
        else:
            unlocated = unlocated_operation(finding)
            if unlocated:
                shown['operation'] = UNLOCATED.format(**unlocated)
        shown['message'] = clip_message(plain(message_of(finding)), finding_chars)
        if kind_class(finding.get('kind')) == 'deadlock':
            waits = blocked_waits(finding, source)
            if waits:
                shown['blocked_waits'] = waits
        return shown
    shown['where'] = location(finding, source, operations)
    shown['message'] = _clip(message_of(finding), finding_chars)
    if finding.get('details'):
        text = json.dumps(finding['details'], default=str)
        shown['details'] = json.loads(text) if len(text) <= finding_chars else _clip(text, finding_chars)
    return shown


# ---------------------------------------------------------------------------------------------
# The full report as a sandbox file.

REPORT_DIRECTORY = '/workspace/harness-reports'
REPORT_FILE = REPORT_DIRECTORY + '/candidate-{candidate}-{tool}.json'
# Each sandbox command carries one base64 chunk well under the kernel's single-argument limit.
CHUNK_BYTES = 48_000
REPORT_FILE_BYTES = 256_000
WRITE_SCRIPT = ('import base64,os,sys\n'
                'path, mode, data = sys.argv[1], sys.argv[2], base64.b64decode(sys.argv[3])\n'
                'os.makedirs(os.path.dirname(path), exist_ok=True)\n'
                'open(path, mode).write(data)\n')


def report_text(tool, check):
    """The JSON a check's report file holds: the check as the gate returned it, with the findings the
    evaluate result shows (proven_findings: the proven ones, counted by findings_total, when the gate
    marked any) and without the gate's own marks and counts, its findings cut from the end to fit
    REPORT_FILE_BYTES (findings_in_file says how many remain)."""
    hidden = ('next_step', 'unclassified_finding_kinds', 'proven_findings_total')
    body = {'tool': tool, **{k: v for k, v in check.items() if k not in hidden}}
    listed = proven_findings(check)[0]
    findings = [{k: v for k, v in f.items() if k != 'proven'} for f in listed]
    if isinstance(body.get('report'), dict) and 'findings' in body['report']:
        body['report'] = {**body['report'], 'findings': findings}
        if any(f.get('proven') is True for f in listed):
            # The checker's summary and truncation flag count every finding: give the proven ones'.
            body['report'].pop('summary', None)
            total = check.get('proven_findings_total')
            if isinstance(total, int):
                body['report']['findings_total'] = total
                body['report']['findings_truncated'] = total > len(listed)
            else:
                body['report'].pop('findings_total', None)
                body['report'].pop('findings_truncated', None)
    text = json.dumps(body, indent=1, default=str)
    while len(text.encode()) > REPORT_FILE_BYTES and findings:
        findings = findings[:len(findings) // 2]
        body['report'] = {**body['report'], 'findings': findings, 'findings_in_file': len(findings)}
        text = json.dumps(body, indent=1, default=str)
    return text


def write_commands(path, text):
    """Sandbox commands that write text to path, one base64 chunk each (the first truncates)."""
    import base64
    import shlex
    data = text.encode()
    commands = []
    for start in range(0, max(len(data), 1), CHUNK_BYTES):
        chunk = base64.b64encode(data[start:start + CHUNK_BYTES]).decode()
        commands.append(f'/usr/bin/python3 -I -c {shlex.quote(WRITE_SCRIPT)} {shlex.quote(path)} '
                        f'{"wb" if start == 0 else "ab"} {chunk}')
    return commands


async def write_reports(environment, candidate, report):
    """Write the report of each CPU check with findings to REPORT_FILE in the sandbox; {tool: path}
    of the files written. A write that fails leaves that check without a file."""
    if report.get('failure_kind') != 'checker_findings':
        return {}
    written = {}
    for tool, check in (report.get('cpu_checks') or {}).items():
        if (not isinstance(check, dict) or (check.get('report') or {}).get('verdict') in (None, 'clean')
                or check.get('failure_kind') is None):
            continue
        if not re.fullmatch(r'[a-z]+', str(tool)):
            continue
        path = REPORT_FILE.format(candidate=candidate, tool=tool)
        for command in write_commands(path, report_text(tool, check)):
            result = await environment.run(command)
            if result.get('exit_code') or result.get('timed_out'):
                break
        else:
            written[tool] = path
    return written
