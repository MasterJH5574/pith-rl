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


# ---------------------------------------------------------------------------------------------
# Next steps by kind of defect: what is wrong in the kernel, never how the checker works.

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
    'race': 'Two accesses to the same memory, at least one a write, are not ordered by any synchronization. '
            'Order them at the reported lines (a barrier or wait between the write and the other access, or '
            'separate buffers for the two).',
    'oob': 'An access at the reported line reaches outside its buffer. Check its index and the loop or '
           'thread range that produces it against the buffer\'s shape.',
    'uninitialized': 'The kernel reads memory (the reported byte range) that nothing has written before the '
                     'read. Make sure the write that fills it happens, and is ordered, before the read, or do '
                     'not read it.',
    'deadlock': 'The kernel stops making progress: threads wait at a barrier or wait operation that is never '
                'completed. Check that every thread expected at that wait reaches it and that every arrival '
                'or transfer it waits for is issued.',
    'barrier': 'A barrier is used out of protocol (arrival counts, phases or initialization do not match how '
               'it is waited on). Check its initialization count, the arrivals per phase and the phase each '
               'wait expects at the reported lines.',
    'divergence': 'An operation that every thread of a warp must execute together is reached by only part '
                  'of the warp. Make all threads of the warp reach it under the same condition.',
    'launch': 'The launch configuration is invalid for this kernel (grid, block or shared-memory size). '
              'Check the launch parameters against the kernel\'s requirements.',
    'alignment': 'An access at the reported line is not aligned to its width. Check the address computation '
                 'and the alignment of the buffer offset for that access.',
    'other': 'Repair the reported defect at its source lines.',
}
DEADLOCK_SITE = ' The warps are blocked waiting at {site}.'
REPORT_POINTER = ' The full report is in {path}.'
RECHECK = {'synccheck': ' Then rerun python /opt/harness_check.py synccheck /workspace/kernel.py before '
                        'evaluating again.',
           'racecheck': ' Then rerun python /opt/harness_check.py racecheck /workspace/kernel.py before '
                        'evaluating again.'}
THEN_EVALUATE = ' Then evaluate again.'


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


def finding_next_step(tool, finding, source=None, report_file=None):
    """The next_step of a failed CPU check whose first shown finding is `finding`."""
    text = NEXT_STEPS_BY_KIND[finding_class(finding)]
    if finding_class(finding) == 'deadlock':
        site = blocked_wait_sites(finding, source)
        if site:
            text += DEADLOCK_SITE.format(site=site)
    late = after_commit(source or '') if finding and past_shared_memory(finding) else None
    if late:
        text = late
    if report_file:
        return text + REPORT_POINTER.format(path=report_file) + THEN_EVALUATE
    return text + RECHECK.get(tool, THEN_EVALUATE)


# Without the next_step part, the stage's generic text, pointing at the report file instead of a rerun.
GENERIC_STEPS = {'synccheck': 'Inspect the finding and its source sites; repair the reported synchronization hazard.',
                 'racecheck': 'Inspect the finding and its source sites; repair the reported memory hazard.'}


def checker_next_step(tool, check, parts, source=None, report_file=None):
    """The next_step of a failed CPU check under the finding_feedback parts (next_step, report_file)."""
    findings = ordered_findings(proven_findings(check)[0], 'severity' in parts)
    first = findings[0] if findings else None
    if 'next_step' in parts:
        return finding_next_step(tool, first, source, report_file)
    text = GENERIC_STEPS.get(tool, NEXT_STEPS_BY_KIND['other'])
    if report_file:
        return text + REPORT_POINTER.format(path=report_file) + THEN_EVALUATE
    return text + RECHECK.get(tool, THEN_EVALUATE)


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
        shown['message'] = clip_message(plain(finding.get('message', '')), finding_chars)
        if kind_class(finding.get('kind')) == 'deadlock':
            waits = blocked_waits(finding, source)
            if waits:
                shown['blocked_waits'] = waits
        return shown
    shown['where'] = location(finding, source, operations)
    shown['message'] = _clip(finding.get('message', ''), finding_chars)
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
