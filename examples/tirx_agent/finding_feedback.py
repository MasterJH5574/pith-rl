"""How CPU-gate findings are shown to the model ("finding_feedback" in TIRX_RL_CONFIG; off by default).

Presentation only: the verdict, the failure_kind, the grade and the credit of a report never depend on
it, and training and the logs keep the full report. Each part can be switched on alone:

  severity     the check shown is the one with the most severe verdict (error before review), and its
               findings are listed most severe first;
  where        each finding leads with the kernel.py lines (and their source text) of its accesses,
               taken from the whole finding before anything is clipped, instead of internal ids, and
               the op when it runs inside a DSL library call made at that line; an operation with no
               kernel.py line is named by its TIR text; a long message is cut before its cause clause;
  group        near-duplicate findings are grouped (kind, memory, source lines or buffer) with a count,
               at most GROUPS_SHOWN groups, under a plain statement that they block the evaluation;
  next_step    the next_step names what to repair for the shown finding's kind (NEXT_STEPS_BY_KIND);
  report_file  the full report of each check with findings is written into the sandbox
               (REPORT_FILE) and the result and its next_step point at it.

Nothing here explains how the checks work; it describes the kernel's defect and where it is.
"""
import importlib.util
import json
from pathlib import Path
import re


def _check_record():
    """setup/tirx-b200/check_record.py, the module that also gives the model's own check its facts and sentences."""
    path = Path(__file__).resolve().parents[2] / 'setup/tirx-b200/check_record.py'
    spec = importlib.util.spec_from_file_location('tirx_check_record', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check_record = _check_record()
Kernel, say = check_record.Kernel, check_record.say

PARTS = ('severity', 'where', 'group', 'next_step', 'report_file')


def candidate(report):
    """check_record.candidate_record of an evaluate report: evaluate, its best, the budget warning and the record of a
    compaction all read a candidate's outcome and whether it is scored here, so that they say the same about it."""
    from .performance_reward import failure_credit
    return check_record.candidate_record(report or {}, failure_credit(report or {}))


UNSCORED_PASSES = '{which} passed the GPU tests, but the CPU checks reached no verdict on {it}'
SAME_BYTES_FAILED = ' (the same bytes failed as candidate {candidate})'


def standing(candidates):
    """What the candidates of an episode (tirx_candidates) amount to: {passed: whether one is scored as correct, unscored:
    UNSCORED_PASSES for those that passed the GPU tests without a score, or None}."""
    found = [(one, candidate(one.get('report'))) for one in candidates or []]
    failed = {one.get('sha256'): one.get('id') for one, record in found if record['outcome'] == 'failed'}
    ids = [str(one.get('id')) + (SAME_BYTES_FAILED.format(candidate=failed[one.get('sha256')]) if one.get('sha256') in failed else '')
           for one, record in found if record['unscored_pass']]
    unscored = None
    if ids:
        which = f'candidate {ids[0]}' if len(ids) == 1 else f'candidates {", ".join(ids[:-1])} and {ids[-1]}'
        unscored = UNSCORED_PASSES.format(which=which, it='it' if len(ids) == 1 else 'them')
    return {'passed': any(record['outcome'] == 'passed' for _, record in found), 'unscored': unscored}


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


def records(check, findings, source=None):
    """check_record.finding_record of these findings of a CPU check, with the operations of its whole report."""
    report, kernel = (check or {}).get('report') or {}, Kernel(source)
    operations, known = check_record.operation_lines(report.get('findings'), kernel), check_record.loops_kept(report)
    return [check_record.finding_record(finding, kernel, operations, known) for finding in findings]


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


def group_key(record, finding):
    """(kind, memory space, the kernel.py lines of its operations, else its operation's TIR text or its buffer)."""
    lines = tuple(sorted({place['line'] for place in record['places']}))
    return (record['kind'], memory_of(finding), lines or (record['tir'] or {}).get('text') or buffer_of(finding))


def groups(findings, found):
    """[(finding, its record, count)] of findings grouped by group_key: the most severe status first, then the largest
    group, then first seen. found: their records."""
    order, counts = {}, {}
    for finding, record in zip(findings, found):
        key = group_key(record, finding)
        order.setdefault(key, (finding, record))
        counts[key] = counts.get(key, 0) + 1
    grouped = [(*order[key], counts[key]) for key in order]
    return sorted(grouped, key=lambda one: (_severity(one[0].get('status')), -one[2]))


def open_findings(check):
    """What a check that analyzed every operation left open: the unordered writes that may store equal values always, or not,
    or synccheck's error where the buffers end (check_record's stops equal_writes and buffer_end). Its findings, else []."""
    if not isinstance(check, dict) or check.get('failure_kind') != 'checker_unsupported':
        return []
    findings = [f for f in (check.get('report') or {}).get('findings') or [] if isinstance(f, dict)]
    if findings and findings[0].get('end_run'):
        return findings[:1]
    return [f for f in findings if check_record.equal_writes(f)] if findings and check_record.equal_writes(findings[0]) else []


def no_verdict_stop(checks, source=None, engine=True):
    """Why the CPU checks ({tool: item}) gave no verdict: the engine error that one stopped at, else what else kept the
    first of them from one, in the words of the model's own check; None when their reports do not say. engine=False leaves
    engine errors out. Of a check that is unsupported only its open_findings are said here."""
    found = [check_record.check_record({'tool': tool, **item}, Kernel(source)) for tool, item in (checks or {}).items()
             if isinstance(item, dict) and (item.get('failure_kind') == 'checker_execution' or open_findings(item))]
    parts = ('engine', 'stop') if engine else ('stop',)
    return next((text for part in parts for text in (say(record, part) for record in found) if text), None)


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


def finding_class(record):
    """The NEXT_STEPS_BY_KIND class of a finding's record (None: other): its kind's, except that an engine_error
    whose message is not a misaligned access is other."""
    kind = record['kind'] if record else None
    if kind == 'engine_error' and not ALIGNMENT_ERROR.search(record['raw']):
        return 'other'
    return kind_class(kind)


NEXT_STEPS_BY_KIND = {
    # check_record.order_step's text takes this one's place when the finding says which order is missing.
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
REPORT_POINTER = ' The saved report is in {path}.'
# Without a report file: the command that shows the check's report.
RECHECK = {'synccheck': ' python /opt/harness_check.py synccheck /workspace/kernel.py runs the same check.',
           'racecheck': ' python /opt/harness_check.py racecheck /workspace/kernel.py runs the same check.'}


def finding_next_step(tool, shown, report_file=None):
    """The next_step of a failed CPU check from the records of its shown findings, the first one first."""
    text = NEXT_STEPS_BY_KIND[finding_class(shown[0] if shown else None)]
    if shown:
        cause = say(shown[0], 'cause') if 'late_allocation' in shown[0]['evidence'] else None
        text = cause or check_record.order_step(shown) or text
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
        found = records(check, findings, source)
        shown = [record for _, record, _ in groups(findings, found)[:GROUPS_SHOWN]] if 'group' in parts else found
        return finding_next_step(tool, shown, report_file)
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
    found = records(check, findings, source)
    if any(f.get('proven') is True for f in listed):
        total = check.get('proven_findings_total', len(listed))
    else:
        total = checked.get('findings_total', len(findings))
    details = {}
    if 'group' in parts:
        grouped = groups(findings, found)
        shown = []
        for finding, record, count in grouped[:GROUPS_SHOWN]:
            item = {'kind': finding.get('kind'), 'count': count}
            item.update(shown_finding(finding, record, finding_chars, details='where' not in parts))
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
        details['findings'] = [{'kind': f.get('kind'), **shown_finding(f, record, finding_chars, details='where' not in parts)}
                               for f, record in list(zip(findings, found))[:findings_shown]]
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


def shown_finding(finding, record, finding_chars, details):
    """Where a finding is and the checker's message, after what a race misses (a cut must not drop it): without the
    checker's internal ids, or, with details, as it is and followed by its details."""
    missing = say(record, 'missing')
    message = f'{missing}: {record["raw"]}' if missing else record['raw']
    if not details:
        return {'where': say(record, 'where'), 'message': clip_message(plain(message), finding_chars)}
    shown = {'where': say(record, 'where'), 'message': _clip(message, finding_chars)}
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
