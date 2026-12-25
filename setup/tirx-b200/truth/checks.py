"""Automatic checks of what a tool's text says about a kernel. Only the standard library, and nothing of the code whose
texts are checked: the loops, barrier elements and lines come from the kernel's own syntax tree.

A view is what one tool showed about one kernel: {'where': its name, 'text': the JSON value or string shown} and, where
known, 'exit' (the command's exit code) and 'progress' (its progress lines). Every rule returns problems:
  (rule, level, quote, why), level 'false' (the text contradicts the kernel, the facts or another text), 'missing' (a
  fact of the corpus is in no text) or 'suspect' (a person has to look).
"""
import ast
import json
import re

OUTCOMES = ('passed', 'failed', 'no verdict', 'not run')
NO_VERDICT_KINDS = ('checker_unsupported', 'checker_execution')
STAGE_KINDS = ('source_contract', 'trace_error', 'compile_error', 'numerical_mismatch', 'checker_unsupported')
TXL_LOOPS = ('serial', 'for_', 'unroll', 'parallel', 'vectorized', 'while_', 'While', 'For')


def strings(value):
    """Every string in a JSON value, the keys left out."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for one in value.values():
            yield from strings(one)
    elif isinstance(value, list):
        for one in value:
            yield from strings(one)


class Kernel:
    """The source of a kernel, with the loops around each of its lines."""

    def __init__(self, source):
        self.lines = source.splitlines()
        try:
            self.tree = ast.parse(source)
        except (SyntaxError, ValueError):
            self.tree = None

    def line_of(self, text):
        """The only line that holds a text of the corpus."""
        found = [n for n, line in enumerate(self.lines, 1) if text in line]
        assert len(found) == 1, f'{text!r} is on lines {found}'
        return found[0]

    def loops(self, line):
        """[(kind, node)] of the loops around a line inside its function, outermost first; kind 'python' or 'txl'."""
        found = []

        def walk(node):
            for child in ast.iter_child_nodes(node):
                if not (getattr(child, 'lineno', 0) <= line <= getattr(child, 'end_lineno', 0)):
                    if hasattr(child, 'lineno'):
                        continue
                inside = isinstance(getattr(child, 'body', None), list) and any(
                    one.lineno <= line <= one.end_lineno for one in child.body)
                if isinstance(child, (ast.FunctionDef, ast.Lambda)):
                    found.clear()
                elif isinstance(child, (ast.For, ast.While)) and inside:
                    txl = isinstance(child, ast.For) and _loop_call(child.iter)
                    found.append(('txl' if txl else 'python', child))
                elif isinstance(child, (ast.With, ast.AsyncWith)) and inside:
                    found.extend(('txl', child) for item in child.items if _loop_call(item.context_expr))
                elif isinstance(child, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                    found.append(('python', child))
                walk(child)
        if self.tree:
            walk(self.tree)
        return found

    def elements(self, line):
        """The array elements that the ptr_to([...]) of a line takes over its loops of constant range, or None."""
        calls = [n for n in ast.walk(self.tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == 'ptr_to' and n.lineno <= line <= n.end_lineno and n.args] if self.tree else []
        if len(calls) != 1 or not isinstance(calls[0].args[0], ast.List) or len(calls[0].args[0].elts) != 1:
            return None
        ranges = {}
        for _, node in self.loops(line):
            pairs = ([(node.target, node.iter)] if isinstance(node, ast.For) else
                     [(item.optional_vars, item.context_expr) for item in node.items] if isinstance(node, ast.With) else [])
            for target, call in pairs:
                if isinstance(target, ast.Name) and isinstance(call, ast.Call):
                    ranges[target.id] = [_number(arg, {}) for arg in call.args]
        index, values = calls[0].args[0].elts[0], [{}]
        for name in {n.id for n in ast.walk(index) if isinstance(n, ast.Name)}:
            bounds = ranges.get(name) or self._constant(name)
            if not bounds or None in bounds or len(bounds) > 3 or 0 in bounds[2:]:
                return None
            values = [{**one, name: n} for one in values for n in range(*bounds)][:4096]
        found = {_number(index, one) for one in values}
        return None if None in found else found

    def _constant(self, name):
        """The bounds of a range that holds only the value of a module-level constant."""
        given = [n.value for n in self.tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
        value = _number(given[0], {}) if len(given) == 1 else None
        return None if value is None else [value, value + 1]


def _loop_call(node):
    if not isinstance(node, ast.Call):
        return False
    name = node.func.attr if isinstance(node.func, ast.Attribute) else ''
    return name in TXL_LOOPS


def _number(node, names):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp):
        a, b = _number(node.left, names), _number(node.right, names)
        if a is None or b is None or (b == 0 and isinstance(node.op, (ast.FloorDiv, ast.Mod))):
            return None
        return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.FloorDiv: lambda: a // b,
                ast.Mod: lambda: a % b}.get(type(node.op), lambda: None)()
    return None


# ---- One text against the kernel -----------------------------------------------------------------
KERNEL_PLACE = re.compile(r'(?<![\w/])(?:/workspace/)?kernel2?\.py:(\d+)(?: `([^`\n]*)`)?')
LINE_AFTER = re.compile(r'`([^`\n]+)` \(line (\d+)\)')
SITE = re.compile(r'(?:(read|write|wait|other read|other write) at )?kernel2?\.py:(\d+)(?: `[^`\n]*`)?'
                  r'(?: \(called from ((?:kernel2?\.py:\d+(?:, )?)+)\))?')


def lines_exist(text, kernel):
    """Every line a text names exists and holds the code quoted for it."""
    pairs = [(int(n), quote) for n, quote in KERNEL_PLACE.findall(text)]
    pairs += [(int(n), quote) for quote, n in LINE_AFTER.findall(text)]
    for number, quote in pairs:
        if not 0 < number <= len(kernel.lines):
            yield 'line', 'false', f'kernel.py:{number}', f'the kernel has {len(kernel.lines)} lines'
            continue
        said = quote.strip().removesuffix('...').rstrip()
        if said and not kernel.lines[number - 1].strip().startswith(said):
            yield 'line', 'false', f'kernel.py:{number} `{quote}`', f'the line is `{kernel.lines[number - 1].strip()[:120]}`'


LOOPS = re.compile(r'First finding: ([^()]*) \(from 0')
LOOP_SIDE = re.compile(r'(?:other )?(read|write) in (?:(no) (txl )?loop|(txl )?loop iteration ([\d/]+))')


def loops_agree(text, places, kernel):
    """What a race text says of the loops around its two accesses. places: [(access kind, line, call lines)] of the
    finding it is about, in its order."""
    for said in LOOPS.findall(text):
        left = list(places)
        for kind, none, only, only_too, passes in LOOP_SIDE.findall(said):
            place = next((one for one in left if one[0] == kind), None)
            if place is None:
                continue
            if len(left) > 1:
                left.remove(place)
            loops = [one for line in (*place[2], place[1]) for one, _ in kernel.loops(line)]
            counted = [one for one in loops if one == 'txl'] if only or only_too else loops
            name, says = 'txl loops' if only or only_too else 'loops', 0 if none else len(passes.split('/'))
            if says != len(counted):
                python = loops.count('python')
                yield 'loops', 'false', f'{kind} in {"no loop" if none else f"loop iteration {passes}"}', (
                    f'kernel.py:{place[1]} is in {len(counted)} {name}'
                    + (f', {python} of them a Python for' if python and name == 'loops' else ''))


INITIALIZED = re.compile(r'shared-memory byte (\d+)[^()]*?(?: of CTA \d+)? (?:\(initialized at |is initialized at )')
ELEMENT = re.compile(r'kernel2?\.py:(\d+) `[^`\n]*` \(element (\d+)\)')
SITES_END = re.compile(r'(?:kernel2?\.py:\d+(?: `[^`\n]*`)?(?: \(element \d+\))?(?: with index [^`]*?elements?(?: \([^)]*\))?)?'
                       r'(?: and at )?)+')


def barriers_agree(text, kernel, barriers=()):
    """The statements a text names for an mbarrier initialize that barrier. barriers: the corpus's {byte: line}."""
    for number, element in {(int(a), int(b)) for a, b in ELEMENT.findall(text)}:
        if number <= len(kernel.lines):
            real = kernel.elements(number)
            if real is not None and element not in real:
                yield 'barrier', 'false', f'kernel.py:{number} (element {element})', (
                    f'the loop around it gives the elements {sorted(real)}')
    for found in INITIALIZED.finditer(text):
        byte, sites = int(found[1]), SITES_END.match(text, found.end())
        lines = {int(n) for n in re.findall(r'kernel2?\.py:(\d+)', sites[0])} if sites else set()
        if byte in dict(barriers) and lines and dict(barriers)[byte] not in lines:
            yield 'barrier', 'false', text[found.start():found.end() + 60], f'line {dict(barriers)[byte]} initializes it'


SAME_WARP = re.compile(r'which the same warp issued later|Different threads of one warp|nothing orders two threads of one warp')


def threads_agree(text, finding):
    """What a race text says of the two threads agrees with the warps of the finding it is about."""
    sides = [((finding.get('details') or {}).get(key) or {}).get('operation') or {} for key in ('prior', 'current')]
    warps, said = [one.get('global_warp_id') for one in sides], SAME_WARP.search(text)
    if said and None not in warps and warps[0] != warps[1]:
        yield 'threads', 'false', said[0], f'the two accesses are of warps {warps[0]} and {warps[1]}'


# What a text may not hold, with what it would be.
FORBIDDEN = (('reward', re.compile(r'\brewards?\b|\bterminal credit\b|\bfull credit\b', re.I)),
             ('checker cost', re.compile(r'(?:reduce|shrink|lower|smaller)[^.]{0,40}(?:check(?:er)? (?:time|cost)|simulat)', re.I)))


def nothing_forbidden(text):
    for name, pattern in FORBIDDEN:
        found = pattern.search(text)
        if found:
            yield 'forbidden', 'false', text[max(0, found.start() - 40):found.end() + 40], f'a text about the {name}'


def not_cut_early(reason):
    """A one-line reason that was cut ends after its cause: not inside a parenthesis or a quotation. A sign only: whether
    the cause was lost is known for the corpus (says)."""
    if not str(reason).endswith('...') or re.search(r'kernel2?\.py:\d+ `[^`]*\.\.\.$', reason):
        return  # whole, or only the quoted code of a named line is cut
    opened = reason.count('(') - reason.count(')'), reason.count('`') % 2
    if opened[0] > 0 or opened[1]:
        yield 'cut', 'suspect', reason[-90:], 'the text is cut inside a parenthesis or a quotation'


# ---- One report ----------------------------------------------------------------------------------
NO_LINE = re.compile(r'no kernel2?\.py line recorded')


def own_lines(value, files=('kernel.py', 'kernel2.py')):
    """The (file, line) of every source span in a finding's details that is in the kernel's own file."""
    if isinstance(value, dict):
        name, line = str(value.get('source_name') or ''), value.get('line')
        if isinstance(line, int) and name.split('/')[-1] in files:
            yield name.rsplit('/', 1)[-1], line
        for one in value.values():
            yield from own_lines(one, files)
    elif isinstance(value, list):
        for one in value:
            yield from own_lines(one, files)


def sites(where):
    """[(access kind, line, call lines)] of a finding's `where`."""
    return [((role or '').removeprefix('other ') or None, int(line), tuple(int(n) for n in re.findall(r':(\d+)', calls or '')))
            for role, line, calls in SITE.findall(str(where))]


def recorded_places(finding):
    """[(access kind, line, call lines)] of a race's two accesses from the spans the checker recorded, not from `where`."""
    places = []
    for key in ('prior', 'current'):
        side = (finding.get('details') or {}).get(key) or {}
        lines = [line for _, line in own_lines(side)]
        if lines and side.get('access_kind'):
            places.append((side['access_kind'], lines[-1], tuple(lines[:-1])))
    return places


def both_places(finding, kernel):
    """`where` names both accesses of a race that the checker recorded, also when two calls reach one statement."""
    named = {n for _, line, calls in sites(finding.get('where')) for n in (line, *calls)}
    for kind, line, calls in recorded_places(finding):
        left = [n for n in (line, *calls) if n not in named and n <= len(kernel.lines)]
        if left and named:
            yield 'one place', 'missing', str(finding['where'])[:160], (
                f'the {kind} at kernel.py:{line} is reached from kernel.py:{left[0]}, which is not named' if calls else
                f'the {kind} at kernel.py:{line} is not named')


def results(value):
    """A printed result and the results of a probe's steps, as (name, result); evaluate's result is one of its own."""
    if isinstance(value, dict):
        yield value.get('tool') or ('evaluate' if 'candidate' in value else 'result'), value
        steps = (value.get('report') or {}).get('steps') if isinstance(value.get('report'), dict) else None
        for name, step in (steps or {}).items():
            if isinstance(step, dict):
                yield name, step


def findings_of(result):
    report = result.get('report') if isinstance(result.get('report'), dict) else result.get('details') or {}
    return [f for f in (report.get('findings') or [] if isinstance(report, dict) else []) if isinstance(f, dict)]


def _same_finding(shown, recorded):
    """The checker's own finding behind the first one evaluate shows, which has no details and another order; {} when no
    recorded finding is at the places it names."""
    named = {line for _, line, _ in sites(shown.get('where'))}
    return next((one for one in recorded if one.get('kind') == shown.get('kind')
                 and {line for _, line, _ in recorded_places(one)} == named), {})


def check_view(view, source, facts=None):
    """The problems of one view against the kernel's source and, for a kernel of the corpus, its facts. view['findings']
    are the checker's own findings of a view that shows them without their details (evaluate)."""
    kernel, facts, text = Kernel(source), facts or {}, view['text']
    barriers = {byte: kernel.line_of(line) for byte, line in (facts.get('barriers') or {}).items()}
    said = list(dict.fromkeys(strings(text)))
    for one in said:
        yield from lines_exist(one, kernel)
        yield from barriers_agree(one, kernel, barriers)
        yield from nothing_forbidden(one)
    for _, result in results(text):
        yield from not_cut_early(result.get('reason'))
        found = findings_of(result)
        for finding in found:
            if NO_LINE.search(str(finding.get('where'))):
                named = {int(n) for n in re.findall(r'kernel2?\.py:(\d+)', str(finding['where']))}
                lines = [one for one in sorted(set(own_lines(finding.get('details')))) if one[1] not in named]
                if lines:
                    yield 'missing line', 'false', str(finding['where'])[:90], f'the finding records {lines[:3]}'
        about = _same_finding(found[0], view['findings']) if found and view.get('findings') else (found or [{}])[0]
        step = str(result.get('next_step') or '')
        if about.get('kind') == 'data_race':
            shown = found[0].get('where')
            yield from both_places({**about, 'where': shown}, kernel)
            yield from loops_agree(step, recorded_places(about) or sites(shown), kernel)
            yield from threads_agree(step, about)
    if facts:
        yield from _facts_are_said(view, said, kernel, facts)


def expected(facts, check):
    """The outcome of a check of a corpus kernel; evaluate's is that of the CPU gate's two checks."""
    outcomes = facts['checks']
    if check != 'evaluate':
        return outcomes.get(check)
    both = [outcomes.get(one) for one in ('synccheck', 'racecheck')]
    return next((one for one in ('failed', 'no verdict') if one in both), 'passed')


def _facts_are_said(view, said, kernel, facts):
    whole = '\n'.join(said)
    outcome = expected(facts, view.get('check'))
    if outcome not in ('failed', 'no verdict'):
        return
    stage = view['text'].get('failure_kind') if isinstance(view['text'], dict) else None
    if facts['kind'] in STAGE_KINDS and stage and stage != facts['kind']:
        yield 'kind', 'false', f'failure_kind {stage}', f'the kernel has a {facts["kind"]}'
    # The texts written for the reader: the engine's own fields under details do not count.
    named = {int(n) for n in re.findall(r'kernel2?\.py:(\d+)|\bline (\d+)', whole) for n in n if n}
    for role, text in (facts.get('sites') or {}).items():
        line = kernel.line_of(text)
        if line not in named:
            stated = NO_LINE.search(whole)
            yield 'missing', 'missing', f'{role} at kernel.py:{line}', (
                'no text names the line' + (' (the text says that no line is recorded)' if stated else ''))
    for pattern in facts.get('says') or ():
        if not re.search(pattern, whole):
            yield 'missing', 'missing', pattern, 'no text says it'


# ---- All views of one kernel -----------------------------------------------------------------------
STOPPED_AT = re.compile(r'^(\w+) (?:finished|did not finish)[:;]? .*?(?:at|from) (\w+)[;,]')  # the first step named
GIVES_NONE = re.compile(r'^(\w+) gives no verdict|^No thread can continue')


def stated_outcomes(view):
    """(place, outcome) of every place of a view that states one."""
    text, where = view['text'], view['where']
    if isinstance(text, str):
        if 'none has passed yet' in text or 'No evaluated candidate is correct yet' in text:
            yield where, 'failed'
        elif 'reached no verdict' in text and 'passed the GPU tests' in text:
            yield where, 'no verdict'
        return
    if 'candidate' in text:
        yield f'{where} status', {'not_graded': 'no verdict'}.get(text.get('status'), text.get('status'))
        if text.get('status') == 'passed' and text.get('best', 0) is None:
            yield f'{where} best null', 'failed'
        return
    if 'failure_kind' in text:
        kind, step = text['failure_kind'], str(text.get('next_step') or '')
        yield f'{where} failure_kind', ('passed' if kind is None else 'no verdict' if kind in NO_VERDICT_KINDS else 'failed')
        if text.get('status') == 'passed':
            yield f'{where} status', 'passed'
        if GIVES_NONE.search(step):
            yield f'{where} next_step', 'no verdict'
        elif 'This is a CPU result; evaluate also runs the GPU tests.' in step:
            yield f'{where} next_step', 'passed'
        if 'reason' in text:
            yield f'{where} reason', 'passed' if text['reason'] is None else None
    if view.get('exit') is not None:
        yield f'{where} exit code', 'passed' if view['exit'] == 0 else None  # 1 for both others
    closing = re.search(r'finished: (passed|failed|no verdict)', (view.get('progress') or [''])[-1])
    if closing:
        yield f'{where} closing line', closing[1]


def status_word(view):
    """The status field of a check without a verdict does not say failed."""
    text = view['text']
    if isinstance(text, dict) and text.get('status') == 'failed' and text.get('failure_kind') in NO_VERDICT_KINDS:
        yield 'status word', 'false', '"status":"failed"', f'failure_kind {text["failure_kind"]} means that there is no verdict'


def one_step(view):
    """reason, next_step and closing line of a probe are about one step."""
    text = view['text']
    if not isinstance(text, dict) or text.get('tool') != 'probe' or not text.get('reason'):
        return
    steps = list((text.get('report') or {}).get('steps') or {})
    named = {'reason': str(text['reason']).split(':')[0]}
    said, closing = GIVES_NONE.match(str(text.get('next_step'))), STOPPED_AT.match((view.get('progress') or [''])[-1])
    if said and said[1]:
        named['next_step'] = said[1]
    if closing:
        named['closing line'] = closing[2]
    named = {place: step for place, step in named.items() if step in steps}
    if len(set(named.values())) > 1:
        yield 'probe step', 'false', str(named), 'the texts of one probe are about different steps'


def check_story(views, truth=None):
    """All places that describe one kernel under one check state one outcome: the true one, where it is known."""
    stated = [(place, outcome) for view in views for place, outcome in stated_outcomes(view)]
    known = {outcome for _, outcome in stated if outcome}
    for view in views:
        yield from one_step(view)
        yield from status_word(view)
    if any(place.endswith('exit code') and outcome is None for place, outcome in stated) and 'passed' in known:
        yield 'outcome', 'false', str(stated), 'a nonzero exit code beside "passed"'
    if truth:
        for place, outcome in stated:
            if outcome and outcome != truth:
                yield 'outcome', 'false', f'{place}: {outcome}', f'the outcome is {truth}'
            elif outcome is None and truth == 'passed':
                yield 'outcome', 'false', f'{place}: not passed', 'the outcome is passed'
    elif len(known) > 1:
        yield 'outcome', 'false', '; '.join(f'{p}: {o}' for p, o in stated if o), 'one kernel, different outcomes'


def show(problem, name=''):
    rule, level, quote, why = problem
    return f'{level.upper():8}{name:48} [{rule}] {quote} -> {why}'


def read_json(text):
    """The JSON objects among the lines of a command's output."""
    found = []
    for line in text.splitlines():
        if line.startswith('{'):
            try:
                found.append(json.loads(line))
            except ValueError:
                pass
    return found
