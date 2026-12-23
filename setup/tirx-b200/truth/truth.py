"""Do the texts our tools show a model tell the truth? Three commands, each for the messages of any checkout (--tree):

  collect  in the sandbox image: run every check of the corpus (corpus.py) with the tree's harness_check.py and keep what
           it printed, its exit code, its progress lines and the gate's own result
  check    anywhere: check a file of collect, with evaluate's text for the same results, against the facts
  replay   anywhere: check the messages stored in episode.json files, and the tree's texts for the stored checker reports

check and replay end with a count of problems by rule and exit 1 when a text is false. They change nothing and send
nothing anywhere; recorded episodes are read from the paths on the command line and never belong in git.
"""
import argparse
import collections
import copy
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checks  # noqa: E402
from corpus import CORPUS  # noqa: E402

ENTRY = 'k'  # the name of a corpus kernel that is not the task's own


# ---- collect -------------------------------------------------------------------------------------
def collect_one(tree, name):
    """Every check of one corpus kernel in this process, printed as one JSON line."""
    facts, out = CORPUS[name], os.dup(1)
    base = tree / 'setup/tirx-b200'
    os.environ['TIRX_TASK'] = facts.get('task', 'mxfp8_quantize')
    sys.path.insert(0, str(base))
    os.dup2(2, 1)  # nothing that an import prints belongs to a view
    harness = importlib.import_module('harness_check')
    entry = [] if 'task' in facts else [ENTRY]
    found = {'raw': {}, 'views': []}
    with tempfile.TemporaryDirectory() as directory:
        kernel = Path(directory) / facts.get('file', 'kernel.py')
        kernel.write_text(facts['source'])
        for check in facts['checks']:
            if check in ('synccheck', 'racecheck'):  # as the CPU gate runs it
                found['raw'][check] = harness.check(kernel, check, *entry)
            files = [open(Path(directory) / one, 'w+b') for one in ('stdout', 'stderr')]
            kept = os.dup(1), os.dup(2)
            for fd, file in zip((1, 2), files):
                os.dup2(file.fileno(), fd)
            try:
                code = harness.main([check, str(kernel), *(['--entry', ENTRY] if entry else [])], workspace=Path(directory))
                sys.stdout.flush()
            finally:
                for fd, old in zip((1, 2), kept):
                    os.dup2(old, fd)
            printed, progress = ((file.seek(0), file.read().decode(errors='replace'))[1] for file in files)
            found['views'].append({'where': check, 'check': check, 'exit': code, 'text': checks.read_json(printed)[-1],
                                   'progress': [line for line in progress.splitlines() if line.startswith(check)]})
    os.write(out, (json.dumps({name: found}, default=str) + '\n').encode())


def collect(options):
    names, running, done = list(options.only or CORPUS), {}, {}
    while names or running:
        while names and len(running) < options.jobs:
            name = names.pop(0)
            command = [sys.executable, str(HERE / 'truth.py'), 'collect', '--tree', str(options.tree), '--one', name]
            running[name] = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        name = next(iter(running))
        out, err = running.pop(name).communicate()
        try:
            done.update(json.loads(out.decode().splitlines()[-1]))
        except (ValueError, IndexError):
            done[name] = {'raw': {}, 'views': [], 'crash': err.decode(errors='replace')[-2000:]}
        print(name, 'crashed' if 'crash' in done[name] else 'done', file=sys.stderr, flush=True)
    options.out.write_text(json.dumps(done))


# ---- The texts of a tree --------------------------------------------------------------------------
class Texts:
    """The tree's own functions that turn a stored result into what the model reads."""

    def __init__(self, tree):
        sys.path.insert(0, str(tree))
        self.core = importlib.import_module('examples.tirx_agent.core')
        self.feedback = importlib.import_module('examples.tirx_agent.finding_feedback')
        self.compaction = importlib.import_module('examples.tirx_agent.compaction')
        self.fixture = importlib.import_module('examples.tirx_agent.test_harness_messages').HarnessTool()
        self.fakes = importlib.import_module('examples.tirx_agent.test_core')
        assert Path(self.core.__file__).is_relative_to(Path(tree).resolve()), f'{self.core.__file__} is not in {tree}'
        config = json.loads((Path(tree) / 'setup/tirx-b200/rl/config.json').read_text())
        self.shown = dict(messages=self.core.evaluate_messages(config), next_steps=self.core.next_step_setting(config),
                          findings=self.feedback.finding_feedback_setting(config))

    def evaluate(self, report, source):
        """The view of evaluate's result for a stored evaluation report."""
        best = {'id': 1, 'report': report} if report.get('correct') and report.get('eligible', True) else None
        text = self.core.tool_result(copy.deepcopy(report), 1, best, source=source, **self.shown)
        _, check = self.feedback.blocking_check(report, True)
        return {'where': 'evaluate', 'text': text, 'findings': self.feedback.proven_findings(check)[0]}

    def check(self, name, result, source, file='kernel.py'):
        """The view of the model's own check that got a stored gate result. An error text that the wrapper wrote when
        the result was stored stays as it was: only a run in the image makes a new one."""
        return self.probe({name: result}, source, name, file)

    def probe(self, stored, source, mode='probe', file='kernel.py'):
        lines, out, base = [], io.StringIO(), str(Path(self.core.__file__).parents[2] / 'setup/tirx-b200')
        sys.path.insert(0, base)
        try:
            with self.fixture.tool() as tool, tempfile.TemporaryDirectory() as directory:
                kernel = Path(directory) / file
                kernel.write_text(source)
                real = tool.check
                # The spans of the stored result name the file where the run in the image had it.
                here = json.loads(re.sub(rf'/[\w./-]+/{re.escape(file)}(?=")', lambda _: os.path.realpath(kernel), json.dumps(stored)))

                def check(path, name, entry=None):
                    if name == 'probe':
                        return real(path, name, entry)
                    result = copy.deepcopy(here.get(name) or {'report': {'ok': True}})
                    result.setdefault('tool', name)
                    result['source_sha256'] = hashlib.sha256(source.encode()).hexdigest()
                    return {**result, **tool.diagnostic(result)}
                with mock.patch.object(tool, 'check', check), \
                        mock.patch.object(tool.Progress, 'line', lambda self, text: lines.append(text)):
                    code = tool.main([mode, str(kernel)], workspace=Path(directory), stdout=out)
                return {'where': mode, 'check': mode, 'text': json.loads(out.getvalue()), 'exit': code, 'progress': lines}
        finally:
            sys.path.remove(base)

    async def story(self, reports):
        """The views of an episode that evaluates one kernel for each report: every evaluate result, then the budget
        warning and the record that a compaction writes."""
        call = lambda name, **arguments: json.dumps({'name': name, 'arguments': arguments})  # noqa: E731
        sources = {f'kernel {n}': report for n, report in enumerate(reports, 1)}
        actions = [one for source in sources for one in (call('run_command', command=source), call('evaluate'))]
        actions.append(call('run_command', command='look'))
        turns, sample, tokenizer = len(actions), self.fakes.Sample(), self.fakes.Tokenizer()

        class Workspace:
            source = 'start'

            async def run(self, command):
                self.source = self.source if command == 'look' else command
                return {'exit_code': 0, 'output': 'ok'}

            async def artifact(self):
                return self.source

        async def infer(ids, remaining):
            tokens = tokenizer.encode(actions.pop(0))
            return {'meta_info': {'output_token_logprobs': [[-.3, one, None] for one in tokens],
                                  'finish_reason': {'type': 'stop'}}}

        async def evaluate(source, metadata):
            return copy.deepcopy(sources[source])
        await self.core.run_episode(
            None, sample, tokenizer, infer, Workspace(), evaluate, evaluate_final_candidate=True, max_context=16384,
            start_kernel='start', max_turns=turns, include_progress=True, low_context_tokens=16384, max_generated_tokens=2000,
            warning_forecast=True, episode_messages='v11')
        events = sample.metadata['tirx_events']
        views = [{'where': f'evaluate {n + 1}', 'text': events[2 * n + 1]['observation']['tool_result']}
                 for n in range(len(reports))]
        warning = events[-1]['observation']['episode_progress'].get('budget_warning')
        record = self.compaction.verified_record(
            sample.metadata, None, tools=[], turns_used=1, turns_total=9, generated_left=1, generated_total=2,
            compactions_used=1, compactions_total=1, tokenizer=tokenizer, limit=100000)
        best = next(line for line in record.splitlines() if line.startswith('- Best passing candidate'))
        return views + [{'where': 'budget warning', 'text': warning or ''}, {'where': 'compaction record', 'text': best}]


GPU_PASS = {'correct': True, 'eligible': True, 'latency_ms': .028, 'baseline_ms': .76, 'evaluated_by': 'gpu'}


def evaluation(raw):
    """evaluate's report for the gate's results of one kernel; None when both checks passed."""
    failed = [one for one in raw.values() if one.get('failure_kind')]
    failed.sort(key=lambda one: one['failure_kind'] in checks.NO_VERDICT_KINDS)  # a defect before a check without a verdict
    return failed and {'correct': False, 'eligible': False, 'failure_kind': failed[0]['failure_kind'],
                       'stage': failed[0].get('stage'), 'evaluated_by': 'cpu_gate', 'cpu_checks': raw} or None


# ---- check ---------------------------------------------------------------------------------------
def check_corpus(found, texts):
    """[(kernel, view, problem)] of a file of collect."""
    problems = []
    for name, one in found.items():
        facts, views = CORPUS[name], list(one['views'])
        if one.get('crash'):
            problems.append((name, 'collect', ('run', 'suspect', one['crash'][-200:], 'the check crashed')))
            continue
        report = evaluation(one['raw'])
        if report and 'file' not in facts:  # evaluate always reads kernel.py
            views.append({**texts.evaluate(report, facts['source']), 'check': 'evaluate'})
        for view in views:
            problems += [(name, view['where'], p) for p in checks.check_view(view, facts['source'], facts)]
            problems += [(name, view['where'], p) for p in checks.check_story([view], checks.expected(facts, view['check']))]
    return problems


def recorded(found):
    """The gate's results of a file of collect, small enough for recorded.json: two findings of each report, and no result
    of an error, whose text the wrapper wrote in the image."""
    kept = {}
    for name, one in found.items():
        for tool, result in one['raw'].items():
            if 'report' in result:
                report, findings = result['report'], result['report'].get('findings') or []
                report = {key: report[key] for key in ('verdict', 'summary', 'analysis_normalization') if key in report}
                report.update(findings=findings[:2], findings_total=max(result['report'].get('findings_total') or 0, len(findings)))
                kept.setdefault(name, {})[tool] = {**result, 'report': report}
    text = ',\n'.join(f'{json.dumps(name)}: {json.dumps(one, separators=(",", ":"))}' for name, one in kept.items())
    return '{' + re.sub(r'/tmp/tmp\w+/', '/workspace/', text) + '}\n'


def summary(problems, unique=True):
    seen, counts = set(), collections.Counter()
    for name, where, problem in problems:
        counts[problem[1], problem[0]] += 1
        key = (name, *problem) if unique else (name, where, *problem)
        if key not in seen:
            print(checks.show(problem, f'{name} / {where}'))
        seen.add(key)
    print(json.dumps({f'{level} {rule}': n for (level, rule), n in sorted(counts.items())}))
    return any(level == 'false' for level, _ in counts)


# ---- replay ----------------------------------------------------------------------------------------
ONLY_CHECK = re.compile(r'\s*(?:cd /workspace\s*(?:&&|;))?\s*(?:timeout \d+ )?python3? \S*harness_check\.py (\w+)[^|;&<>]*(?:2>&1)?\s*$')


NONE_CORRECT = 'No evaluated candidate is correct yet', 'none has passed yet'  # the budget warning, the record


def replay_episode(metadata, texts):
    """([(place, problem)], counts) of one stored episode."""
    problems, counts = [], collections.Counter()
    candidates = metadata.get('tirx_candidates') or []
    sources = {sha: one['source'] for sha, one in (metadata.get('tirx_drafts') or {}).items() if one.get('source')}
    sources.update({one['sha256']: one['source'] for one in candidates})
    by_id, passed = {one['id']: one for one in candidates}, []

    def unscored(one):
        return bool(one['report'].get('gpu_unchecked_pass')) and not one['report'].get('correct')

    def add(place, view, source, truth=None):
        counts['views checked'] += 1
        problems.extend((place, one) for one in checks.check_view(view, source))
        problems.extend((place, one) for one in checks.check_story([view], truth))

    def shown(place, call):
        """One tool call and its result."""
        result, action = (call.get('observation') or {}).get('tool_result'), call.get('action') or {}
        if not isinstance(result, dict):
            return
        if result.get('candidate') in by_id:
            one = by_id[result['candidate']]
            passed.extend([one['id']] if result.get('status') == 'passed' else [])
            _, blocking = texts.feedback.blocking_check(one['report'], True)
            add(f'{place} evaluate', {'where': 'evaluate', 'text': result, 'findings': texts.feedback.proven_findings(blocking)[0]},
                one['source'], 'no verdict' if unscored(one) else None)
        command, output = str((action.get('arguments') or {}).get('command') or ''), str(result.get('output') or '')
        counts['commands with a check'] += 'harness_check.py' in command
        found = checks.read_json(output)
        if 'harness_check.py' in command and not any('tool' in one for one in found):  # the model cut it: only its lines
            counts['checks printed in part'] += 1
            source = sources.get(call.get('artifact_sha256'))
            if source and set(re.findall(r'(\w+\.py)\b', command)) <= {'harness_check.py', 'kernel.py'}:
                counts['of them, lines checked'] += 1
                # The bytes are the ones after the command, which may have edited the kernel: never more than a suspicion.
                problems.extend((f'{place} output', (rule, 'suspect', quote[:160], why)) for rule, _, quote, why in
                                checks.lines_exist(output.replace('\\"', '"'), checks.Kernel(source)))
        for printed in found:
            source = sources.get(printed.get('source_sha256'))
            if 'tool' not in printed or source is None:
                counts['results of unknown bytes'] += 'tool' in printed
                continue
            progress = [one for one in output.splitlines() if one.startswith(f'{printed["tool"]} finished: ')]
            add(f'{place} {printed["tool"]}', {
                'where': printed['tool'], 'text': printed, 'progress': progress[-1:],
                'exit': result.get('exit_code') if ONLY_CHECK.match(command) else None}, source)
    for turn, event in enumerate(metadata.get('tirx_events') or [], 1):
        progress = (event.get('observation') or {}).get('episode_progress') or {}
        for call in event.get('parallel_calls') or [event]:
            shown(f'turn {turn}', call)
        if passed and NONE_CORRECT[0] in str(progress.get('budget_warning')):
            problems.append((f'turn {turn} warning', (
                'outcome', 'false', NONE_CORRECT[0], f'evaluate showed candidate {passed[-1]} as passed')))
    for number, one in enumerate(metadata.get('tirx_compactions') or [], 1):
        record = str(one.get('state') or '')
        if NONE_CORRECT[1] in record and '"status": "passed"' in record:
            problems.append((f'compaction {number} record', (
                'outcome', 'false', NONE_CORRECT[1], 'the same record holds an evaluate result with "status": "passed"')))
    # The tree's texts for the same checker reports.
    for one in candidates:
        name = f'candidate {one["id"]}, this tree'
        add(f'{name}: evaluate', texts.evaluate(one['report'], one['source']), one['source'], 'no verdict' if unscored(one) else None)
        for tool, result in (one['report'].get('cpu_checks') or {}).items():
            if isinstance(result, dict) and result.get('report') and tool in ('synccheck', 'racecheck'):
                add(f'{name}: {tool}', texts.check(tool, result, one['source']), one['source'])
    return problems, counts


def replay(options, texts):
    problems, counts = [], collections.Counter()
    for path in options.episodes:
        metadata = json.loads(Path(path).read_text())['metadata']
        found, seen = replay_episode(metadata, texts)
        name = '/'.join(Path(path).parts[-4:-1])[-46:]
        problems += [(name, place, problem) for place, problem in found]
        counts += seen
        counts['episodes'] += 1
    false = summary(problems, unique=False)
    print(json.dumps(counts))
    return false


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('collect', 'check', 'replay'):
        one = commands.add_parser(name)
        one.add_argument('--tree', type=Path, default=HERE / '../../..', help='the checkout whose messages are checked')
        if name == 'collect':
            one.add_argument('--out', type=Path)
            one.add_argument('--jobs', type=int, default=2)
            one.add_argument('--only', nargs='*')
            one.add_argument('--one', help=argparse.SUPPRESS)
        elif name == 'check':
            one.add_argument('found', type=Path)
            one.add_argument('--record', type=Path, help='also write the unit test\'s recorded.json from this file')
        else:
            one.add_argument('episodes', nargs='+')
    options = parser.parse_args(argv)
    options.tree = options.tree.resolve()
    if options.command == 'collect':
        return collect_one(options.tree, options.one) if options.one else collect(options)
    texts = Texts(options.tree)
    if options.command == 'check':
        found = json.loads(options.found.read_text())
        if options.record:
            options.record.write_text(recorded(found))
        return int(summary(check_corpus(found, texts)))
    return int(replay(options, texts))


if __name__ == '__main__':
    raise SystemExit(main())
