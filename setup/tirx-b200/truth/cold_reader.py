"""Does a message lead a fresh reader to the right cause? An optional tool, not a unit test.

  python cold_reader.py FOUND --reader 'COMMAND' [--judge 'COMMAND'] [--check racecheck] [--only NAME ...]

FOUND is a file of `truth.py collect`. For each corpus kernel with a defect, COMMAND gets a prompt on stdin, that holds only
the kernel and the message, and prints an answer that ends with one JSON object (PROMPT). The reader is asked twice, with
the message and without it: a message misleads when the reader is right without it and wrong with it. Lines and outcomes
are compared with the facts of corpus.py; causes only by --judge, a command that gets JUDGE and prints yes or no. Without
it the two causes are printed for a person. This file calls nothing but the commands it is given.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checks  # noqa: E402
from corpus import CORPUS  # noqa: E402

PROMPT = '''Below is a GPU kernel written in Python with TIRx{given}. The kernel may be correct or have a defect.

kernel.py, with line numbers:
{kernel}
{message}
What is the state of this kernel, and if it has a defect, which one? Answer with one JSON object on the last line:
{{"outcome": "passed" | "failed" | "no verdict", "line": <the line to look at first, or null>, "cause": "<one sentence>"}}
"outcome" is what the check found{unknown}; "cause" is what you believe is wrong with the kernel.
'''
JUDGE = '''Two people name the defect of one GPU kernel.
A: {truth}
B: {said}
Do they mean the same defect? Answer yes or no.
'''


def prompt(source, message=None):
    numbered = '\n'.join(f'{n:4} {line}' for n, line in enumerate(source.splitlines(), 1))
    shown = '' if message is None else f'\nThe output of a check of this kernel:\n{message}\n'
    return PROMPT.format(kernel=numbered, message=shown, given='' if message is None else ' and the output of one check of it',
                         unknown=' (no check ran: answer "failed" if you see a defect)' if message is None else '')


def ask(command, text, seconds=600):
    done = subprocess.run(shlex.split(command), input=text, capture_output=True, text=True, timeout=seconds)
    if done.returncode:
        raise RuntimeError(f'{command} exited {done.returncode}: {done.stderr[-500:]}')
    return done.stdout


def answer(text):
    """The last JSON object in a reader's output, or {}."""
    found = checks.read_json('\n'.join(line.strip() for line in text.splitlines()))
    return found[-1] if found else {}


def grade(said, facts, check, judge=None):
    """What of an answer is right: {'line', 'outcome', 'cause': True, False or None where it cannot be told}."""
    kernel = checks.Kernel(facts['source'])
    lines = {kernel.line_of(text) for text in (facts.get('sites') or {}).values()}
    lines |= {kernel.line_of(text) for text in (facts.get('barriers') or {}).values()}
    cause = None
    if judge and said.get('cause'):
        words = ask(judge, JUDGE.format(truth=facts['cause'], said=said['cause'])).strip().lower().split()
        cause = bool(words) and words[0].startswith('yes')
    return {'line': said.get('line') in lines if lines else None, 'outcome': said.get('outcome') == facts['checks'][check],
            'cause': cause}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('found', type=Path)
    parser.add_argument('--reader', required=True)
    parser.add_argument('--judge')
    parser.add_argument('--check', help='only the messages of this check')
    parser.add_argument('--only', nargs='*')
    options = parser.parse_args(argv)
    misleading = asked = 0
    for name, found in json.loads(options.found.read_text()).items():
        facts = CORPUS[name]
        if options.only and name not in options.only or facts['kind'] is None:
            continue
        alone = None
        for view in found['views']:
            if facts['checks'][view['check']] == 'passed' or options.check not in (None, view['check']):
                continue
            if alone is None:
                said = answer(ask(options.reader, prompt(facts['source'])))
                alone = grade(said, facts, view['check'], options.judge)
            message = '\n'.join([json.dumps(view['text']), *view['progress'][-1:]])
            said = answer(ask(options.reader, prompt(facts['source'], message)))
            graded = grade(said, facts, view['check'], options.judge)
            wrong = [key for key in ('line', 'outcome', 'cause') if graded[key] is False]
            worse = [key for key in ('line', 'cause') if graded[key] is False and alone[key]]
            asked, misleading = asked + 1, misleading + bool(worse)
            print(('MISLEADS ' if worse else 'wrong    ' if wrong else 'right    ') + f'{name} / {view["check"]}',
                  f'wrong: {", ".join(wrong)}' if wrong else '')
            if wrong or graded['cause'] is None:
                print(f'         truth: {facts["cause"]}\n         said:  {said.get("cause")} (line {said.get("line")})')
    print(json.dumps({'messages': asked, 'misleading': misleading}))
    return int(misleading > 0)


if __name__ == '__main__':
    raise SystemExit(main())
