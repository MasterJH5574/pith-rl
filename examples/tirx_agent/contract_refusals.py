"""Counts of source_contract refusals by rule, per episode and per run.

A refusal is a source_contract failure the model was shown:
  candidate  an evaluated candidate's report (failure_kind source_contract; its message is the
             report's error or that of the CPU check that refused it);
  tool       a tool result in an episode's events: the JSON report of harness_check.py
             ("failure_kind": "source_contract" with its "error"), its text form ("failed
             source_contract" then "<step> failed  <message>"), or the kernel probe's line ("the
             source_contract stage of harness_check probe failed: <message>"). Each distinct message
             counts once per event, so a probe report that repeats its dump step's error counts once.

rule() reduces a message to the rule it names: the line and offending code ("line N: `code`: ") are
dropped, code, callees, dotted and reserved names and the entry's signature are masked, numbers
become N, and the text ends at its first clause.
A Python parse error ("... (<unknown>, line N)") is "Python syntax error". The rule text comes from
the contract's own messages, so a reworded contract gives new rule keys rather than a wrong count.

Read only: nothing here changes an episode, a verdict or what the model sees.

usage: contract_refusals.py <run dir containing train/> [--json out.json]
"""
import argparse
import collections
import json
from pathlib import Path
import re
import sys

RULE_CHARS = 80
SYNTAX = 'Python syntax error'
_JSON_KIND = re.compile(r'"failure_kind"\s*:\s*"source_contract"')
_JSON_ERROR = re.compile(r'"error"\s*:\s*"((?:[^"\\]|\\.)*)"')
_TEXT = re.compile(r'failed source_contract\n\S+ failed\s+(.+)')
_PROBE = re.compile(r'the source_contract stage of harness_check probe failed: (.+)')


def rule(message):
    """The rule a source_contract message names (see the module docstring)."""
    text = str(message or '').strip().split('\n', 1)[0].strip()
    if not text:
        return 'unknown'
    if re.search(r'\(<unknown>, line \d+\)\s*$', text):
        return SYNTAX
    text = re.sub(r'^line \d+:\s*', '', text)
    text = re.sub(r'^`[^`]*`:\s*', '', text)
    text = re.sub(r'`[^`]*`', '`...`', text)
    text = re.sub(r'\bdef \w+\([^)]*\)', 'def <entry>(...)', text)  # the task's entry and parameters
    text = re.sub(r'\bcall \S.*?\(\.\.\.\)', 'call <name>(...)', text)  # any callee, such as (x // y).astype
    text = re.sub(r'^\w+ is reserved\b', '<name> is reserved', text)
    text = re.sub(r'\b[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+', '<name>', text)
    text = re.sub(r'\d+', 'N', text)
    text = re.split(r'\.\s|[,;:]\s| \(', text, maxsplit=1)[0].strip().rstrip('.')
    return text[:RULE_CHARS] or 'unknown'


def _strings(node):
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from _strings(value)
    elif isinstance(node, list):
        for value in node:
            yield from _strings(value)


def tool_messages(text):
    """The source_contract messages in one tool result's text."""
    found = []
    for match in _JSON_KIND.finditer(text):
        error = _JSON_ERROR.search(text, match.end())
        if error is not None:
            try:
                found.append(json.loads('"' + error.group(1) + '"'))
            except ValueError:
                found.append(error.group(1))
    found += [m.group(1) for m in _TEXT.finditer(text)]
    found += [m.group(1) for m in _PROBE.finditer(text)]
    return found


def candidate_message(report):
    """The message of a candidate report refused by the source contract, else None."""
    if (report or {}).get('failure_kind') != 'source_contract':
        return None
    if report.get('error'):
        return report['error']
    for check in (report.get('cpu_checks') or {}).values():
        if isinstance(check, dict) and check.get('failure_kind') == 'source_contract' and check.get('error'):
            return check['error']
    return ''


def episode_refusals(metadata):
    """{'candidate': Counter(rule), 'tool': Counter(rule)} of one episode's metadata."""
    counts = {'candidate': collections.Counter(), 'tool': collections.Counter()}
    for candidate in metadata.get('tirx_candidates') or []:
        message = candidate_message(candidate.get('report'))
        if message is not None:
            counts['candidate'][rule(message)] += 1
    for event in metadata.get('tirx_events') or []:
        messages = set()
        for text in _strings([event.get('observation'), event.get('tool_calls')]):
            if 'source_contract' in text:
                messages.update(tool_messages(text))
        for message in messages:
            counts['tool'][rule(message)] += 1
    return counts


def summarize(per_episode):
    """The run summary of episode_refusals results: totals and counts by rule, most frequent first."""
    summary = {'episodes': 0, 'episodes_with_refusals': 0}
    totals = {'candidate': collections.Counter(), 'tool': collections.Counter()}
    for counts in per_episode:
        summary['episodes'] += 1
        summary['episodes_with_refusals'] += any(sum(c.values()) for c in counts.values())
        for source in totals:
            totals[source].update(counts[source])
    for source, counter in totals.items():
        summary[f'{source}_refusals'] = sum(counter.values())
        summary[f'{source}_by_rule'] = dict(counter.most_common())
    return summary


def run_summary(run):
    """The summary of every episode under run/train (group-*-episode-*/episode.json)."""
    per_episode, unreadable = [], []
    for path in sorted(Path(run).glob('train/group-*-episode-*/episode.json')):
        try:
            per_episode.append(episode_refusals(json.loads(path.read_text()).get('metadata') or {}))
        except (OSError, ValueError, AttributeError) as error:
            unreadable.append(f'{path.parent.name}: {error}')
    summary = {'run': str(run), **summarize(per_episode)}
    if unreadable:
        summary['unreadable'] = unreadable
    return summary


def line(summary):
    """One console line: totals and the most frequent rules."""
    def top(by_rule):
        return '; '.join(f'{n} {r}' for r, n in list(by_rule.items())[:5]) or '-'
    return (f"contract refusals: candidates {summary['candidate_refusals']} [{top(summary['candidate_by_rule'])}] "
            f"| tool results {summary['tool_refusals']} [{top(summary['tool_by_rule'])}] "
            f"| episodes {summary['episodes_with_refusals']}/{summary['episodes']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('run')
    parser.add_argument('--json')
    args = parser.parse_args(argv)
    summary = run_summary(args.run)
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=1) + '\n')
    print(line(summary))


if __name__ == '__main__':
    sys.exit(main())
