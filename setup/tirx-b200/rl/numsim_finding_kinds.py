"""numsim_finding_kinds.py <tirx_harness/numsim dir>: every kind the NumSim checkers name, as a sorted JSON list.

The names the engine's kind functions return (executor.rs engine_error_kind and synchronization_error_kind,
the tcgen, TMEM and setmaxnreg kind names, synccheck's protocol kind functions), the "kind" items its
Python bridges set (findings, and also their effect and limit sub-objects), and the kinds every Python
module of numsim gives a dict (checker_report.py, checker_runner.py, value_analysis.py, ...). The CPU gate's classification
(harness_check.finding_class) must place each of them; examples/tirx_agent/testdata/numsim_kinds.json is
this list for the harness the image pins, and test_harness_messages checks it against the lists.
Regenerate it after a harness bump: python numsim_finding_kinds.py <harness>/tools/src/tirx_harness/numsim.
"""
import json
import re
import sys
from pathlib import Path

FUNCS = {
    'executor.rs': ['engine_error_kind', 'synchronization_error_kind'],
    'tcgen.rs': ['name'], 'setmaxnreg.rs': ['name'],
    'native_analysis/synccheck/sync_check_python.rs': ['causality_error_kind',
        'cluster_barrier_error_kind', 'mbarrier_error_kind', 'named_barrier_error_kind'],
}
LIT = re.compile(r'"([a-z][a-z0-9_]*)"')


def code(path):
    text = path.read_text()
    cut = text.find('#[cfg(test)]\nmod tests')
    return text if cut < 0 else text[:cut]


def bodies(text, name):
    for m in re.finditer(r'fn ' + re.escape(name) + r'\b[^{;]*\{', text):
        depth, i = 1, m.end()
        while depth:
            depth += {'{': 1, '}': -1}.get(text[i], 0)
            i += 1
        yield text[m.end():i]


def finding_kinds(root):
    """The sorted finding kinds of the NumSim checker at root (tirx_harness/numsim)."""
    root = Path(root)
    src = root / 'engine-rs/src'
    kinds = set()
    for rel, names in FUNCS.items():
        text = code(src / rel)
        for name in names:
            found = [k for body in bodies(text, name) for k in LIT.findall(body)]
            assert found, (rel, name)
            kinds.update(found)
    for path in sorted(src.rglob('*.rs')):
        text = code(path)
        for m in re.finditer(r'set_item\(\s*"kind",\s*', text):
            depth, i = 1, m.end()
            while depth:
                depth += {'(': 1, ')': -1}.get(text[i], 0)
                i += 1
            kinds.update(LIT.findall(text[m.end():i - 1]))
    for path in sorted(root.rglob('*.py')):
        if 'test' in path.name:
            continue
        text = path.read_text()
        kinds.update(re.findall(r'get\("kind", "([a-z_]+)"\)', text))
        kinds.update(re.findall(r'add\(\s*"(?:error|review|incomplete)",\s*"([a-z_]+)"', text))
        kinds.update(re.findall(r'"kind": "([a-z_]+)"', text))
        kinds.update(k for s in re.findall(r'kind not in \{([^}]*)\}', text) for k in LIT.findall(s))
        kinds.update(re.findall(r'^\s*"(native_execution_error|analysis_incomplete|native_advisory_untyped)",$', text, re.M))
    return sorted(kinds)


def error_types(root):
    """The types of the engine's errors (error_types! in executor.rs), sorted."""
    text = (Path(root) / 'engine-rs/src/executor.rs').read_text()
    return sorted(re.findall(r'^    \w+ => "([a-z_]+)",$', text[text.index('\nerror_types! {'):].split('\n}', 1)[0], re.M))


if __name__ == '__main__':
    # numsim_finding_kinds.py NUMSIM [types]: testdata/numsim_kinds.json, or testdata/numsim_error_types.json
    print(json.dumps((error_types if sys.argv[2:] == ['types'] else finding_kinds)(sys.argv[1]), indent=0))
