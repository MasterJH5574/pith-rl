"""Build the registry tasks' guide variants of the knowledge-base options guide_layout and guide_factory.

Each registry task's guide (setup/tirx-b200/docs/<TASK>.md, the v12i text) is parsed into its
task-specific parts (title, introduction, the NumSim/GPU paragraph of its Submission ABI section)
and the sections every guide shares, with the task's entry and parameters substituted. Parsing is
checked by rebuilding the v12i guide byte for byte, so nothing task-specific is lost or invented.

- guide_layout: the Submission ABI and the checking tools come first, right after the introduction,
  then the knowledge base and exploring; paragraphs are wrapped at WIDTH columns instead of about 80,
  and the closing notes every guide shares (math intrinsics, rc0 API changes, the checker adapter)
  move to one notes file, CHECKER_NOTES.md, which the guide points to. The words are the v12i
  guide's, less two sentences each guide said twice. Every guide then fits the 120-line command
  output cap, so one read shows it whole.
- guide_factory: the Submission ABI states both accepted forms, inline and factory, and what each
  accepts, as the source contract (factory_contract.py, exploration_contract.py) does; it replaces
  the v12i authoring-boundary paragraph, which listed the inline rules only and named the factory as
  `native_factory(...)` without saying what that is.

usage: build_task_guides.py [--check]
Writes docs/v12j/<variant>/<GUIDE>.md for the variants guide_layout, guide_factory and
guide_factory+guide_layout, for every shape's guide of each task (<TASK>.md and, for a size variant,
its own <TASK>_<SHAPE>.md), and docs/v12j/CHECKER_NOTES.md; --check only verifies that the written
files are current.
"""
import argparse
import json
from pathlib import Path
import re
import sys

BASE = Path(__file__).resolve().parents[1]
DOCS = BASE / 'docs'
OUTPUT = DOCS / 'v12j'
LEGACY = ('gemm', 'attention')
OPTIONS = ('guide_factory', 'guide_layout')
WIDTH = 104
MAX_LINES = 120

# The v12i shared text, with <ENTRY> for the entry name. Parsing requires each guide to match it. BOUNDARY and
# FORMS's rules are rendered from exploration_contract.py (denied_routes), so the guides state its rules.
KNOWLEDGE_BASE = '''## Knowledge base

- `/opt/tirx-docs/tirx-wiki/SKILL.md` and its `references/INDEX.md`.
- Actual PTX ISA: `/opt/tirx-docs/tirx-wiki/references/manuals/ptx_isa.rst`.
- TIRx-lite guide and public kernel patterns:
  `/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/`.
- Installed, executable API source: `/opt/venv/lib/python3.12/site-packages/tirx_kernels/`.
- API index (every public txl, txl.ptx and T name): `/opt/tirx-docs/TIRX_API_INDEX.md`.
- Debug tools: `/opt/tirx-docs/tirx-debug-kernel/references/`.
- B200 engineering articles: `/opt/tirx-docs/tirx-wiki/references/blogs/colfax/`.

The TIRx-lite README
(`/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/tirx_kernels/tirx_lite/README.md`)
is the API reference for `txl`; import it in `run_command` Python as kernel source
does (`import tirx_kernels.tirx_lite as txl`). `txl.ptx` instructions are built on
attribute access and have no Python source for `inspect` to show. The debug skill
(`/opt/tirx-docs/tirx-debug-kernel/SKILL.md`) describes the check tools:
synccheck, racecheck, NumSim and dump. The PTX ISA manual documents every PTX
instruction, including the conversions between number formats. Installed
kernels call a PTX instruction as `txl.ptx.<family>.<modifiers>`, one
attribute per dot-separated part: a mnemonic of several words is one family
joined by underscores (`st.bulk` is `st_bulk`), a Python keyword takes a
trailing underscore (`and_`), and `::` is written `__` (`shared__cta`). The
subscript form takes the PTX spelling after the family name:
`txl.ptx["fence.proxy.async.shared::cta"]`, `txl.ptx["shfl_sync.bfly.b32"]`
(not `txl.ptx["shfl.sync.bfly.b32"]`).

Search the actual source tree before following a module name from a benchmark
result. `tirx_kernels/bench_suite/baseline.json` is historical performance data;
its `tirx_kernels.basic.*` names are not importable modules in this checkout.

No designated starter is preloaded in the workspace. If you use public source,
record its path and your changes in source comments.
'''

EXPLORE = '''## Explore and develop

Choose your implementation approach. The public indexes and source are
searchable. When using code from elsewhere, verify its dtype, physical layouts,
supported shapes, entry interface and dependencies against the actual task.
Successful importing or tracing at a different shape is not evidence of
correctness for this task. Make targeted edits to existing files with
`edit_file` rather than regenerating hundreds of unchanged lines. Inspect changed
lines and run a trace/compile check immediately after editing, before making
further changes.
CPU-only Torch is installed: use it in `run_command` for reference imports and
small numerical models. There is no GPU in this development container. Do not
install packages or substitute fake modules; report dependency failures.
Each command starts with an empty `/tmp`; only `/workspace` persists.
'''

TOOLS = '''## Runnable tools

Use `run_command` to invoke any of:

```
python /opt/harness_check.py synccheck /workspace/kernel.py
python /opt/harness_check.py racecheck /workspace/kernel.py
python /opt/harness_check.py dump /workspace/kernel.py
python /opt/harness_check.py numsim /workspace/kernel.py
```

Read the returned findings and repair errors. `incomplete` is not `clean`.
When NumSim's outputs differ from the expected ones, `report.mismatches` gives, for
each output, the failed elements per axis and a sample of them.
Dump writes `/workspace/kernel.cuda` and `/workspace/kernel.ptx`; inspect narrow
sections with rg/sed. These commands have no GPU access. `evaluate` separately
runs trusted CPU checks and then the isolated kcoral GPU
correctness/timing worker; a defect found by a CPU check fails the kernel. Model-issued checks and evaluator checks are logged
separately. Submit ends the episode; a kernel changed since its last evaluation is
evaluated once first.
'''

BOUNDARY = None  # render_boundary(), set below the renderer

ABI_FORMS = '''Supported imports are `from tvm_tirx.script import tirx as T`,
`import tirx_kernels.tirx_lite as txl`, and the documented shared-layout helper.
Literal constants and native DSL helpers are supported. The evaluator compiles
one native kernel; production Python tensor computation and arbitrary host
callbacks are unsupported. CPU Torch is available for diagnostic prototypes.
'''

PROBE = '''## Diagnostic probe and failure feedback

`python /opt/harness_check.py probe /workspace/kernel.py` runs `dump` (compilation),
`synccheck`, `racecheck`, then one `numsim` case, stopping at the first failure.
It prints one JSON object, also saved as `/workspace/probe-report.json`: `status`, `stage`,
`failure_kind` and the result of each step that ran under `report.steps`.
A synccheck or racecheck that stops on an error proving no defect does not end the
probe. Each result has `report`, and `reason`: why it did not pass. While it runs, stderr
names the running step and the file holds the finished ones.
For an API or layout question in a small kernel, `--entry NAME` makes
dump, synccheck, racecheck or probe (then without NumSim) check the file's
kernel NAME, whatever its parameters, not the submission. A passing probe is
CPU evidence only.
'''

NOTES = '''The CPU checks model these float32 scalar math intrinsics: `txl.exp`,
`txl.exp2`, `txl.log`, `txl.log2`, `txl.log1p`, `txl.sqrt`, `txl.rsqrt`,
`txl.tanh`, `txl.pow`, `txl.erf`, `txl.sigmoid`, `txl.fabs`, `txl.max`,
`txl.min`, `txl.Select` and `txl.if_then_else`, and the PTX math instructions
(`ex2`, `lg2`, `rcp`, `sqrt`, `rsqrt`, `tanh`, `div`, `fma`).
Unsupported CPU analysis does not establish a numerical failure. Full reports
remain on disk.
Use the installed rc0 APIs. Export `@T.function` with `T.Tensor` parameters,
then declare launch geometry with `T.device_entry(launch=T.cuda.LaunchConfig(...))`.
For TIRx-lite use `@txl.kernel()` with `txl.Tensor` parameters and an explicit
`txl.device_entry` inside the body. The former `@T.prim_func`, `T.Buffer`,
`txl.gptr` and launch arguments on `@txl.kernel` are removed in this version.
Use documented `T.cuda.cta_sync()` / PTX barriers for synchronization.

The native rc0 checker does not support vectorized For nodes yet. Our adapter
scalarizes only simple, independent stores into ordinary contiguous tensors.
It rejects opaque calls, unproved aliases and read/write overlap. Large literal
loops are refolded only when fully expanding the result reproduces the original
IR. GPU compilation always uses your original function. evaluate runs synccheck
and racecheck. If one is unsupported or does not finish there, the GPU tests still
run, but a kernel that passes them is not scored. Compilation alone cannot establish safety.
Review-level findings do not block evaluate by themselves; a finding that proves a
defect does.
GPU alignment faults return feedback. Other infrastructure errors remain distinct
from an incorrect kernel. Check generated instruction widths and pointer alignment.

A synccheck or racecheck result has a `status` (`passed` or `failed`) and the
checker's own `report.verdict`: `clean`, `review`, `error` or `incomplete`.
`review` findings are possible defects that the checker does not count as proof,
such as a read of bytes nothing wrote before it (`uninitialized_read`): by
themselves they fail neither the check nor evaluate, whose GPU tests decide.
Each one still names an access to inspect: fix it, or confirm that the access is
intended (for example padding that is read and then discarded). `incomplete`
means the analysis did not finish; it is not `clean`.
'''

# guide_factory: the Submission ABI's statement of the two accepted forms (factory_contract.validate:
# a module-level def of the entry is checked by exploration_contract.validate, anything else as a
# factory export). <ENTRY>, <PARAMETERS>, <SIGNATURE> and <OUTPUT> are the task's.
FORMS = '''## Submission ABI

Export `<ENTRY>` from `/workspace/kernel.py` in one of two forms. Its kernel takes `<PARAMETERS>`
in this order and writes only `<OUTPUT>`.
- Inline form: a module-level `def <SIGNATURE>` decorated with `@txl.kernel()` or `@T.function`; its
  parameters go by position and may have other names. Other functions are helpers that run while it is
  traced.
- Factory form: no module-level `def <ENTRY>`, but one module-level assignment `<ENTRY> = make(...)`,
  where `make` is any function defined in the file (written `native_factory(...)` elsewhere; it is
  not a library function). It runs on import, traces a nested `@txl.kernel()` or `@T.function`
  kernel with the parameters above and returns that Kernel or Function, which the evaluator compiles.

<RULES>
'''


def _contract():
    """This checkout's exploration_contract.py: the guides' contract text is rendered from its rules."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('exploration_contract_for_guides', BASE / 'exploration_contract.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _code(names):
    names = [f'`{n}`' for n in sorted(names)]
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1]


def denied_routes(compact=False):
    """The routes the source contract denies, one clause each, rendered from its rules (exploration_contract);
    compact names the contract's lists instead of spelling them out."""
    c = _contract()

    def listed(names, constant):
        return f'in its {constant}' if compact else _code(names)
    return [
        'other imports, and imports inside functions',
        'names starting with `__` and attributes starting with `_`',
        'assigning into ' + _code(c.IMPORT_NAMES) + ' or replacing library code in any other way, and writing an input',
        'class patterns in a `match`',
        'the host-call, channel and parse-later names ' + listed(c.DENIED_NAMES, 'DENIED_NAMES')
        + ', `call_cpacked*` and `*_lowered`',
        'the host routes the libraries hold ' + listed(c.HOST_LEAVES, 'HOST_LEAVES') + ', wherever read',
        'the builtins ' + _code(c.DENIED_BUILTINS) + ' and the exceptions ' + _code(c.EXIT_EXCEPTIONS),
        'the generator and coroutine attributes ' + _code(c.INTROSPECTION_ATTRIBUTES),
        'a `stream=` other than `None`',
        'inside a `@T.function`, the names ' + _code(c.PARSER_NAMES) + ' unless the file defines them',
    ]

def _wrap(text, width):
    """text wrapped at width, never inside a code span."""
    words, lines, line = re.findall(r'`[^`]*`[^ ]*|[^ ]+', text), [], ''
    for word in words:
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f'{line} {word}' if line else word
    return '\n'.join(lines + [line])


# Accepted by the contract, not named in the guides: with it, @txl.kernel() cannot read a parameter's annotation
# (harness_check.FUTURE_ANNOTATIONS).
UNLISTED_IMPORTS = {'from __future__ import annotations'}


def render_boundary():
    imports = _code(_contract().IMPORTS - UNLISTED_IMPORTS)
    return _wrap(f'The authoring boundary accepts the imports {imports}, one decorated <ENTRY> (buffers are '
                 'passed by position, so its parameters may have other names), and any other '
                 'Python but the routes /opt/exploration_contract.py denies: ' + '; '.join(denied_routes(compact=True))
                 + '. The source is at most 100 KB. Native factory submissions use the separate ABI below.', 80) + '\n'


def render_forms_rules():
    imports = _code(_contract().IMPORTS - UNLISTED_IMPORTS)
    return _wrap(f'Both forms accept only these module-level imports: {imports}. Any other Python is accepted but '
                 'the routes /opt/exploration_contract.py denies: ' + '; '.join(denied_routes(compact=True)) + '. A kernel '
                 'may encode any number of TMA tensor maps on the host, with no extra parameter: '
                 '`txl.cu_tensor_map_encode_tiled(...)`, or in the factory form '
                 '`T.call_packed("runtime.cuTensorMapEncodeTiled", ...)` (no other packed function). That form may '
                 'assign `__annotations__`. '
                 'The source is at most 100 KB; a literal `__all__` is accepted.', 100) + '\n'


BOUNDARY = render_boundary()
FORMS = FORMS.replace('<RULES>\n', render_forms_rules())

# The first sentence of every guide's NumSim/GPU paragraph; guide_layout drops it, since the checking
# tools section right beside it lists the same commands.
CHECKS_PREFIX = ('Use `python /opt/harness_check.py synccheck`, `racecheck`, `dump`, or `numsim`\n'
                 'with `/workspace/kernel.py`. ')
DUPLICATE_STARTER = 'No designated starter is preloaded in the workspace. '
# guide_layout moves the closing paragraphs every guide shares (the CPU checks' math intrinsics, the
# rc0 API changes, the checker adapter) to one notes file, mounted beside the guides.
NOTES_NAME = 'CHECKER_NOTES.md'
NOTES_PATH = f'/opt/tirx-docs/{NOTES_NAME}'
NOTES_TITLE = '# API version and CPU checker notes\n\n'


def substitute(text, entry):
    return text.replace('<ENTRY>', entry)


def guides(spec):
    """The guide files of a task's shapes: the default shape's (sandbox.docs) first, then each other
    shape's own guide (shapes.<label>.docs), once each."""
    names = [spec['sandbox']['docs']]
    for shape in spec.get('shapes', {}).values():
        if shape.get('docs') and shape['docs'] not in names:
            names.append(shape['docs'])
    return names


def parse(task, docs=None):
    """{part: text} of a registry task's v12i guide (`docs`: a shape's guide file; default the task's
    sandbox.docs); refuses a guide that is not rebuilt exactly."""
    spec = json.loads((BASE / 'tasks' / f'{task}.json').read_text())
    entry, parameters = spec['entry'], spec['parameters']
    docs = docs or spec['sandbox']['docs']
    text = (DOCS / docs).read_text()
    head = text.split('\n## Knowledge base\n', 1)[0]
    match = re.search(r'\n## Submission ABI\n\n(Export a native .*?)\n' + re.escape(ABI_FORMS) + r'\n'
                      + re.escape(CHECKS_PREFIX) + r'(.*?)\n## Diagnostic', text, re.DOTALL)
    if match is None:
        raise ValueError(f'{task}: no v12i Submission ABI section')
    parts = {'name': docs, 'entry': entry, 'parameters': parameters, 'head': head,
             'export': match.group(1) + '\n', 'checks': match.group(2)}
    if rebuild_v12i(parts) != text:
        raise ValueError(f'{task}: {parts["name"]} differs from the v12i template beyond its own parts')
    return parts


def rebuild_v12i(parts):
    return build(parts, ())


def forms(parts):
    entry, parameters = parts['entry'], parts['parameters']
    return (FORMS.replace('<SIGNATURE>', f'{entry}({", ".join(parameters)})')
            .replace('<PARAMETERS>', f'({", ".join(parameters)})').replace('<OUTPUT>', parameters[-1])
            .replace('<ENTRY>', entry))


def wrap(text, width):
    """Lines of at most `width` columns (a longer word stays whole), never breaking a `code span`."""
    words = []
    for word in text.split():
        if words and words[-1].count('`') % 2:
            words[-1] += ' ' + word
        else:
            words.append(word)
    lines = ['']
    for word in words:
        if lines[-1] and len(lines[-1]) + 1 + len(word) > width:
            lines.append(word)
        else:
            lines[-1] = (lines[-1] + ' ' + word).lstrip()
    return lines


def reflow(text):
    """Paragraphs and bullet items rewrapped at WIDTH columns; headings and code blocks unchanged."""
    out, block, fenced = [], [], False

    def flush():
        items = []
        for line in block:
            if line.startswith('- '):
                items.append(['- ', line[2:]])
            elif line.startswith('  ') and items and items[-1][0] == '- ':
                items[-1][1] += ' ' + line.strip()
            elif items and items[-1][0] == '':
                items[-1][1] += ' ' + line.strip()
            else:
                items.append(['', line.strip()])
        for prefix, words in items:
            wrapped = wrap(words, WIDTH - len(prefix))
            out.extend([prefix + wrapped[0], *(' ' * len(prefix) + line for line in wrapped[1:])])
        block.clear()

    for line in text.split('\n'):
        if line.startswith('```'):
            flush()
            fenced = not fenced
            out.append(line)
        elif fenced or line.startswith('#'):
            out.append(line)
        elif not line.strip():
            flush()
            out.append(line)
        else:
            block.append(line)
    flush()
    return '\n'.join(out)


def build(parts, options):
    """The guide of these knowledge-base options (a subset of OPTIONS; none is the v12i guide)."""
    entry = parts['entry']
    if 'guide_layout' not in options:
        if 'guide_factory' in options:
            abi = forms(parts) + '\n'
        else:
            abi = (substitute(BOUNDARY, entry) + '\n\n## Submission ABI\n\n' + parts['export'] + ABI_FORMS
                   + '\n')
        return (parts['head'] + '\n' + KNOWLEDGE_BASE + '\n' + EXPLORE + '\n' + TOOLS + '\n' + abi
                + CHECKS_PREFIX + parts['checks'] + '\n' + PROBE + '\n' + NOTES)
    # guide_layout: the interface and the checking tools first, then the knowledge base, exploring and
    # the checker notes, wrapped at WIDTH; the v12i words but for two sentences said twice.
    if 'guide_factory' in options:
        abi = forms(parts)
    else:
        abi = '## Submission ABI\n\n' + substitute(BOUNDARY, entry) + '\n' + parts['export'] + ABI_FORMS
    tools = TOOLS.replace('## Runnable tools', '## Checking tools').replace(
        '```\npython /opt/harness_check.py synccheck', '```\npython /opt/harness_check.py probe /workspace/kernel.py\n'
        'python /opt/harness_check.py synccheck')
    probe = PROBE.split('\n', 2)[2]
    knowledge = KNOWLEDGE_BASE.replace(DUPLICATE_STARTER, '').replace(
        '- Debug tools:', f'- API version and CPU checker notes: `{NOTES_PATH}`.\n- Debug tools:')
    text = (parts['head'] + '\n' + abi + '\n' + tools + '\n' + probe + '\n' + parts['checks'] + '\n'
            + knowledge + '\n' + EXPLORE)
    return reflow(text)


def notes():
    """The shared notes file of guide_layout: the v12i guides' closing paragraphs, the same in every guide."""
    return reflow(NOTES_TITLE + NOTES)


VARIANTS = (('guide_factory',), ('guide_layout',), ('guide_factory', 'guide_layout'))


def outputs():
    """{path: text} of every variant of every registry task's guide, for each of its shapes' guides
    (a size variant's guide is overlaid with its own text, not the default shape's)."""
    files = {}
    for task in json.loads((BASE / 'tasks/index.json').read_text())['tasks']:
        if task in LEGACY:
            continue
        spec = json.loads((BASE / 'tasks' / f'{task}.json').read_text())
        for parts, options in [(parse(task, docs), options) for docs in guides(spec) for options in VARIANTS]:
            text = build(parts, options)
            if 'guide_layout' in options:
                lines = len(text.splitlines())
                if lines > MAX_LINES:
                    raise ValueError(f'{task}: the {"+".join(options)} guide has {lines} lines, over {MAX_LINES}')
            files[OUTPUT / '+'.join(options) / parts['name']] = text
    files[OUTPUT / NOTES_NAME] = notes()
    return files


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    stale = []
    for path, text in outputs().items():
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(str(path.relative_to(BASE)))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if stale:
        sys.exit('Stale guide variants (run build_task_guides.py): ' + ', '.join(stale))


if __name__ == '__main__':
    main()
