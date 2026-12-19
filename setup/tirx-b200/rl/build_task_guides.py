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

# The v12i shared text, with <ENTRY> for the entry name. Parsing requires each guide to match it. BOUNDARY's
# method list is exploration_contract.METHODS, as FORMS's is (test_task_guides checks both).
KNOWLEDGE_BASE = '''## Knowledge base

- `/opt/tirx-docs/tirx-wiki/SKILL.md` and its `references/INDEX.md`.
- Actual PTX ISA: `/opt/tirx-docs/tirx-wiki/references/manuals/ptx_isa.rst`.
- TIRx-lite guide and public kernel patterns:
  `/opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/`.
- Installed, executable API source: `/opt/venv/lib/python3.12/site-packages/tirx_kernels/`.
- API index (every accepted txl, txl.ptx and T name): `/opt/tirx-docs/TIRX_API_INDEX.md`.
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
correctness for this task. Make targeted edits to existing files, for example
with a short Python script, rather than regenerating hundreds of unchanged
lines inside a JSON tool argument. Inspect changed lines and run a
trace/compile check immediately after editing, before making further changes.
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
Dump writes `/workspace/kernel.cuda` and `/workspace/kernel.ptx`; inspect narrow
sections with rg/sed. These commands have no GPU access. `evaluate` separately
runs trusted CPU checks and then the isolated kcoral GPU
correctness/timing worker; a defect found by a CPU check fails the kernel. Model-issued checks and evaluator checks are logged
separately. Submit ends the episode; it does not evaluate.
'''

BOUNDARY = '''The authoring boundary accepts the imports `from tvm_tirx.script import tirx as T`,
`from tvm_tirx.backend.cuda.layout import mma_shared_layout`,
`from tvm_tirx.backend.cuda.lang import SMEMPool`, or
`import tirx_kernels.tirx_lite as txl`; one decorated <ENTRY>; module-level constants;
declarative DSL calls, local buffer operations and undecorated DSL helpers.
Module-level assignments must bind names, not tuples (`M, N = 1, 2` is refused),
to constants: literals, tuples, lists, sets and dicts of constants, arithmetic
and bitwise operators on constants, earlier module-level constants and
`txl.SwizzleMode` members. Kernel source may not use `while` statements, `lambda`,
`class`, `try`/`raise`, `del`, `global`/`nonlocal`, set or dict comprehensions,
generator expressions, names starting with `__` or attributes starting with `_`.
Calls are limited to `T.*` and `txl.*` (including `txl.ptx[...]`), helpers
defined in the file, `mma_shared_layout`, `SMEMPool`, `range`, `min`, `max`,
`int`, `float`, `len`, `enumerate`, `zip`, `reversed`, `abs`, `divmod`, `any`,
`all`, `sum`, `round`, the offset function returned by `.encode`, and the methods
`.alloc`, `.arrive`, `.commit`, `.encode`, `.init`, `.mma_desc`, `.move_base_to`,
`.offset_of`, `.permute`, `.ptr_to`, `.rearrange`, `.reinterpret`, `.reshape`,
`.scope`, `.slice`, `.view`, `.wait`, `.role`, `.register_scope`, `.worker`,
`.remote_view`, `.emit`, `.advance`, `.run_scheduler`, `.advance_coords`,
`.consume`, `.consume_wg`, `.mark_done_if_drained`, `.valid`, `.reset`,
`.astype`, `.equal`, `.same_as`, `.m8n8`, `.m8n8x4`, `.add_16B_offset`,
`.make_lo_uniform`, `.of`, `.warpgroup`, `.next_tile`, `.next_tile_stride`,
`.update_current_m_n_idx` and `.alloc_tcgen05_mma_AB`; other methods are refused,
but for a list's `.append` and `.extend` on a name every assignment of which is a
list display or comprehension. Assignments may target new local names, tuples of
them, and subscripts of the output or of local buffers: imports, parameters, the
entry and helpers cannot be rebound, inputs cannot be written, and attributes
cannot be assigned. The source is at most 100 KB. For custom inline kernels, host
I/O, arbitrary imports and external/packed calls are unsupported. Native factory
submissions use the separate ABI below.
'''

ABI_FORMS = '''Supported imports are `from tvm_tirx.script import tirx as T`,
`import tirx_kernels.tirx_lite as txl`, and the documented shared-layout helper.
Literal constants and native DSL helpers are supported. The evaluator compiles
one native kernel; production Python tensor computation and arbitrary host
callbacks are unsupported. CPU Torch is available for diagnostic prototypes.
'''

PROBE = '''## Diagnostic probe and failure feedback

`python /opt/harness_check.py probe /workspace/kernel.py` runs dump/compilation,
synccheck, racecheck, then one NumSim case, stopping at the first failure.
It prints one JSON object, also saved as `/workspace/probe-report.json`: `status`,
`stage` and `failure_kind` at the top level, and each step's own result under
`report.steps` (`dump`, `synccheck`, `racecheck`, `numsim`); the steps after the
first failure are absent. A single check prints its result with `report` when it
ran, or with `error` when it stopped.
Use a small standalone candidate to isolate an API or layout question. A passing
probe is CPU evidence only; `evaluate` remains the full task GPU test.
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
IR. GPU compilation always uses your original function. A CPU check that is
unsupported or does not finish does not block evaluate, whose GPU tests decide;
compilation alone cannot establish safety. Review-level findings do not block it
by themselves; a finding that proves a defect does.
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
- Inline form: a module-level `def <SIGNATURE>` decorated with `@txl.kernel()` or `@T.function`.
  Other functions are undecorated helpers that run while it is traced. Module-level assignments
  bind names, not tuples, to literals, earlier constants, `txl.SwizzleMode` members, and containers
  or arithmetic and bitwise operations of them.
- Factory form: no module-level `def <ENTRY>`, but one module-level assignment `<ENTRY> = make(...)`,
  where `make` is any function defined in the file (written `native_factory(...)` elsewhere; it is
  not a library function). It runs on import, traces a nested `@txl.kernel()` or `@T.function`
  kernel with the parameters above and returns that Kernel or Function, which the evaluator compiles.

Both forms accept only the imports `from tvm_tirx.script import tirx as T`, `import
tirx_kernels.tirx_lite as txl`, `from tvm_tirx.backend.cuda.layout import mma_shared_layout` and
`from tvm_tirx.backend.cuda.lang import SMEMPool`, at module level. Calls are limited to `T.*` and
`txl.*`, file functions, `mma_shared_layout`, `SMEMPool`, the builtins range, min, max, int, float,
len, enumerate, zip, reversed, abs, divmod, any, all, sum and round, the offset function `.encode`
returns, and the methods .alloc .arrive .commit .encode .init .mma_desc .move_base_to .offset_of
.permute .ptr_to .rearrange .reinterpret .reshape .scope .slice .view .wait .role .register_scope
.worker .remote_view .emit .advance .run_scheduler .advance_coords .consume .consume_wg
.mark_done_if_drained .valid .reset .astype .equal .same_as .m8n8 .m8n8x4 .add_16B_offset
.make_lo_uniform .of .warpgroup .next_tile .next_tile_stride .update_current_m_n_idx
.alloc_tcgen05_mma_AB, and `.append`/`.extend` on names bound only to lists. The factory form also
accepts `tuple`, `list`, `str`, `bool`, assignments to a function's `__annotations__`, and one host
call, `T.call_packed("runtime.cuTensorMapEncodeTiled", ...)` (or `txl.call_packed`) with that
literal first argument. Refused: `while`, `lambda`, `class`, `try`/`raise`, `del`,
`global`/`nonlocal`, `async`, set/dict comprehensions, generator expressions, names starting with
`__` and attributes with `_`, rebinding an import, and the attributes `macro`, `compile`, `jit`,
`extern`, `call_extern`, `call_intrin`, `llvm_intrin`, `call_cpacked` and `call_packed`. In the
inline form, other assignments target new local names, tuples of them, or subscripts of `<OUTPUT>`
or of local buffers; parameters, imports, the entry and helpers cannot be rebound; helper names are
distinct and unreserved. The source is at most 100 KB, a literal `__all__` is accepted.
'''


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
