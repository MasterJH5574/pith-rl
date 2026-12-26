"""A task's public NumSim case: its buffers, its verdict on what a kernel wrote, and where they differ.

harness_check.py numsim simulates this case on the CPU and run_kernel.py --task-case runs it on the GPU;
both report through Case. harness_check.py synccheck and racecheck take only the case's control inputs
(control_inputs). Only the fixed case of the task's own files is here (its oracle's numsim_case()), and nothing
here grades: the GPU evaluation draws its own cases from a secret seed (task_worker.py). It uses only
failed_where(), after its verdict, for the positions (no values) of a failing case's wrong elements.

The verdict is the oracle's assess(), called as before. The detail beside it (mismatches) takes the pass
mask assess() computed from its frame, so it cannot disagree with the verdict, needs no second copy of a
tolerance, and leaves the oracle files, whose digests graded results carry, as they are.
"""
import importlib
import json
import os
from pathlib import Path
import sys
import warnings

import numpy as np

SAMPLES = 8  # mismatching elements shown per output
RANGES = 6   # index ranges shown per axis
MOST = 3     # indices with the most failures shown per axis
PARTS = 6    # outputs (or changed padding or inputs) described
# Beside this file on the GPU machine: the task's entry, as registry_entry returns it here.
SPEC = Path(__file__).with_name('public_case.json')


class CaseError(Exception):
    """The case cannot be used here or with this kernel; the message is for the caller."""


class Case:
    """buffers: [(parameter, shape, dtype, role)]; before: {parameter: array}; assess(after) -> report."""

    def __init__(self, name, buffers, before, assess):
        self.name, self.buffers, self.before, self.assess = name, buffers, before, assess
        self.names = {name: name for name, *_ in buffers}  # {the kernel's parameter: buffer} (values)

    def values(self, entry, params):
        """{parameter: array} for a kernel with these [(name, shape, dtype)], each buffer given by position with its
        shape or flattened, as the GPU evaluation accepts them. `names` then maps the kernel's names to the buffers'."""
        require_parameters(self.buffers, entry, params)
        self.names = {name: buffer for (name, *_), (buffer, *_) in zip(params, self.buffers)}
        # Copies: the simulator writes to the arrays it is given, and report() needs `before` as it was.
        return {name: self.before[self.names[name]].reshape(shape).copy() for name, shape, _ in params}

    def report(self, after, detail=True):
        """assess()'s report with the case's name and, when it failed, `mismatches`. after: {parameter:
        array} in any shape or same-size dtype; a buffer left out counts as unchanged."""
        after = {name: np.ascontiguousarray(after[name]).view(self.before[name].dtype).reshape(shape)
                 if name in after else self.before[name] for name, shape, *_ in self.buffers}
        frames = []
        with warnings.catch_warnings():
            # Warnings inside the trusted oracle (casts of NaN padding) say nothing about the kernel.
            warnings.simplefilter('ignore', RuntimeWarning)
            report = self.assess_watched(after, frames) if detail else self.assess(after)
            if detail and not report['ok']:
                try:
                    report['mismatches'] = self.mismatches(report, frames, after)
                except Exception as error:  # the detail is a courtesy: never the check's failure
                    report['mismatches_unavailable'] = f'{type(error).__name__}: {error}'[:200]
        return {**report, 'case': self.name}

    def assess_watched(self, after, frames):
        return watched(lambda: self.assess(after), frames)

    def mismatches(self, report, frames, after):
        written = [name for name, _, _, role in self.buffers if role != 'input']
        initial = []  # the same arrays of the oracle, for the buffers as they were before the launch
        try:
            self.assess_watched(self.before, initial)
        except Exception:  # an oracle that cannot read them: the detail goes without still_initial
            initial = []
        wrong, untouched = ([part for function, names, code in seen if function != 'same_bits'
                             for part in parts(names, code, written)] for seen in (frames, initial))
        same = [part[0] for part in wrong] == [part[0] for part in untouched]
        found = [difference(*part, initial=untouched[i][1] if same else None) for i, part in enumerate(wrong)]
        if report.get('padding_unchanged') is False:
            found += [padding(name, after[name], names['a'], names['b']) for function, names, _ in frames
                      if function == 'same_bits' for name in written if np.may_share_memory(after[name], names['a'])]
        if report.get('inputs_unchanged') is False:
            for name, shape, _, role in self.buffers:
                if role == 'input':
                    found.append(difference(f'{name} (input, must not change)', after[name], self.before[name],
                                            bits(after[name]) != bits(self.before[name])))
        return [part for part in found if part['failed']][:PARTS]


def failed_where(oracle, before, after, expected):
    """Where the outputs of a case the GPU evaluation already failed are wrong: `mismatches` without a value,
    since the evaluation's inputs are hidden. [] when that cannot be told; never raises, changes no verdict."""
    try:
        case = Case('', oracle.BUFFERS, before, lambda state: oracle.assess(before, state, expected))
        return [{**{key: value for key, value in part.items() if key != 'samples'},
                 'positions': [sample['index'] for sample in part['samples']]}
                for part in case.report(after).get('mismatches', [])]
    except Exception:
        return []


def require_parameters(buffers, entry, params):
    """CaseError unless a kernel with these [(name, shape, dtype)] takes the case's buffers: by position, under any
    name but that of another of the task's buffers, as the source rules have it."""
    want = [(name, tuple(shape), dtype) for name, shape, dtype, _ in buffers]
    order = [name for name, *_ in want]
    differs = '' if len(params) == len(want) else f'it has {len(params)} parameters, the task {len(want)}'
    for i, ((name, shape, dtype), (other, declared, kind)) in enumerate(zip(want, params) if not differs else (), 1):
        if other != name and other in order:
            differs = f'{other} is parameter {i} here and parameter {order.index(other) + 1} of the task'
        elif dtype != str(kind) or declared is None or tuple(declared) not in (shape, (int(np.prod(shape)),)):
            differs = (f'parameter {i}, {other}, is {kind}{list(declared) if declared is not None else " (a scalar)"} here, '
                       f'and the task\'s {name} is {dtype}{list(shape)}')
        if differs:
            break
    if differs:
        raise CaseError(f'{entry} does not have the task\'s parameters: {differs}. The task\'s, by position: '
                        + ', '.join(f'{name}: {dtype}{list(shape)}' for name, shape, dtype in want))


def watched(call, frames):
    """call(), appending (function name, its locals, its globals) of each oracle function that computes a
    verdict as it returns, and of each same_bits() as it is called, when its locals are its arguments."""
    def watch(frame, event, _):
        name = frame.f_code.co_name
        if (event == 'return' and name in ('assess', 'output_check')) or (event == 'call' and name == 'same_bits'):
            frames.append((name, dict(frame.f_locals), frame.f_globals))
    previous = sys.getprofile()
    sys.setprofile(watch)
    try:
        return call()
    finally:
        sys.setprofile(previous)


def parts(names, code, written):
    """(output, actual, expected, failed mask[, checked rows]) of each pass mask among an oracle frame's
    locals. The oracles' conventions: `ok` or `valid` over `out`/`actual`, or NAME_ok over NAME, with the
    expected values in `ref`, or in `expected` as an array or under the same (or the buffer's) name; for a
    quantized output, `ok` per block over its `codes` and `scales`."""
    def array(value):
        value = value[0] if isinstance(value, list) and value else value
        return value if isinstance(value, np.ndarray) else None

    expected = names.get('expected')
    lookup = expected if isinstance(expected, dict) else {}
    if 'codes' in names and 'scales' in names:
        want = names['reference'] if 'reference' in names else {'codes': names['ref_codes'],
                                                                 'scales': names['ref_scales']}
        canonical = names.get('canonical') or code['_canonical']  # +0 and -0 are the same code
        block = ~names['ok']
        codes, scales = (names[key].reshape(*block.shape, *([-1] if key == 'codes' else [])) for key in ('codes', 'scales'))
        target = want['codes'].reshape(codes.shape)
        yield ('codes [row, block, element in block]', codes, target,
               block[..., None] & (canonical(codes) != canonical(target)))
        yield 'scales [row, block]', scales, want['scales'], block & (scales != want['scales'])
        return
    for key, ok in names.items():
        if not (isinstance(ok, np.ndarray) and ok.dtype == bool and (key in ('ok', 'valid') or key.endswith('_ok'))):
            continue
        if key.endswith('_ok'):
            part = key[:-3]
            label, actual, wanted = f'{"/".join(written)} ({part})', array(names.get(part)), array(lookup.get(part))
        else:
            label = '/'.join(written)
            actual = array(names['out'] if 'out' in names else names.get('actual'))
            wanted = next((x for x in (array(names.get('ref')), array(expected), array(lookup.get(label)))
                           if x is not None), None)
        if actual is not None and wanted is not None and actual.shape == wanted.shape == ok.shape:
            rows = names.get('rows')
            yield (label, actual, wanted, ~ok, *([rows] if isinstance(rows, np.ndarray) and rows.dtype == bool else []))


def bits(array):
    return array.view(f'uint{8 * array.itemsize}')


def padding(name, buffer, actual, before):
    """The difference of a buffer's padding, a slice of it that the oracle compared bit for bit, at the
    buffer's own indices."""
    first, base = (array.__array_interface__['data'][0] for array in (actual, buffer))
    start = np.unravel_index((first - base) // buffer.itemsize, buffer.shape)
    part = difference(f'{name} (padding, must not change)', actual, before, bits(actual) != bits(before),
                      start=[int(i) for i in start])
    return {**part, 'shape': list(buffer.shape)}


def shown(value):
    """One element as JSON holds it: an int, a float at 7 digits, or 'nan'/'inf' as text."""
    if np.issubdtype(value.dtype, np.integer):
        return int(value)
    value = float(value)
    return float(f'{value:.7g}') if np.isfinite(value) else str(value)


def ranges(indices):
    """'0-3, 7, ...' of sorted indices, at most RANGES ranges."""
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    text = ', '.join(f'{r[0]}-{r[-1]}' if len(r) > 1 else str(r[0]) for r in runs[:RANGES])
    return text + (f', ... ({len(runs) - RANGES} more ranges)' if len(runs) > RANGES else '')


def along_axes(mask, real, most=False):
    """For each axis, at which of its indices `mask` holds; real: each axis's indices in the output. most: also the
    indices with the most failures."""
    axes = []
    for axis in range(mask.ndim):
        counts = mask.sum(axis=tuple(a for a in range(mask.ndim) if a != axis))
        hit = np.flatnonzero(counts)
        entry = {'axis': axis, 'indices_failing': len(hit), 'of': len(counts), 'indices': ranges(real[axis][hit])}
        if most and counts[hit].min() != counts[hit].max():
            top = hit[np.argsort(-counts[hit], kind='stable')[:MOST]]
            entry['most_failures'] = [{'index': int(real[axis][i]), 'failed': int(counts[i])} for i in top]
        axes.append(entry)
    return axes


HELD = 'each was either not written or written with the value it already held'
HELD_NAN = 'they were NaN before it, so each was either not written or written as NaN'
HELD_FILL = 'most likely not written, or computed from an output or padding element that was not written'


def unwritten(values):
    """Where the values are the NaN that outputs begin with (task_worker.UNWRITTEN), also in a wider type that an oracle
    converted them to, which keeps the payload."""
    from task_worker import UNWRITTEN
    mask = np.zeros(values.shape, bool)
    for name, code in UNWRITTEN.items() if values.dtype.kind not in 'iub' else ():
        import ml_dtypes
        dtype = np.dtype(getattr(ml_dtypes, name, name))
        if dtype == values.dtype or dtype.itemsize < values.itemsize:
            mask |= bits(values) == bits(np.array([code], f'uint{8 * dtype.itemsize}').view(dtype).astype(values.dtype))
    return mask


def held(values):
    """What it means that elements with these values hold the same bits as before the launch. In general the bits cannot
    tell a kernel that wrote nothing from one that wrote them again: outputs began with the NaN that kernels compute, and
    an episode whose kernel computed NaN everywhere read that nothing was written. A kernel computes `unwritten` only by
    chance (random bits), but in NumSim a sum keeps the payload of a NaN it reads, also from the padding of a state buffer."""
    if unwritten(values).all():
        return HELD_FILL
    return HELD_NAN if values.dtype.kind not in 'iub' and np.isnan(values).all() else HELD


def difference(output, actual, expected, failed, rows=None, start=None, initial=None):
    """The bounded description of one output's failed elements: how many, which indices of each axis they
    lie on, and SAMPLES of them evenly spaced over the failed ones in index order. rows: the mask of the
    output's rows that are checked, when the arrays hold only those. start: the arrays' first index in the
    output, when they are a slice of it. initial: `actual` before the launch; `still_initial` then counts the
    failed elements that hold the same bits as then, says what that means (held) and where they are unless it is
    all of them, and `written_as_nan` those that are NaN now with other bits than the `unwritten` ones they began with."""
    start = start or [0] * failed.ndim
    axis0 = np.arange(failed.shape[0]) + start[0] if rows is None else np.flatnonzero(rows)
    flat = np.flatnonzero(failed)
    result = {'output': output, 'shape': [len(axis0) if rows is None else len(rows), *failed.shape[1:]],
              'failed': len(flat), 'checked': int(failed.size), 'axes': [], 'samples': []}
    if not len(flat):
        return result
    real = [axis0, *(np.arange(size) + first for size, first in zip(failed.shape[1:], start[1:]))]
    result['axes'] = along_axes(failed, real, most=True)
    if initial is not None and initial.shape == actual.shape and initial.dtype == actual.dtype:
        def some(mask):
            return {'elements': int(mask.sum())}, {} if (mask == failed).all() else {'axes': [
                {'axis': axis['axis'], 'indices_holding': axis['indices_failing'], 'of': axis['of'],
                 'indices': axis['indices']} for axis in along_axes(mask, real)]}
        same = bits(actual) == bits(initial)
        kept = failed & same
        if kept.any():
            count, where = some(kept)
            result['still_initial'] = {**count, 'meaning': held(actual[kept]), **where}
        if actual.dtype.kind not in 'iub':
            wrote_nan = failed & ~same & np.isnan(actual) & unwritten(initial)
            if wrote_nan.any():
                count, where = some(wrote_nan)
                result['written_as_nan'] = {**count, **where}
    for at in flat[np.unique(np.linspace(0, len(flat) - 1, SAMPLES).astype('int64'))]:
        index = np.unravel_index(at, failed.shape)
        values = [shown(array[index]) for array in (actual, expected)]
        if values[0] == values[1]:  # they differ only in their bits (NaN payloads, the sign of 0)
            values = [f'{value} (bits {int(bits(array[index])):#x})' for value, array in zip(values, (actual, expected))]
        result['samples'].append({'index': [int(axis0[index[0]]), *(int(i) + s for i, s in zip(index[1:], start[1:]))],
                                  'actual': values[0], 'expected': values[1]})
    return result


# ---- the cases ------------------------------------------------------------------------------------

def registry_buffers(entry, oracle):
    return [(name, *rest) for name, (_, *rest) in zip(entry['parameters'], oracle.BUFFERS, strict=True)]


def output_names(entry, parameters):
    """Those of a kernel's parameter names whose buffers the task has the kernel write: its outputs and the ones it updates."""
    oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
    return [name for name, (*_, role) in zip(parameters, registry_buffers(entry, oracle), strict=True) if role != 'input']


def registry_case(entry):
    """The case of a task ({'parameters', 'oracle': {'module'}}): its oracle's numsim_case(), the
    buffers filled as the GPU worker fills them."""
    from task_worker import initial_state
    oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        name, inputs = oracle.numsim_case()
        expected = oracle.reference(inputs)
        state = initial_state(oracle, inputs, expected)
    buffers = registry_buffers(entry, oracle)
    names = {buffer: parameter for (buffer, *_), (parameter, *_) in zip(oracle.BUFFERS, buffers)}

    def assess(after):
        return oracle.assess(state, {buffer: after[names[buffer]] for buffer in state}, expected)
    return Case(name, buffers, {names[buffer]: array for buffer, array in state.items()}, assess)


# A last short input of synccheck, for a task whose CHECK_INPUTS end long before its buffers do (harness_check.at_buffer_end).
# On 384 of 4,096 tokens a row read past the last token's is still inside its buffer: three GDN prefill kernels read past K
# or Q and passed. The last 24 tokens are the last partial chunk of the third sequence (1,048 tokens) for a chunk of any
# power of two up to 1,024; its start equals CU's modulo 128 and the other two sequences are empty. Kept here and not in the
# oracles, whose digests the calibrations and the start kernels' records name.
# Not seen: an access past the end that needs a whole chunk before the last one.
END_INPUTS = {task: {'CU_SEQLENS': (4072, 4072, 4072, 4096)} for task in ('gdn_prefill', 'kda_prefill')}


def control_inputs(entry, dtypes, short=False):
    """[(position, buffer, array)] of a registry task's control inputs, every input of one of these dtypes, as its
    public case holds them: what synccheck and racecheck run a kernel on, beside zeros in every other buffer.
    short: the smaller values its oracle sets for those checks (CHECK_INPUTS) instead, or with 'end' those of END_INPUTS; []
    for a task without."""
    oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
    control = [(i, name, dtype) for i, (name, _, dtype, role) in enumerate(oracle.BUFFERS)
               if role != 'output' and dtype in dtypes]
    if short:
        inputs = END_INPUTS.get(entry.get('entry')) if short == 'end' else getattr(oracle, 'CHECK_INPUTS', None)
        if inputs is None:
            return []
    elif control:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            _, inputs = oracle.numsim_case()
    return [(i, entry['parameters'][i], np.ascontiguousarray(inputs[name], dtype=dtype)) for i, name, dtype in control]


def task_entry():
    """This machine's task, as registry_case takes it: SPEC beside this file, else the sandbox's TIRX_TASK."""
    if SPEC.is_file():
        return json.loads(SPEC.read_text())
    from harness_check import registry_task
    return registry_task()


def check_parameters(entry, name, params):
    """CaseError unless the task's case can run on the kernel `name` with these parameters; the case is
    not made for it."""
    oracle = importlib.import_module(entry['oracle']['module'].removesuffix('.py'))
    require_parameters(registry_buffers(entry, oracle), name, params)
