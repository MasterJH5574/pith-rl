

# --- library_probe.py: never part of a task. In a calibration checkout alone, this follows the oracle and a module part that
# defines LIBRARY = {'name', 'version', 'sha256'}, the sha256 of the file it runs, and _library(), which returns a function
# of every buffer that returns {the output buffer's name: tensor}, as torch_reference does. On the judge, the library then
# also computes every test case, judged as the kernel is, and is timed beside torch_reference, with the same timer and
# buffers. Every case's report gets 'library'; record_calibration.py --library reads them. ---
_LIBRARY = {}


def _library_run(tensors):
    if 'run' not in _LIBRARY:
        _LIBRARY['run'] = _library()
    return _LIBRARY['run'](*tensors)


_assess_kernel = assess


def assess(before, after, expected):
    import torch
    from task_worker import from_torch, to_torch
    check = _assess_kernel(before, after, expected)
    if not torch.cuda.is_available():
        return check
    try:
        output, _, dtype, _ = BUFFERS[-1]
        tensors = [to_torch(before[name], 'cuda') for name, *_ in BUFFERS]
        out = _library_run(tensors)[output]
        after = {name: from_torch(tensor, kind) for tensor, (name, _, kind, _) in zip(tensors, BUFFERS)}  # it may write inputs
        judged = _assess_kernel(before, {**after, output: from_torch(out, dtype)}, expected)
        # How much of the accepted error it uses, under the name the oracle gives it.
        found = {'ok': bool(judged['ok']), **{k: v for k, v in judged.items() if k in ('max_error_ratio', 'max_error_to_allowed')}}
    except Exception as error:
        found = {'ok': False, 'error': f'{type(error).__name__}: {error}'[:300]}
    _LIBRARY['last'] = found
    return {**check, 'library': found}


def _time_library():
    import gpu_timing
    samples_ms = gpu_timing.samples_ms

    def timed(function, args, **options):
        if function is torch_reference and _LIBRARY.get('last', {}).get('ok') and 'ms' not in _LIBRARY['last']:
            before = list(gpu_timing.BACKENDS)
            samples = samples_ms(lambda *tensors: _library_run(tensors), args, **options)
            _LIBRARY['last'].update(ms=sorted(samples)[len(samples) // 2], samples_ms=samples, source=dict(LIBRARY))
            gpu_timing.BACKENDS[:] = before
        return samples_ms(function, args, **options)
    gpu_timing.samples_ms = timed


try:
    _time_library()
except ImportError:  # the CPU checks import the oracle too, without gpu_timing
    pass
