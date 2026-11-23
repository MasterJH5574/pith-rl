"""One-time check of the MXFP8 and NVFP4 CPU oracles against FlashInfer's real quantize kernels.

Uploaded as a kcoral module by rl/crosscheck_quant_oracles.py and run on the B200 judge (in the
kcoral worker, with the GPU lease), where flashinfer is installed. Nothing here grades a candidate.

For every oracle case (``cases(seed)`` for each seed), FlashInfer quantizes X on the GPU with the
linear (non-swizzled) scale layout; its codes and scales are packed into the task's Q buffer and
given to the oracle's own ``assess``. The oracles were written to accept exactly the rounding
decisions FlashInfer's approximate reciprocals can move, so every case must pass. Each case also
records whether FlashInfer matches the oracle's exact (as-is) result byte for byte. When a case
fails, the NVFP4 check also tries the other nibble order, to tell a packing assumption from a
numerical disagreement.

FlashInfer API assumed (flashinfer 0.6.17 source; the judge has 0.6.18):
- ``flashinfer.mxfp8_quantize(input, is_sf_swizzled_layout=False)`` -> (x_q float8_e4m3fn [M, K],
  sf uint8, M*K/32 UE8M0 scales, row-major);
- ``flashinfer.fp4_quantize(input, global_scale, sf_vec_size=16, sf_use_ue8m0=False,
  is_sf_swizzled_layout=False)`` -> (x_q uint8 [M, K/2], element 2j in the low nibble;
  sf [M, K/16] E4M3 scales, row-major), with q = e2m1(x * global_scale / sf).
The sizes are checked and any API error is reported, never guessed around.
"""


def _to_uint8(tensor):
    import torch
    return tensor.contiguous().view(torch.uint8).reshape(-1).cpu().numpy()


def mxfp8(fi, oracle, inputs, device):
    import numpy as np
    from task_worker import to_torch
    quantize = getattr(fi, 'mxfp8_quantize', None) or fi.quantization.mxfp8_quantize
    codes, scales = quantize(to_torch(inputs['X'], device), is_sf_swizzled_layout=False)
    codes, scales = _to_uint8(codes), _to_uint8(scales)
    if codes.size != oracle.T * oracle.D or scales.size != oracle.T * oracle.SCALES:
        raise RuntimeError(f'mxfp8_quantize returned {codes.size} codes and {scales.size} scales; '
                           f'expected {oracle.T * oracle.D} and {oracle.T * oracle.SCALES}')
    return np.concatenate([codes, scales])


def nvfp4(fi, oracle, inputs, device):
    import numpy as np
    from task_worker import to_torch
    quantize = getattr(fi, 'fp4_quantize', None) or fi.quantization.fp4_quantize
    codes, scales = quantize(to_torch(inputs['X'], device), to_torch(inputs['G'], device), sf_vec_size=16,
                             sf_use_ue8m0=False, is_sf_swizzled_layout=False)
    codes, scales = _to_uint8(codes), _to_uint8(scales)
    if codes.size != oracle.DATA or scales.size != oracle.T * oracle.SCALES:
        raise RuntimeError(f'fp4_quantize returned {codes.size} code bytes and {scales.size} scales; '
                           f'expected {oracle.DATA} and {oracle.T * oracle.SCALES}')
    return np.concatenate([codes, scales])


TASKS = {'mxfp8_quantize': ('mxfp8_reference', mxfp8), 'nvfp4_quantize': ('nvfp4_reference', nvfp4)}
SMALL = (bool, int, float, str, type(None))


def _summary(check):
    """The JSON-sized part of an assess() result."""
    return {k: v for k, v in check.items() if isinstance(v, SMALL)}


def check_task(fi, task, seeds, device):
    import importlib
    import numpy as np
    from task_worker import initial_state
    module, run = TASKS[task]
    oracle = importlib.import_module(module)
    rows = []
    for seed in seeds:
        for name, inputs in oracle.cases(seed):
            expected = oracle.reference(inputs)
            before = initial_state(oracle, inputs, expected)
            row = {'case': name, 'seed': seed}
            try:
                q = run(fi, oracle, inputs, device)
            except Exception as error:  # an API mismatch is evidence, not a crash
                rows.append({**row, 'ok': False, 'error': f'{type(error).__name__}: {error}'[-2000:]})
                continue
            exact = (oracle.pack(*expected['as_is']) if task == 'mxfp8_quantize'
                     else oracle.pack(expected['as_is']['codes'], expected['as_is']['scales']))
            check = oracle.assess(before, {**before, 'Q': q}, expected)
            row.update(ok=bool(check['ok']), exact=bool(np.array_equal(q, exact)),
                       differing_bytes=int((q != exact).sum()), assess=_summary(check))
            if not check['ok'] and task == 'nvfp4_quantize':
                data = q[:oracle.DATA]
                swapped = np.concatenate([((data & 0x0F) << 4) | (data >> 4), q[oracle.DATA:]]).astype(np.uint8)
                row['ok_with_swapped_nibbles'] = bool(oracle.assess(before, {**before, 'Q': swapped}, expected)['ok'])
            rows.append(row)
    return {'oracle': module, 'cases': rows, 'passed': all(r['ok'] for r in rows),
            'exact_cases': sum(bool(r.get('exact')) for r in rows), 'total_cases': len(rows)}


def crosscheck(files, seeds=(0, 1, 2), device='cuda', flashinfer=None):
    """{task: per-case results} for both oracles; ``files`` are the oracle sources by file name."""
    import importlib
    import shutil
    import sys
    import tempfile
    from pathlib import Path
    directory = tempfile.mkdtemp(prefix='tirx-oracle-crosscheck-')
    for name, source in files.items():
        Path(directory, name).write_text(source)
    sys.path.insert(0, directory)
    try:
        import torch
        fi = flashinfer if flashinfer is not None else importlib.import_module('flashinfer')
        result = {'flashinfer_version': getattr(fi, '__version__', None), 'torch': torch.__version__,
                  'device': torch.cuda.get_device_name(0) if device == 'cuda' else device,
                  'seeds': list(seeds), 'tasks': {}}
        for task in TASKS:
            result['tasks'][task] = check_task(fi, task, seeds, device)
        result['passed'] = all(t['passed'] for t in result['tasks'].values())
        return result
    finally:
        sys.path.remove(directory)
        for module in ('task_worker', 'oracle_common', 'quant_formats', 'mxfp8_reference', 'nvfp4_reference'):
            sys.modules.pop(module, None)
        shutil.rmtree(directory, ignore_errors=True)
