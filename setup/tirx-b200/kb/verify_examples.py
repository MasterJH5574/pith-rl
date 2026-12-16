"""Verify the instruction examples (kb/instruction_examples): CPU checks in the sandbox image, or a GPU run.

usage, inside the sandbox image (CPU):  python verify_examples.py cpu  EXAMPLES_DIR  OUT.json
       on the judge (GPU, embedded):    python verify_examples.py gpu  EXAMPLES_DIR  OUT.json

cpu: per example, the sandbox source contract (factory_contract.validate with the example's entry and
parameters), trace (load_kernel), compile for sm_100a and dump (tirx_harness.dump_kernel, as
harness_check dump), synccheck and racecheck on the form harness_check checks (checked_loop_form,
normalize_for_checks from /opt), then NumSim on concrete inputs against a NumPy expectation.
gpu: per example, trace, compile for sm_100a, run once on the device with the same inputs and
compare with the same expectation. Outputs must match exactly (the inputs make every result exact).
"""
import importlib.util
import json
from pathlib import Path
import sys
import traceback

try:
    import numpy as np
except ImportError:  # the torch-free unit test reads EXAMPLES only
    np = None


def bf16_bits(values):
    """uint16 BF16 bits of float32 values that BF16 represents exactly."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    assert not (bits & 0xFFFF).any(), 'value not exact in BF16'
    return (bits >> 16).astype(np.uint16)


def bf16_value(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def small(rng, shape):
    """Values k / 4 with |k| <= 8: exact in BF16, and sums of 16 products are exact in FP32."""
    return rng.integers(-8, 9, size=shape).astype(np.float32) / 4


def case_mma(rng):
    a, b = bf16_bits(small(rng, (16, 16))), bf16_bits(small(rng, (8, 16)))
    return {'A': a, 'B': b, 'C': np.full((16, 8), np.nan, np.float32)}, \
        {'C': bf16_value(a) @ bf16_value(b).T}


def case_ldmatrix(rng):
    m = bf16_bits(np.arange(256, dtype=np.float32).reshape(16, 16))
    expected = np.zeros((32, 4), np.uint32)
    for lane in range(32):
        for i in range(4):
            block = m[8 * (i % 2):8 * (i % 2) + 8, 8 * (i // 2):8 * (i // 2) + 8]
            lo, hi = block[lane // 4, 2 * (lane % 4)], block[lane // 4, 2 * (lane % 4) + 1]
            expected[lane, i] = int(lo) | (int(hi) << 16)
    return {'M': m, 'OUT': np.full((32, 4), 0xDEADBEEF, np.uint32)}, {'OUT': expected}


def case_cp_async(rng):
    x = rng.standard_normal(256).astype(np.float32)
    return {'X': x, 'Y': np.full(256, np.nan, np.float32)}, {'Y': x.reshape(64, 4)[::-1].reshape(256).copy()}


def case_tma(rng):
    x = rng.standard_normal((64, 64)).astype(np.float32)
    return {'X': x, 'Y': np.full((16, 32), np.nan, np.float32)}, {'Y': x[16:32, 32:64].copy()}


def case_tcgen05(rng):
    a, b = bf16_bits(small(rng, (128, 16))), bf16_bits(small(rng, (128, 16)))
    return {'A': a, 'B': b, 'D': np.full((128, 128), np.nan, np.float32)}, \
        {'D': bf16_value(a) @ bf16_value(b).T}


def e4m3_bits(values):
    """E4M3 bytes of float32 values that E4M3 represents exactly as normal numbers (or zero)."""
    values = np.asarray(values, np.float32)
    mantissa, exponent = np.frexp(np.abs(values))      # |x| = (2 m) * 2^(e - 1), 2 m in [1, 2)
    fraction = (2 * mantissa - 1) * 8
    assert (fraction == np.round(fraction)).all(), 'value not exact in E4M3'
    field = np.where(values == 0, 0, ((exponent - 1 + 7) << 3) | fraction.astype(np.int64))
    assert ((values == 0) | ((field >> 3) >= 1)).all(), 'value is subnormal in E4M3'
    return (field | np.where(values < 0, 0x80, 0)).astype(np.uint8)


def case_block_scale(rng):
    """Elements k / 2 with |k| <= 4 and scale exponents in [-3, 3]: every product and sum is exact."""
    a, b = rng.integers(-4, 5, size=(128, 32)) / 2, rng.integers(-4, 5, size=(64, 32)) / 2
    ea, eb = rng.integers(-3, 4, size=128), rng.integers(-3, 4, size=64)
    expected = ((a * 2.0 ** ea[:, None]) @ (b * 2.0 ** eb[:, None]).T).astype(np.float32)
    return {'A': e4m3_bits(a), 'B': e4m3_bits(b), 'SFA': (ea + 127).astype(np.uint8),
            'SFB': (eb + 127).astype(np.uint8), 'D': np.full((128, 64), np.nan, np.float32)}, {'D': expected}


def case_tmem_round_trip(rng):
    a, b = bf16_bits(small(rng, (128, 16))), bf16_bits(small(rng, (32, 16)))
    return {'A': a, 'B': b, 'D': np.full((128, 32), np.nan, np.float32)}, \
        {'D': bf16_value(a) @ bf16_value(b).T}


# file: (entry, parameters, case)
EXAMPLES = {
    'mma_sync_tile.py': ('mma_tile', ('A', 'B', 'C'), case_mma),
    'ldmatrix_x4.py': ('ldmatrix_x4', ('M', 'OUT'), case_ldmatrix),
    'cp_async_mbarrier.py': ('cp_async_chunks', ('X', 'Y'), case_cp_async),
    'tma_load_box.py': ('tma_box', ('X', 'Y'), case_tma),
    'tcgen05_mma_tile.py': ('tcgen05_tile', ('A', 'B', 'D'), case_tcgen05),
    'tcgen05_block_scale_tile.py': ('example_block_scaled_mma_tile', ('A', 'B', 'SFA', 'SFB', 'D'),
                                    case_block_scale),
    'tcgen05_tmem_round_trip.py': ('example_tmem_round_trip', ('A', 'B', 'D'), case_tmem_round_trip),
}


def compare(actual, expected):
    actual = np.asarray(actual).reshape(expected.shape)
    if expected.dtype == np.float32:
        actual = actual.view(np.float32) if actual.dtype != np.float32 else actual
        same = actual == expected
    else:
        same = actual.view(expected.dtype) == expected
    bad = np.argwhere(~same)
    return {'ok': bool(same.all()), 'mismatches': int(len(bad)),
            'first': [[int(i) for i in idx] for idx in bad[:3]]}


def load(path, entry):
    spec = importlib.util.spec_from_file_location('example_' + entry, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kernel = getattr(module, entry)
    return getattr(kernel, 'func', kernel)


def check_cpu(path, entry, parameters, case):
    sys.path.insert(0, '/opt')
    from factory_contract import validate, load_kernel
    from checker_compat import normalize_for_checks, checked_loop_form
    import tirx_harness
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401
    from tirx_harness.dump_kernel import dump_module
    from tirx_harness.numsim import Engine, transpile
    result = {}
    source = Path(path).read_text()
    validate(source, entry=entry, parameters=parameters)
    result['source_contract'] = 'passed'
    func = load_kernel(path, entry=entry, parameters=parameters)
    result['trace'] = 'passed'
    executable = tvm.compile(tvm.IRModule({'main': func}), target=tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'}))
    dump = dump_module(executable, ptx=True, sass=False, arch='sm_100a')
    result['compile'] = {'ok': dump.ok, 'errors': dump.errors}
    inputs, expected = case(np.random.default_rng(0))
    zeros = {name: np.zeros_like(value) for name, value in inputs.items()}
    analysis, refolded = checked_loop_form(path, source, func, entry=entry, parameters=parameters)
    normalized, _ = normalize_for_checks(analysis)
    for mode in ('synccheck', 'racecheck'):
        report = getattr(tirx_harness, mode)(normalized, dict(zeros)).to_dict()
        result[mode] = {'verdict': report.get('verdict'), 'summary': report.get('summary'),
                        'findings': report.get('findings', [])[:3]}
    run = Engine().run(transpile(normalized), dict(inputs), outputs=list(expected))
    result['numsim'] = {name: compare(run.outputs[name], value) for name, value in expected.items()}
    return result


def check_gpu(path, entry, parameters, case):
    import tvm_tirx as tvm
    import tvm_tirx.tirx  # noqa: F401
    func = load(path, entry)
    executable = tvm.compile(tvm.IRModule({'main': func}), target=tvm.target.Target({'kind': 'cuda', 'arch': 'sm_100a'}))
    dev = tvm.cuda(0)
    inputs, expected = case(np.random.default_rng(0))
    arrays = []
    for name, param in zip(parameters, func.params):
        value = inputs[name]
        dtype = str(param.dtype)
        array = tvm.runtime.empty(value.shape, dtype, dev)
        array.copyfrom(_device_value(value, dtype))
        arrays.append(array)
    executable(*arrays)
    dev.sync()
    out = {name: arrays[parameters.index(name)].numpy() for name in expected}
    return {'gpu': {name: compare(_host_value(out[name]), value) for name, value in expected.items()}}


def _device_value(value, dtype):
    if dtype == 'bfloat16':
        import ml_dtypes
        return value.view(ml_dtypes.bfloat16)
    return value


def _host_value(value):
    return value.view(np.uint16) if str(value.dtype) == 'bfloat16' else value


def main(mode, directory, output, sources=None):
    results = {}
    for name, (entry, parameters, case) in EXAMPLES.items():
        path = Path(directory) / name
        if sources is not None:
            path.write_text(sources[name])
        try:
            results[name] = (check_cpu if mode == 'cpu' else check_gpu)(str(path), entry, parameters, case)
        except Exception:
            results[name] = {'error': traceback.format_exc()[-3000:]}
        print(name, json.dumps(results[name])[:1500], flush=True)
    Path(output).write_text(json.dumps(results, indent=2))
    return results


if __name__ == '__main__':
    main(*sys.argv[1:4])
