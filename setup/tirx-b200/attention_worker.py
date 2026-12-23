"""Trusted attention evaluation in two sandboxed steps.

``prepare`` compiles without a GPU; ``measure`` tests and times on it.
"""
import contextlib
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import sys

# Written by the prepare step; mounted read-only for the measure step.
ARTIFACTS = Path('/work/artifacts')
PREPARED = Path('/opt/artifacts')
# Set to time the Torch reference too, after the kernel (remote_executor.TIME_BASELINE_ENV; calibration only).
TIME_BASELINE_ENV = 'TIRX_TIME_BASELINE'


def prepare():
    """CPU sandbox without a GPU: compile for sm_100a and export the library."""
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from gpu_timing import TIMER_ID
    from factory_contract import library_violations, load_kernel, module_violations
    from attention_reference import SIZE, DIM, WINDOW
    if os.getuid() != 65534:
        raise RuntimeError('Expected isolated unprivileged worker')
    source = Path('/opt/trusted/kernel.py').read_bytes()
    identity = {'task_id':'attention_bf16_b200_causal_window_128_64_17_stable_harness_v8', 'sha256':hashlib.sha256(source).hexdigest(),
        'reference_sha256':hashlib.sha256(Path('/opt/trusted/attention_reference.py').read_bytes()).hexdigest(),
        'compiled':False,'numerically_correct':None,'correct':False,'eligible':False,
        'instruction_policy':'unrestricted','timer_id':TIMER_ID,'compiler_version':tvm.__version__,'shape':[SIZE,DIM],'window':WINDOW,
        'arch':'sm_100a','input_dtype':'bfloat16','accumulator_dtype':'float32','output_dtype':'bfloat16',
        'baseline':'Torch FP32 masked attention, BF16 output; correctness independently checked on CPU'}
    try:
        fn = load_kernel('/opt/trusted/kernel.py', entry='attention', parameters=('Q','K','V','O'))
        if len(fn.params)!=4 or any(str(p.dtype)!='bfloat16' or
                [int(v) for v in p.shape] not in ([SIZE,DIM],[SIZE*DIM]) for p in fn.params):
            raise ValueError('attention requires four BF16 buffers Q,K,V,O of shape [128,64] or [8192]')
        target = tvm.target.Target({'kind':'cuda','arch':'sm_100a'})
        executable = tvm.compile(tvm.IRModule({'main':fn}),target=target)
    except Exception as exc:
        return {**identity,'failure_kind':'compile_error','error':str(exc)[-2500:]}
    refused = module_violations(executable)
    if refused:
        return {**identity,'failure_kind':'source_contract','error':'\n'.join(refused)[-2500:]}
    ARTIFACTS.mkdir()
    executable.export_library(str(ARTIFACTS / 'candidate.so'))
    refused = library_violations(ARTIFACTS / 'candidate.so')
    if refused:
        shutil.rmtree(ARTIFACTS)
        return {**identity,'failure_kind':'source_contract','error':'\n'.join(refused)[-2500:]}
    cuda = '\n'.join(m.inspect_source() for m in executable.mod.imports if m.kind=='cuda')
    identity.update(compiled=True,generated_code={'candidate_cuda':cuda},
                    tensor_core_mma='tcgen05' if 'tcgen05.mma' in cuda else None)
    (ARTIFACTS / 'prepare.json').write_text(json.dumps({'identity':identity,
        'target':json.loads(json.dumps(target.export(),default=str)),
        'candidate_parameter_ranks':[len(p.shape) for p in fn.params]}))
    return {'prepared': True}


def measure():
    """GPU sandbox: load the prepared library, test correctness and time it."""
    import numpy as np
    import ml_dtypes
    import torch
    import tvm_ffi
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from tvm_tirx.codegen import Executable
    from gpu_timing import samples_ms, TIMER_ID, BACKENDS
    from attention_reference import SIZE, DIM, WINDOW, TASK_ID, reference, cases, assess
    if os.getuid() != 65534:
        raise RuntimeError('Expected isolated unprivileged worker')
    prepared = json.loads((PREPARED / 'prepare.json').read_text())
    identity = prepared['identity']
    if (identity['compiler_version'] != tvm.__version__ or identity['timer_id'] != TIMER_ID
            or identity['sha256'] != hashlib.sha256(Path('/opt/trusted/kernel.py').read_bytes()).hexdigest()):
        raise RuntimeError('Prepared artifacts do not match this evaluation')
    dev = tvm.cuda(0)
    # The compile target was resolved without a visible GPU; it must equal the one resolved here.
    target = tvm.target.Target({'kind':'cuda','arch':'sm_100a'})
    if json.loads(json.dumps(target.export(),default=str)) != prepared['target']:
        raise RuntimeError('Compile target differs between the prepare and measure sandboxes')
    # The object tvm.compile returned in the prepare step, reloaded from its export.
    executable = Executable(tvm_ffi.load_module(str(PREPARED / 'candidate.so')))
    arrays = [tvm.runtime.empty((SIZE,DIM),'bfloat16',dev) for _ in range(4)]
    args = [a._create_view((SIZE*DIM,)) if rank==1 else a for a,rank in zip(arrays,prepared['candidate_parameter_ranks'],strict=True)]
    seed = secrets.randbits(32)
    reports = []
    rows=torch.arange(SIZE,device='cuda')[:,None]
    cols=torch.arange(SIZE,device='cuda')[None,:]
    mask=(cols<=rows)&(cols>=rows-WINDOW+1)
    def baseline(q,k,v):
        scores=(q.float() @ k.float().T)/np.sqrt(DIM)
        return (torch.softmax(scores.masked_fill(~mask,-float('inf')),dim=-1) @ v.float()).to(torch.bfloat16)
    tensors = None
    for name,*raw in cases(seed):
        inputs=[x.astype(ml_dtypes.bfloat16) for x in raw]
        expected=reference(*inputs)
        tensors=[torch.as_tensor(x.astype('float32'),device='cuda').to(torch.bfloat16) for x in inputs]
        check=assess(baseline(*tensors).float().cpu().numpy(),expected)
        if not check['ok']:
            raise RuntimeError(f'Trusted Torch/CPU oracle disagreement in {name}: {check}')
        for a,x in zip(arrays[:3],inputs,strict=True):a.copyfrom(x)
        arrays[3].copyfrom(np.full((SIZE,DIM),np.nan,dtype=ml_dtypes.bfloat16))
        try:
            executable(*args);dev.sync()
            check=assess(arrays[3].numpy().astype('float32'),expected)
            unchanged=all(np.array_equal(a.numpy().view('uint16'),x.view('uint16')) for a,x in zip(arrays[:3],inputs,strict=True))
            check.update(case=name,inputs_unchanged=unchanged)
            reports.append(check)
            if not check['ok'] or not unchanged:
                return {**identity,'numerically_correct':False,'failure_kind':'correctness',
                        'case':name,'error':str(check),'correctness_cases':reports,'input_seed':seed}
        except Exception as exc:
            return {**identity,'numerically_correct':False,'failure_kind':'execution',
                    'error':str(exc)[-2500:],'case':name,'correctness_cases':reports}
    measured=samples_ms(executable, args, number=50)
    timed={}
    if os.environ.get(TIME_BASELINE_ENV) == '1':
        timing=samples_ms(baseline, tensors, number=50)
        timed={'baseline_ms':float(np.median(timing)),'baseline_samples_ms':timing}
    return {**identity,'numerically_correct':True,'correct':True,'eligible':True,'failure_kind':None,
        'correctness_cases':reports,'input_seed':seed,'tolerance':'atol=rtol=0.01 against BF16-rounded independent oracle',
        'latency_ms':float(np.median(measured)),**timed,
        'timing_backends':list(BACKENDS),'candidate_samples_ms':measured}


@contextlib.contextmanager
def kernel_output_to_stderr():
    """fd 1 pointed at stderr while entered: the prepare step loads, traces and compiles the candidate, whose
    own output (a print while tracing) would otherwise precede the step's report on stdout, which the caller
    parses whole."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def main(step=None):
    step = step or sys.argv[1]
    if step == 'prepare':
        with kernel_output_to_stderr():
            return prepare()
    if step == 'measure':
        return measure()
    raise ValueError('Unknown evaluation step')


if __name__=='__main__':
    print(json.dumps(main()))
