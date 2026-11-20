"""Trusted attention compilation, numerical testing and timing in the GPU sandbox."""
import hashlib
import json
import os
from pathlib import Path
import secrets


def main():
    import numpy as np
    import ml_dtypes
    import torch
    import tvm_tirx as tvm
    import tvm_tirx.tirx
    from gpu_timing import samples_ms, TIMER_ID, BACKENDS
    from factory_contract import load_kernel
    from attention_reference import SIZE, DIM, WINDOW, TASK_ID, reference, cases, assess
    if os.getuid() != 65534:
        raise RuntimeError('Expected isolated unprivileged worker')
    source = Path('/opt/trusted/kernel.py').read_bytes()
    identity = {'task_id':'attention_bf16_b200_causal_window_128_64_17_stable_harness_v5', 'sha256':hashlib.sha256(source).hexdigest(),
        'reference_sha256':hashlib.sha256(Path('/opt/trusted/attention_reference.py').read_bytes()).hexdigest(),
        'compiled':False,'numerically_correct':None,'correct':False,'eligible':False,
        'instruction_policy':'unrestricted','timer_id':TIMER_ID,'compiler_version':tvm.__version__,'shape':[SIZE,DIM],'window':WINDOW,
        'arch':'sm_100a','input_dtype':'bfloat16','accumulator_dtype':'float32','output_dtype':'bfloat16',
        'baseline':'Torch FP32 masked attention, BF16 output; correctness independently checked on CPU'}
    dev = tvm.cuda(0)
    try:
        fn = load_kernel('/opt/trusted/kernel.py', entry='attention', parameters=('Q','K','V','O'))
        if len(fn.params)!=4 or any(str(p.dtype)!='bfloat16' or
                [int(v) for v in p.shape] not in ([SIZE,DIM],[SIZE*DIM]) for p in fn.params):
            raise ValueError('attention requires four BF16 buffers Q,K,V,O of shape [128,64] or [8192]')
        target = tvm.target.Target({'kind':'cuda','arch':'sm_100a'})
        executable = tvm.compile(tvm.IRModule({'main':fn}),target=target)
    except Exception as exc:
        return {**identity,'failure_kind':'compile_error','error':str(exc)[-2500:]}
    cuda = '\n'.join(m.inspect_source() for m in executable.mod.imports if m.kind=='cuda')
    identity.update(compiled=True,generated_code={'candidate_cuda':cuda},
                    tensor_core_mma='tcgen05' if 'tcgen05.mma' in cuda else None)
    arrays = [tvm.runtime.empty((SIZE,DIM),'bfloat16',dev) for _ in range(4)]
    args = [a._create_view((SIZE*DIM,)) if len(p.shape)==1 else a for a,p in zip(arrays,fn.params,strict=True)]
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
    timing=samples_ms(baseline, tensors, number=50)
    return {**identity,'numerically_correct':True,'correct':True,'eligible':True,'failure_kind':None,
        'correctness_cases':reports,'input_seed':seed,'tolerance':'atol=rtol=0.01 against BF16-rounded independent oracle',
        'latency_ms':float(np.median(measured)),'baseline_ms':float(np.median(timing)),
        'timing_backends':list(BACKENDS),'candidate_samples_ms':measured,'baseline_samples_ms':timing}


if __name__=='__main__':
    print(json.dumps(main()))
