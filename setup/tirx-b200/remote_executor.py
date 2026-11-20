"""Trusted kcoral entry point. Candidate execution is confined to a fresh bwrap."""

def execute_isolated(files, entry, gpu=True, large_compile=False):
    import os
    import sys
    import subprocess
    import pathlib
    import tvm_tirx as tvm
    import tvm_tirx.base
    import hashlib
    import torch
    from kcoral.support.sandbox import Sandbox

    # These bytes come from controller-owned setup files, never model tool arguments.
    if entry not in {'probe_worker.py', 'b200_worker.py', 'factory_worker.py', 'attention_worker.py'}:
        raise ValueError('Unknown trusted entry')
    allowed = {'probe_worker.py', 'b200_worker.py', 'native_reference.py',
               'harness_benchmark_common.py', 'kernel.py', 'gpu_timing.py', 'factory_worker.py', 'factory_contract.py', 'zoo_reference.py', 'exploration_contract.py', 'attention_worker.py', 'attention_reference.py'}
    if set(files) - allowed:
        raise ValueError('Unexpected upload name')
    tvm_python = pathlib.Path(tvm.__file__).parent.parent
    tvm_lib = pathlib.Path(tvm.base._LOADED_LIBS["tvm_tirx_compiler"]._name).resolve().parent
    box = Sandbox((tvm_python, tvm_lib))
    try:
        trusted = box.root / 'trusted'
        trusted.mkdir()
        for name, source in files.items():
            (trusted / name).write_text(source)
        cpu_budget = '--cpu=850:855' if large_compile else '--cpu=90:95'
        cmd = box.command(0 if gpu else None, program=('/usr/bin/prlimit', '--as=34359738368', cpu_budget, '--fsize=1073741824', '--', sys.executable, '/opt/trusted/' + entry))
        cmd[1:1] = ['--uid', '65534', '--gid', '65534']
        # Mount trusted programs and immutable input separately from writable /work.
        end = len(cmd) - 1 - cmd[::-1].index('--remount-ro')
        cmd[end:end] = ['--ro-bind', str(trusted), '/opt/trusted']
        # Inherit only CUDA selection and required loader paths, never credentials.
        env = {k:os.environ[k] for k in ('PATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES') if k in os.environ}
        env['OMP_NUM_THREADS']='2'; env['OPENBLAS_NUM_THREADS']='2'
        # CPU time of the reaped sandbox tree. RLIMIT_CPU counts system time, which
        # includes direct page reclaim under host memory pressure; report both parts.
        import resource
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=875 if large_compile else 120)
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        return {'exit_code':proc.returncode, 'stdout':proc.stdout, 'stderr':proc.stderr,
                'worker_cpu_seconds':{'user':round(after.ru_utime-before.ru_utime, 3),
                                      'system':round(after.ru_stime-before.ru_stime, 3)},
                'isolation':'fresh bubblewrap: unshared PID/network/user/mount; readonly runtime and sources',
                'trusted_paths':[str(tvm_python),str(tvm_lib)],
                'device_uuid':str(torch.cuda.get_device_properties(0).uuid),
                'source_hashes':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}}
    finally:
        box.close()
