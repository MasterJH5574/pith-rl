"""Trusted kcoral entry points. Candidate execution is confined to a fresh bwrap.

An evaluation is one kcoral program with two runs. ``prepare_isolated`` is
declared ``cpu_only``: kcoral releases its exclusive GPU lease while it runs,
so it must not touch CUDA in this process, and its sandbox gets no GPU device.
It compiles reference and candidate for sm_100a, applies the worker's CPU-side
checks and keeps the exported libraries in this request's workspace.
``measure_isolated`` then holds the lease only to load them, test correctness
and time them, in a second sandbox that has the GPU.
"""

import time as _time

# When kcoral imported this module (under the GPU lease); with the step marks below it
# splits the request's lease_wait_ms into its two waits. All on this worker's monotonic clock.
LOADED = _time.monotonic()
ENTRIES = {'probe_worker.py', 'b200_worker.py', 'factory_worker.py', 'attention_worker.py'}
ALLOWED = {'probe_worker.py', 'b200_worker.py', 'native_reference.py',
           'harness_benchmark_common.py', 'kernel.py', 'gpu_timing.py', 'factory_worker.py', 'factory_contract.py', 'zoo_reference.py', 'exploration_contract.py', 'attention_worker.py', 'attention_reference.py'}
# What a prepare step may hand to its measure step; anything else stays in its sandbox.
ARTIFACTS = ('prepare.json', 'reference.so', 'candidate.so')
ISOLATION = 'fresh bubblewrap: unshared PID/network/user/mount; readonly runtime and sources'


def _check(files, entry):
    # These bytes come from controller-owned setup files, never model tool arguments.
    if entry not in ENTRIES:
        raise ValueError('Unknown trusted entry')
    if set(files) - ALLOWED:
        raise ValueError('Unexpected upload name')


def _runtime_paths():
    import pathlib
    import tvm_tirx as tvm
    import tvm_tirx.base
    tvm_python = pathlib.Path(tvm.__file__).parent.parent
    tvm_lib = pathlib.Path(tvm.base._LOADED_LIBS["tvm_tirx_compiler"]._name).resolve().parent
    return tvm_python, tvm_lib


def _sandboxed(files, entry, args, *, gpu, large_compile, timeout, artifacts=None):
    """Run one trusted worker in a fresh bwrap as uid 65534 under prlimit.

    Returns the worker's result and its sandbox; the caller closes the sandbox.
    """
    import os
    import sys
    import subprocess
    import resource
    from kcoral.support.sandbox import Sandbox

    tvm_python, tvm_lib = _runtime_paths()
    box = Sandbox((tvm_python, tvm_lib))
    try:
        trusted = box.root / 'trusted'
        trusted.mkdir()
        for name, source in files.items():
            (trusted / name).write_text(source)
        cpu_budget = '--cpu=850:855' if large_compile else '--cpu=90:95'
        cmd = box.command(0 if gpu else None, program=('/usr/bin/prlimit', '--as=34359738368', cpu_budget, '--fsize=1073741824', '--', sys.executable, '/opt/trusted/' + entry, *args))
        cmd[1:1] = ['--uid', '65534', '--gid', '65534']
        # Mount trusted programs and immutable input separately from writable /work.
        end = len(cmd) - 1 - cmd[::-1].index('--remount-ro')
        mounts = ['--ro-bind', str(trusted), '/opt/trusted']
        if artifacts is not None:
            mounts += ['--ro-bind', str(artifacts), '/opt/artifacts']
        cmd[end:end] = mounts
        # Inherit only CUDA selection and required loader paths, never credentials.
        env = {k:os.environ[k] for k in ('PATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES') if k in os.environ}
        env['OMP_NUM_THREADS']='2'; env['OPENBLAS_NUM_THREADS']='2'
        # CPU time of the reaped sandbox tree. RLIMIT_CPU counts system time, which
        # includes direct page reclaim under host memory pressure; report both parts.
        import time
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        started = time.monotonic()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        elapsed = time.monotonic() - started
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        return {'exit_code':proc.returncode, 'stdout':proc.stdout, 'stderr':proc.stderr,
                'worker_cpu_seconds':{'user':round(after.ru_utime-before.ru_utime, 3),
                                      'system':round(after.ru_stime-before.ru_stime, 3)},
                'wall_seconds':round(elapsed, 3),
                'trusted_paths':[str(tvm_python),str(tvm_lib)]}, box
    except BaseException:
        box.close()
        raise


def _source_hashes(files):
    import hashlib
    return {k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()}


def _device_uuid():
    import torch
    return str(torch.cuda.get_device_properties(0).uuid)


def execute_isolated(files, entry, gpu=True, large_compile=False):
    """One sandboxed worker that holds the GPU lease throughout (operator probes)."""
    _check(files, entry)
    result, box = _sandboxed(files, entry, (), gpu=gpu, large_compile=large_compile,
                             timeout=875 if large_compile else 120)
    box.close()
    del result['wall_seconds']
    return {**result, 'isolation':ISOLATION, 'device_uuid':_device_uuid(),
            'source_hashes':_source_hashes(files)}


def _copy_artifacts(source, destination):
    """Copy regular files the prepare sandbox exported, never following its links."""
    import hashlib
    import os
    import stat
    digests = {}
    for name in ARTIFACTS:
        try:
            fd = os.open(source / name, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            continue
        with os.fdopen(fd, 'rb') as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise RuntimeError('Prepared artifact is not a regular file: ' + name)
            data = handle.read()
        (destination / name).write_bytes(data)
        digests[name] = hashlib.sha256(data).hexdigest()
    return digests


def prepare_isolated(files, entry, large_compile=False):
    """cpu_only step: compile and check off the GPU lease; must never call CUDA here."""
    import json
    import pathlib
    import shutil
    import tempfile
    _check(files, entry)
    started = _time.monotonic()
    result, box = _sandboxed(files, entry, ('prepare',), gpu=False, large_compile=large_compile,
                             timeout=875 if large_compile else 120)
    try:
        # The request workspace outlives this run and is cleared by kcoral afterwards.
        artifacts = pathlib.Path(tempfile.mkdtemp(prefix='tirx-prepared-'))
        try:
            digests = _copy_artifacts(box.workspace / 'artifacts', artifacts) if result['exit_code'] == 0 else {}
        except BaseException:
            shutil.rmtree(artifacts, ignore_errors=True)
            raise
    finally:
        box.close()
    try:
        ready = result['exit_code'] == 0 and json.loads(result['stdout']) == {'prepared': True}
    except ValueError:
        ready = False
    if not ready or 'prepare.json' not in digests:
        # A verdict (or a failure) from the prepare step is the evaluation's answer.
        shutil.rmtree(artifacts, ignore_errors=True)
        artifacts, digests, ready = None, {}, False
    return {**result, 'ready':ready, 'artifacts':None if artifacts is None else str(artifacts),
            'artifact_sha256':digests, 'large_compile':large_compile,
            'source_hashes':_source_hashes(files), 'marks':{'module':LOADED, 'prepare':[started, _time.monotonic()]}}


def measure_isolated(files, entry, prepared):
    """GPU step: load the prepared libraries, then test and time them as before."""
    import hashlib
    import json
    import pathlib
    import shutil
    started = _time.monotonic()
    _check(files, entry)
    if prepared['source_hashes'] != _source_hashes(files):
        raise RuntimeError('Prepare and measure steps received different sources')
    steps = {'prepare': {k: prepared[k] for k in ('exit_code', 'worker_cpu_seconds', 'wall_seconds')}}
    marks = {**prepared['marks'], 'measure':[started]}
    envelope = {'isolation':ISOLATION, 'trusted_paths':prepared['trusted_paths'],
                'source_hashes':prepared['source_hashes'], 'steps':steps, 'marks':marks}
    if not prepared['ready']:
        stdout = prepared['stdout']
        if prepared['exit_code'] == 0:
            # A verdict before any GPU work. The worker leaves the GPU's identity
            # fields empty in the prepare sandbox; fill those it declared.
            try:
                report = json.loads(stdout)
            except ValueError:
                report = None
            if isinstance(report, dict) and report.get('device', 0) is None:
                import tvm_tirx as tvm
                device = tvm.cuda(0)  # what the single worker reported, read the same way
                report['device'] = device.device_name
                report['compute_capability'] = device.compute_version
                stdout = json.dumps(report)
        device_uuid = _device_uuid()
        marks['measure'].append(_time.monotonic())
        return {**envelope, 'worker_step':'prepare', 'exit_code':prepared['exit_code'], 'stdout':stdout,
                'stderr':prepared['stderr'], 'worker_cpu_seconds':prepared['worker_cpu_seconds'],
                'device_uuid':device_uuid}
    artifacts = pathlib.Path(prepared['artifacts'])
    try:
        for name, digest in prepared['artifact_sha256'].items():
            if hashlib.sha256((artifacts / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Prepared artifact changed between steps: ' + name)
        # One wall-clock budget for the worker's own work, as for a single worker.
        budget = 875 if prepared['large_compile'] else 120
        result, box = _sandboxed(files, entry, ('measure',), gpu=True, large_compile=prepared['large_compile'],
                                 timeout=max(1.0, budget - prepared['wall_seconds']), artifacts=artifacts)
        box.close()
    finally:
        shutil.rmtree(artifacts, ignore_errors=True)
    steps['measure'] = {k: result[k] for k in ('exit_code', 'worker_cpu_seconds', 'wall_seconds')}
    device_uuid = _device_uuid()
    marks['measure'].append(_time.monotonic())
    return {**envelope, 'worker_step':'measure', 'exit_code':result['exit_code'], 'stdout':result['stdout'],
            'stderr':prepared['stderr'] + result['stderr'], 'worker_cpu_seconds':result['worker_cpu_seconds'],
            'device_uuid':device_uuid}
