"""Trusted kcoral entry points. Candidate execution is confined to a fresh bwrap.

An evaluation is one kcoral program. The client has already run the worker's
``prepare`` step (compile for sm_100a, source contract, CPU-side checks) in its
own CPU sandbox and uploads the exported libraries as files, which releases the
GPU lease. Two runs then measure them in one fresh sandbox that has the GPU:
``prepare_measure`` (declared ``cpu_only``, so without the lease) verifies the
uploads, starts the sandbox and lets ``measure_launcher.py`` import the runtime;
``measure_prepared`` (under the lease) tells it to go and collects the report.
``measure_isolated`` is the same measure as a single GPU run, and what
``measure_prepared`` runs if the launcher is gone before go.

A staged measure (manifest ``staged``, registry entries only) also moves the measure's own CPU work
out of the lease: the launcher derives every test case (seed, inputs, float64 reference, initial
buffers; staged_measure.plan) before ``ready``, so ``measure_prepared`` holds the lease only to load,
run, check and time.
"""

import re
import time as _time

# When kcoral imported this module (under the GPU lease); with the measure marks it splits the
# request's lease hold. All on this worker's monotonic clock.
LOADED = _time.monotonic()
# The registry tasks' judge entries (setup/tirx-b200/tasks: each shape's worker) and their trusted
# files. This file is uploaded with every request and imports nothing of ours, so the lists are
# spelled out; test_registry_sandbox.py requires them to match the registry.
REGISTRY_ENTRIES = {'gemm_worker.py', 'gemm_1024_worker.py', 'gemm_2048_worker.py',
                    'silu_and_mul_worker.py', 'add_rmsnorm_worker.py', 'mxfp8_quantize_worker.py',
                    'nvfp4_quantize_worker.py', 'gdn_decode_worker.py', 'grouped_fp8_gemm_worker.py',
                    'gqa_window_attention_worker.py', 'gqa_causal_prefill_worker.py',
                    'gqa_prefill_d256_worker.py', 'paged_gqa_decode_worker.py', 'gemm_mlp_worker.py',
                    'fp8_blockwise_gemm_worker.py', 'gemm_swiglu_worker.py', 'gemv_decode_worker.py', 'grouped_gemm_worker.py',
                    'gdn_verify_worker.py', 'gdn_prefill_worker.py', 'kda_decode_worker.py',
                    'kda_prefill_worker.py', 'mxfp8_gemm_worker.py', 'nvfp4_gemm_worker.py',
                    'gemm_bf16_nvfp4_worker.py', 'gemm_bf16_nvfp4_m128_n17920_k5120_worker.py',
                    'gemm_bf16_fp8_worker.py',
                    'top_k_varlen_worker.py',
                    'paged_gqa_decode_fp8kv_worker.py',
                    'mla_decode_worker.py',
                    'gqa_varlen_prefill_worker.py',
                    'rope_kv_append_worker.py',
                    'video_qkv_projection_worker.py',
                    'attention_residual_worker.py',
                    'attention_residual_m2048_k2_h7168_worker.py',
                    'causal_conv_silu_worker.py',
                    'causal_conv_silu_n2048_t4096_c5376_w4_worker.py',
                    'block_sparse_attention_worker.py',
                    'block_sparse_attention_t16380_h4_d128_worker.py',
                    'top_k_top_p_worker.py',
                    'moe_routing_worker.py',
                    'gemm_mlp_m128_n14336_k4096_worker.py', 'gemv_decode_m16_n4096_k14336_worker.py',
                    'silu_and_mul_t512_d14336_worker.py', 'add_rmsnorm_t768_d7168_worker.py',
                    'mxfp8_quantize_t512_d14336_worker.py', 'nvfp4_quantize_t512_d14336_worker.py',
                    'paged_gqa_decode_b64_hq32_hkv8_d128_p16_worker.py',
                    'gqa_window_attention_s8192_hq4_hkv1_d256_w512_worker.py', 'grouped_mxfp8_gemm_worker.py'}
REGISTRY_FILES = {'gemm_oracle.py', 'gemm_reference.py', 'gemm_1024_reference.py', 'gemm_2048_reference.py',
                  'task_worker.py', 'oracle_common.py', 'quant_formats.py', 'silu_mul_reference.py',
                  'add_rmsnorm_reference.py', 'mxfp8_reference.py', 'nvfp4_reference.py', 'gdn_decode_reference.py',
                  'grouped_fp8_gemm_reference.py', 'attention_oracle.py', 'gqa_window_attention_reference.py',
                  'gqa_causal_prefill_reference.py', 'gqa_prefill_d256_reference.py', 'paged_gqa_decode_reference.py',
                  'gemm_mlp_reference.py', 'fp8_blockwise_gemm_reference.py', 'gemm_swiglu_reference.py',
                  'gemv_decode_reference.py', 'grouped_gemm_reference.py',
                  'gdn_verify_reference.py', 'gdn_prefill_reference.py', 'kda_decode_reference.py',
                  'kda_prefill_reference.py', 'block_scaled_gemm.py', 'mxfp8_gemm_reference.py', 'nvfp4_gemm_reference.py',
                  'compressed_weight_gemm.py', 'gemm_bf16_nvfp4_reference.py',
                  'gemm_bf16_nvfp4_m128_n17920_k5120_reference.py',
                  'gemm_bf16_fp8_reference.py',
                  'top_k_varlen_reference.py',
                  'paged_gqa_decode_fp8kv_reference.py',
                  'mla_decode_reference.py',
                  'gqa_varlen_prefill_reference.py',
                  'rope_kv_append_reference.py',
                  'video_qkv_projection_reference.py',
                  'attention_residual_reference.py',
                  'attention_residual_m2048_k2_h7168_reference.py',
                  'causal_conv_silu_reference.py',
                  'causal_conv_silu_n2048_t4096_c5376_w4_reference.py',
                  'block_sparse_attention_reference.py',
                  'block_sparse_attention_t16380_h4_d128_reference.py',
                  'top_k_top_p_reference.py',
                  'moe_routing_reference.py',
                  'gemm_mlp_m128_n14336_k4096_reference.py', 'gemv_decode_m16_n4096_k14336_reference.py',
                  'silu_and_mul_t512_d14336_reference.py', 'add_rmsnorm_t768_d7168_reference.py',
                  'mxfp8_quantize_t512_d14336_reference.py', 'nvfp4_quantize_t512_d14336_reference.py',
                  'paged_gqa_decode_b64_hq32_hkv8_d128_p16_reference.py',
                  'gqa_window_attention_s8192_hq4_hkv1_d256_w512_reference.py', 'grouped_mxfp8_gemm_reference.py'}
ENTRIES = {'probe_worker.py'} | REGISTRY_ENTRIES
# Runs an entry's measure step in the split measure; never an entry itself.
LAUNCHER = 'measure_launcher.py'
# The staged measure of a registry entry, which the launcher imports (measure_launcher.STAGED).
STAGED = 'staged_measure.py'
ALLOWED = {'probe_worker.py',
           'harness_benchmark_common.py', 'kernel.py', 'gpu_timing.py', 'factory_contract.py', 'zoo_reference.py', 'exploration_contract.py',
           'public_case.py', 'endless_iteration.py', LAUNCHER, STAGED} | REGISTRY_ENTRIES | REGISTRY_FILES
# What a prepare step may hand to its measure step; anything else stays in its sandbox.
ARTIFACTS = ('prepare.json', 'candidate.so')
# Where the client uploads them, relative to the request workspace.
UPLOADS = 'prepared'

ISOLATION = 'fresh bubblewrap: unshared PID/network/user/mount; readonly runtime and sources'
# Split measure: seconds from launch to the launcher's ready line (startup and imports only;
# the measure keeps its own budget from go), and how long the launcher waits for go before it
# exits by itself (it only sleeps in select). kcoral does not bound the lease wait between the
# runs, so this is far above any seen; a launcher gone before go falls back to a single run.
READY_TIMEOUT = 120
GO_TIMEOUT = 7200
# A staged measure's launcher also derives the test cases before ready (staged_measure.plan): CPU work
# the measure's usual wall budget (_budget, 240 s) covered under the lease, so the wait for ready
# gets that much on top of the startup's.
PLAN_TIMEOUT = 240
# A registry entry is the generated one-line file of its shape (task_registry generated_files); the
# staged measure runs the oracle it names, as that line would, and nothing else.
_REGISTRY_ENTRY = re.compile(r"import json\nfrom task_worker import main\nprint\(json\.dumps\(main\('([A-Za-z_][A-Za-z0-9_]*)'\)\)\)\n")


def staged_oracle(files, entry):
    """The oracle module a registry entry's measure runs, for the staged measure; ValueError if the
    entry or its files are not a registry task's (only those have a staged measure)."""
    match = _REGISTRY_ENTRY.fullmatch(files.get(entry, '')) if entry in REGISTRY_ENTRIES else None
    if match is None:
        raise ValueError('The staged measure needs a registry task entry')
    if not {STAGED, 'task_worker.py', match.group(1) + '.py'} <= set(files):
        raise ValueError('The staged measure needs its module, task_worker.py and the oracle')
    return match.group(1)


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


def _children():
    """Every child of this process, from all threads, including zombies."""
    import pathlib
    found = set()
    for task in pathlib.Path('/proc/self/task').iterdir():
        try:
            found.update(map(int, (task / 'children').read_text().split()))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return found


# How long _reap_new_children waits for the bwrap namespace init. The init exits only once every
# process of its namespace has, and a CUDA process can take tens of seconds to tear down on the
# shared B200 host: of 711 requests on 2026-12-12, all but five reaped within 0.35 s, but the two
# that kcoral failed at teardown needed about 12 s and 41 s (v12glc 5399099.795, v12i
# 5399099.830). kcoral waits for that tree without bound while holding the GPU lease, so waiting
# here costs no lease time; it only keeps kcoral from discarding the result.
REAP_GRACE_SECONDS = 2.0
REAP_LIMIT_SECONDS = 90.0


def _reap_new_children(existing, grace=REAP_GRACE_SECONDS, limit=REAP_LIMIT_SECONDS):
    """Wait for every child not in ``existing``: SIGKILL those left after ``grace`` seconds, then
    keep reaping until ``limit`` seconds in all. Returns the seconds spent; never blocks."""
    import os
    import signal
    import time
    started = time.monotonic()
    deadline, killed = started + grace, False
    while True:
        pending = _children() - existing
        for pid in pending:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
        pending = _children() - existing
        if not pending:
            return time.monotonic() - started
        if time.monotonic() >= deadline:
            if killed:
                return time.monotonic() - started  # kcoral still sees it and retires this worker
            for pid in pending:
                try:
                    os.kill(pid, signal.SIGKILL)  # our unreaped child: its PID cannot be reused
                except ProcessLookupError:
                    pass
            # A killed namespace init exits only after the rest of its namespace.
            deadline, killed = max(time.monotonic(), started + limit), True
        time.sleep(0.005)


# Every sandbox's environment beyond CUDA selection and loader paths. NUMPY_MADVISE_HUGEPAGE=0: on the
# judge host (catalyst-fleet1, 2026-12-17 08:20-08:40Z and from 20Z) other tenants left no free or
# unfragmented memory; THP is madvise with defrag madvise and numpy asks for huge pages for its large
# arrays, so each such fault ran synchronous compaction that failed 94% of the time: 150-430 us of
# system time per minor fault against 3-6 us, and workers in the CPU-only trusted_plan (float64
# reference) reached the 210 s CPU cap with ~4 s user and ~210 s system. Off, numpy's arrays take 4 KiB
# pages and never compact. Results and timing are unchanged: the arrays keep their bytes, and the
# candidate and the baseline are timed on the GPU (gpu_timing: CUPTI or CUDA events on Torch CUDA
# tensors), never through a numpy array.
SANDBOX_ENV = {'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'NUMPY_MADVISE_HUGEPAGE': '0'}


# Memory-pressure evidence of each measure sandbox (recorded only; nothing reads it to classify yet).
# On 2026-12-17 the judge host (catalyst-fleet1) ran short of free and unfragmented memory, and judge
# workers spent ~210 s of system time in page faults that ran synchronous compaction (150-430 us per
# fault against 3-6 us). The sandbox's own fault count and system time per fault come from its rusage.
# Nothing narrower than the judge container is readable on that host (2026-12-18 probe: delay accounting
# and schedstats off, taskstats refused unprivileged, the container's cgroup read-only and undelegated),
# so the container cgroup's PSI and memory events are the closest stall evidence, and the host-wide
# vmstat and PSI only support it: they describe the host, not this sandbox.
# The host-wide counters kept from /proc/vmstat (allocstall_<zone> summed as allocstall): direct
# compaction stalls and failures, and direct reclaim. Readable without root.
VMSTAT_COUNTERS = ('compact_stall', 'compact_fail', 'pgscan_direct')


# The judge's memory.events counters kept (the container cgroup's): reclaim above memory.high, allocations
# that hit memory.max, and OOM kills.
CGROUP_EVENTS = ('high', 'max', 'oom', 'oom_kill')


def _pressure_totals(path):
    """The cumulative stall microseconds ('some', 'full') of a PSI file."""
    totals = {}
    with open(path) as stream:
        for line in stream:
            kind, *fields = line.split()
            for field in fields:
                key, _, value = field.partition('=')
                if key == 'total':
                    totals[kind] = int(value)
    return totals


def _own_cgroup():
    """This process's cgroup v2 directory (/proc/self/cgroup '0::<path>' under /sys/fs/cgroup). The
    sandboxes are its children and stay in it (none is moved), so its files cover them; in the judge
    container (2026-12-18 probe) it is the container's cgroup, read-only, with no delegated subtree, so
    it is the narrowest scope there is: the judge's own processes, not just one sandbox's."""
    with open('/proc/self/cgroup') as stream:
        for line in stream:
            if line.startswith('0::'):
                return '/sys/fs/cgroup' + line[3:].strip().rstrip('/')
    raise OSError('no cgroup v2 entry')


def _host_memory():
    """One reading of the memory-pressure counters this executor can read without privileges:
    monotonic seconds ('at'); host-wide, the /proc/vmstat counters (VMSTAT_COUNTERS, allocstall) and the
    PSI memory stall microseconds ('psi_us': some, full); for its own cgroup (_own_cgroup), its PSI
    ('cgroup_psi_us'), memory.events (CGROUP_EVENTS, 'cgroup_events') and memory.current/memory.max bytes
    ('cgroup_memory'; max None when unlimited). All are read here, outside the sandboxes, which cannot
    write any of them. A source that cannot be read or parsed is left out; never raises."""
    reading = {'at': _time.monotonic()}
    try:
        counters = {}
        with open('/proc/vmstat') as stream:
            for line in stream:
                name, _, value = line.partition(' ')
                if name in VMSTAT_COUNTERS:
                    counters[name] = int(value)
                elif name == 'allocstall' or name.startswith('allocstall_'):
                    counters['allocstall'] = counters.get('allocstall', 0) + int(value)
        if counters:
            reading['vmstat'] = counters
    except (OSError, ValueError):
        pass
    try:
        reading['psi_us'] = _pressure_totals('/proc/pressure/memory') or None
    except (OSError, ValueError):
        pass
    try:
        cgroup = _own_cgroup()
    except (OSError, ValueError):
        cgroup = None
    if cgroup is not None:
        try:
            reading['cgroup_psi_us'] = _pressure_totals(cgroup + '/memory.pressure') or None
        except (OSError, ValueError):
            pass
        try:
            events = {}
            with open(cgroup + '/memory.events') as stream:
                for line in stream:
                    name, _, value = line.partition(' ')
                    if name in CGROUP_EVENTS:
                        events[name] = int(value)
            reading['cgroup_events'] = events or None
        except (OSError, ValueError):
            pass
        try:
            memory = {}
            with open(cgroup + '/memory.current') as stream:
                memory['current'] = int(stream.read())
            with open(cgroup + '/memory.max') as stream:
                text = stream.read().strip()
                memory['max'] = None if text == 'max' else int(text)
            reading['cgroup_memory'] = memory
        except (OSError, ValueError):
            pass
    return {key: value for key, value in reading.items() if value is not None or key == 'at'}


# The readings kept as deltas over a sandbox's window: host-wide vmstat and PSI, the cgroup's PSI and events.
DELTA_PARTS = ('vmstat', 'psi_us', 'cgroup_psi_us', 'cgroup_events')


class _MemoryWindow:
    """The host's memory-pressure counters over the time a sandbox ran, as deltas.

    ``start``/``stop`` bracket each stretch the sandbox works (a single run; or launch to ready and
    go to exit in the split measure, so the wait for the GPU lease between them is not counted). A
    source missing from any reading is left out of the result, as is a counter missing from any."""

    def __init__(self):
        self.begin, self.seconds, self.parts, self.missing, self.memory = None, 0.0, {}, set(), None

    def start(self):
        self.begin = _host_memory()

    def stop(self):
        if self.begin is None:
            return
        begin, self.begin = self.begin, None
        end = _host_memory()
        self.seconds += end['at'] - begin['at']
        if 'cgroup_memory' in end:
            self.memory = end['cgroup_memory']  # the last reading's, not a delta
        for part in DELTA_PARTS:
            before, after = begin.get(part), end.get(part)
            if before is None or after is None:
                self.missing.add(part)
                continue
            total = self.parts.get(part)
            keys = before.keys() & after.keys() & (total.keys() if total is not None else before.keys())
            self.parts[part] = {key: (total or {}).get(key, 0) + max(0, after[key] - before[key])
                                for key in sorted(keys)}

    def evidence(self, faults):
        """The worker result's memory_pressure: the sandbox tree's page faults (``faults``: minflt,
        majflt and system seconds, from its rusage), its system microseconds per minor fault, the
        deltas over the window (window_seconds; DELTA_PARTS) and the cgroup's memory at its end."""
        found = {'minflt': faults['minflt'], 'majflt': faults['majflt'], 'window_seconds': round(self.seconds, 3)}
        if faults['minflt'] > 0:
            found['system_us_per_fault'] = round(faults['system'] * 1e6 / faults['minflt'], 3)
        for part, values in self.parts.items():
            if part not in self.missing and values:
                found[part] = values
        if self.memory:
            found['cgroup_memory'] = self.memory
        return found


def _faults(before, after):
    """The page faults and system seconds between two RUSAGE_CHILDREN readings."""
    return {'minflt': after.ru_minflt - before.ru_minflt, 'majflt': after.ru_majflt - before.ru_majflt,
            'system': after.ru_stime - before.ru_stime}


class _ReapedSandboxTree:
    """Adopt and reap the bwrap PID-namespace init, so a request leaves no child behind.

    With --unshare-pid, bwrap forks a namespace init that forks the program. bwrap exits
    as soon as the program reports its status and never waits for that init, so the init
    (killed by --die-with-parent, so a zombie) is reparented to the nearest child subreaper:
    kcoral's worker supervisor, which then reports a leftover child and retires the worker
    after every request. While this is entered this process is the subreaper, the init is
    reparented here, and leaving reaps it. Nothing inside the sandbox changes.
    """

    def __enter__(self):
        import ctypes
        self._libc = ctypes.CDLL(None, use_errno=True)
        previous = ctypes.c_int(0)
        self._libc.prctl(37, ctypes.byref(previous), 0, 0, 0)  # PR_GET_CHILD_SUBREAPER
        self._restore = previous.value == 0
        # PR_SET_CHILD_SUBREAPER; if refused, launch exactly as before.
        self._adopting = self._libc.prctl(36, 1, 0, 0, 0) == 0
        self._existing = _children()
        self.reap_seconds = None
        return self

    def __exit__(self, *exc):
        try:
            if self._adopting:
                self.reap_seconds = round(_reap_new_children(self._existing), 3)
        finally:
            if self._adopting and self._restore:
                self._libc.prctl(36, 0, 0, 0, 0)
        return False


def _run_reaped(cmd, env, timeout, pressure=None):
    """Run one sandbox launch; return it, its wall time and the sandbox tree's CPU time. Given a dict
    ``pressure``, also fill it with the run's memory-pressure evidence (_MemoryWindow.evidence).

    RLIMIT_CPU counts system time, which includes time spent inside the NVIDIA driver (a slow
    context setup or allocation on the judge GPU) and page reclaim; report both parts. The wall
    time ends when the launcher returns. The CPU time is read after the namespace init is reaped: RUSAGE_CHILDREN only counts waited-for
    descendants, and the sandboxed program's CPU reaches this process through that init
    (bwrap itself never waits for it), so an earlier read sees almost nothing.
    """
    import resource
    import subprocess
    import time
    window = _MemoryWindow()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    window.start()
    with _ReapedSandboxTree():
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
        elapsed = time.monotonic() - started
    window.stop()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if pressure is not None:
        pressure.update(window.evidence(_faults(before, after)))
    return proc, elapsed, {'user':round(after.ru_utime-before.ru_utime, 3),
                           'system':round(after.ru_stime-before.ru_stime, 3)}


def _cpu_limits(large_compile, seconds=None, wall=None):
    """The sandbox's RLIMIT_CPU (soft, hard). ``seconds`` (a measure budget the client set,
    _raised_cpu) puts both 30 and 25 s below it. ``wall`` (a measure's wall budget) raises the hard
    limit to 25 s below it: the soft limit stays the kernel's budget, and a registry task's measure
    moves it by phase (task_worker.CpuBudget), so our own phases are not stopped at that budget."""
    soft, hard = (850, 855) if large_compile else (90, 95)
    if seconds is not None:
        soft, hard = seconds - 30, seconds - 25
    if wall is not None:
        hard = max(hard, wall - 25)
    return soft, hard


def _sandbox_launch(files, program, *, gpu, large_compile, artifacts=None, seconds=None, wall=None, env_extra=None):
    """A fresh sandbox holding ``files``, and the command that runs ``program`` in it.

    The program runs as uid 65534 under prlimit (CPU time: _cpu_limits), with the GPU when ``gpu``,
    and SANDBOX_ENV plus ``env_extra`` in its environment.
    Returns (sandbox, command, environment, trusted_paths); the caller closes the sandbox.
    """
    import os
    import sys
    from kcoral.support.sandbox import Sandbox

    tvm_python, tvm_lib = _runtime_paths()
    box = Sandbox((tvm_python, tvm_lib))
    try:
        trusted = box.root / 'trusted'
        trusted.mkdir()
        for name, source in files.items():
            (trusted / name).write_text(source)
        cpu_budget = '--cpu=%d:%d' % _cpu_limits(large_compile, seconds, wall)
        cmd = box.command(0 if gpu else None, program=('/usr/bin/prlimit', '--as=34359738368', cpu_budget, '--fsize=1073741824', '--', sys.executable, *program))
        cmd[1:1] = ['--uid', '65534', '--gid', '65534']
        # Mount trusted programs and immutable input separately from writable /work.
        end = len(cmd) - 1 - cmd[::-1].index('--remount-ro')
        mounts = ['--ro-bind', str(trusted), '/opt/trusted']
        if artifacts is not None:
            mounts += ['--ro-bind', str(artifacts), '/opt/artifacts']
        cmd[end:end] = mounts
        # Inherit only CUDA selection and required loader paths, never credentials.
        env = {k:os.environ[k] for k in ('PATH','LD_LIBRARY_PATH','CUDA_VISIBLE_DEVICES') if k in os.environ}
        env.update(SANDBOX_ENV)
        env.update(env_extra or {})
        return box, cmd, env, [str(tvm_python), str(tvm_lib)]
    except BaseException:
        box.close()
        raise


def _sandboxed(files, entry, args, *, gpu, large_compile, timeout, artifacts=None, **cpu_budget):
    """Run one trusted worker in a fresh bwrap as uid 65534 under prlimit.

    Returns the worker's result and its sandbox; the caller closes the sandbox.
    """
    box, cmd, env, trusted_paths = _sandbox_launch(files, ('/opt/trusted/' + entry, *args), gpu=gpu,
                                                   large_compile=large_compile, artifacts=artifacts, **cpu_budget)
    try:
        pressure = {}
        proc, elapsed, cpu = _run_reaped(cmd, env, timeout, pressure)
        return {'exit_code':proc.returncode, 'stdout':proc.stdout, 'stderr':proc.stderr,
                'worker_cpu_seconds':cpu, 'wall_seconds':round(elapsed, 3),
                'trusted_paths':trusted_paths, 'memory_pressure':pressure,
                'cpu_limits':list(_cpu_limits(large_compile, cpu_budget.get('seconds'), cpu_budget.get('wall')))}, box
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


def _read_regular(path):
    """Bytes of one regular file, never following a link."""
    import os
    import stat
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'rb') as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise RuntimeError('Prepared artifact is not a regular file: ' + str(path))
        return handle.read()


def prepare_isolated(files, entry, large_compile=False):
    """Diagnostic only, run ``cpu_only``: the worker's prepare step in a sandbox here.

    Evaluations no longer use it (the client builds and uploads the libraries);
    it returns the digests of what this host exports, to compare the two builds.
    """
    import hashlib
    _check(files, entry)
    result, box = _sandboxed(files, entry, ('prepare',), gpu=False, large_compile=large_compile,
                             timeout=875 if large_compile else 120)
    try:
        digests = {}
        if result['exit_code'] == 0:
            for name in sorted(ARTIFACTS):
                path = box.workspace / 'artifacts' / name
                if path.exists():
                    digests[name] = hashlib.sha256(_read_regular(path)).hexdigest()
    finally:
        box.close()
    return {**result, 'artifact_sha256': digests, 'source_hashes': _source_hashes(files)}


def _stage_artifacts(entry, manifest):
    """Verify the uploaded libraries against ``manifest`` and copy them, read-only, to a new directory.

    Returns (directory, digests, large_compile); the caller removes the directory.
    """
    import hashlib
    import os
    import pathlib
    import shutil
    import tempfile
    digests = manifest['artifact_sha256']
    if set(digests) != set(ARTIFACTS):
        raise RuntimeError('Unexpected prepared artifact set')
    large_compile = manifest['large_compile'] is True
    artifacts = pathlib.Path(tempfile.mkdtemp(prefix='tirx-prepared-'))
    try:
        for name, digest in digests.items():
            data = _read_regular(pathlib.Path(UPLOADS) / name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError('Prepared artifact does not match its manifest: ' + name)
            (artifacts / name).write_bytes(data)
            os.chmod(artifacts / name, 0o444)
    except BaseException:
        shutil.rmtree(artifacts, ignore_errors=True)
        raise
    return artifacts, digests, large_compile


def _budget(large_compile):
    """Wall seconds a measure may run. The sandbox's prlimit CPU limit (90 s; 850 s for a large
    compile) is the kernel's budget: a kernel that hangs with its host thread spinning in a CUDA
    wait burns CPU and meets it. Our own phases of a registry task's measure are not held to it
    (_cpu_limits, task_worker.CpuBudget): this wall budget, and a CPU cap 25 s below it, bound them.
    The wall clock is also the backstop for a kernel that hangs without burning CPU, set well above
    the CPU limit, because on the shared judge host (load 300-450 on 224 threads, 2026-12-12) a
    starved measure's wall time runs far past its CPU time."""
    return 875 if large_compile else 240


# The most a client may raise a measure's budget to (manifest measure_seconds): the large-compile
# budget, which kcoral's request timeout (at most 900 s) already allows for.
MEASURE_SECONDS_MAX = 875


def _raised_cpu(manifest, seconds):
    """The keyword that raises the sandbox's CPU limit with a client-set budget, else nothing."""
    return {'seconds': seconds} if manifest.get('measure_seconds') is not None else {}


def _measure_seconds(manifest, large_compile):
    """The measure's wall budget: the manifest's measure_seconds, which the client raises for bytes
    it has already measured correct (kcoral_evaluator.proven_budget), else _budget. It may only
    raise the budget, never lower it, and never past MEASURE_SECONDS_MAX."""
    base = _budget(large_compile)
    seconds = manifest.get('measure_seconds')
    if seconds is None:
        return base
    if type(seconds) is not int or not base <= seconds <= max(base, MEASURE_SECONDS_MAX):
        raise ValueError(f'measure_seconds must be an integer from {base} to {MEASURE_SECONDS_MAX}')
    return seconds


# The phase lines task_worker.measure writes to stderr (task_worker.PHASE): this file imports
# nothing of ours, so the prefix is spelled out; test_registry_sandbox.py requires them to match.
PHASE = 'tirx-measure-phase'
# Signals of a crash, not of a limit: SIGKILL and SIGXCPU are the sandbox's CPU-time and memory
# limits (the client's KILLED_EXIT_CODES), never attributed to a phase.
CRASH_SIGNALS = {4: 'SIGILL', 5: 'SIGTRAP', 6: 'SIGABRT', 7: 'SIGBUS', 8: 'SIGFPE', 11: 'SIGSEGV', 31: 'SIGSYS'}


def _phases(stderr):
    """(stderr without the phase lines, the last phase as (name, detail) or None)."""
    kept, last = [], None
    for line in stderr.splitlines(keepends=True):
        text = line.rstrip('\n')
        if text.startswith(PHASE + ' '):
            name, _, detail = text[len(PHASE) + 1:].partition(' ')
            last = (name, detail)
        else:
            kept.append(line)
    return ''.join(kept), last


def _timeout_summary(last, cpu, pressure=None):
    """What a measure that ran out of its wall budget was doing: its last phase line and the
    sandbox's user/system CPU seconds, then its memory-pressure evidence (_pressure_text). Short,
    since it replaces the bwrap command line in the TimeoutExpired text the client reads
    (kcoral_evaluator.judge_timed_out, timeout_evidence)."""
    phase = ' '.join(part for part in last if part) if last else 'none'
    # The phase line is the sandbox's output: no quote (it would end kcoral's quoted command text) and
    # no ';' (the client splits the executor's parts on it; kcoral_evaluator.timeout_parts).
    phase = phase.replace("'", '').replace(';', ',')
    text = f"measure: last phase {phase}; sandbox cpu user {cpu['user']} s system {cpu['system']} s"
    return text + _pressure_text(pressure) if pressure else text


def _pressure_text(pressure):
    """memory_pressure as '; key value' pairs (kcoral_evaluator.timeout_evidence reads them back):
    minflt, majflt, window_seconds, then vmstat_<name>, psi_<kind>_us, cgroup_psi_<kind>_us,
    cgroup_events_<name> and cgroup_memory_<current|max> when recorded."""
    pairs = [(key, pressure[key]) for key in ('minflt', 'majflt', 'window_seconds') if key in pressure]
    pairs += [('vmstat_' + key, value) for key, value in pressure.get('vmstat', {}).items()]
    pairs += [(f'psi_{key}_us', value) for key, value in pressure.get('psi_us', {}).items()]
    pairs += [(f'cgroup_psi_{key}_us', value) for key, value in pressure.get('cgroup_psi_us', {}).items()]
    pairs += [('cgroup_events_' + key, value) for key, value in pressure.get('cgroup_events', {}).items()]
    pairs += [('cgroup_memory_' + key, value) for key, value in pressure.get('cgroup_memory', {}).items()
              if value is not None]
    return ''.join(f'; {key} {value}' for key, value in pairs)


def crash_signal(exit_code):
    """The name of the crash signal a sandbox exit status reports (128 + N, or -N), or None."""
    if isinstance(exit_code, int) and (exit_code < 0 or exit_code > 128):
        return CRASH_SIGNALS.get(-exit_code if exit_code < 0 else exit_code - 128)
    return None


# The per-launch deadline of a staged measure's test runs (staged_measure: its environment variable,
# exit codes and phase line; this file imports nothing of ours, so they are spelled out and
# test_launch_deadline requires them to match). The client asks for it with the manifest's
# launch_deadline_seconds (kcoral_evaluator.LAUNCH_DEADLINE_SECONDS).
DEADLINE_ENV = 'TIRX_LAUNCH_DEADLINE_SECONDS'
DEADLINE_EXITS = {86: 'exceeded', 87: 'not_started'}
DEADLINE_PHASE = 'kernel_deadline'
# The deadlines a client may ask for: at least a second, and below the kernel's 90 s CPU budget, which
# stays the backstop.
DEADLINE_MIN_SECONDS, DEADLINE_MAX_SECONDS = 1, 60


def _launch_deadline(manifest):
    """The manifest's launch_deadline_seconds (a staged measure only), or None."""
    seconds = manifest.get('launch_deadline_seconds')
    if seconds is None:
        return None
    if manifest.get('staged') is not True:
        raise ValueError('launch_deadline_seconds needs the staged measure')
    if type(seconds) not in (int, float) or not DEADLINE_MIN_SECONDS <= seconds <= DEADLINE_MAX_SECONDS:
        raise ValueError(f'launch_deadline_seconds must be a number from {DEADLINE_MIN_SECONDS} to '
                         f'{DEADLINE_MAX_SECONDS}')
    return seconds


# Set for a request that only times a kernel (manifest timing_only, a staged measure only; staged_measure
# TIMING_ONLY_ENV): no test case is judged and the report gives no verdict.
TIMING_ONLY_ENV = 'TIRX_TIMING_ONLY'


def _timing_only(manifest):
    """The manifest's timing_only (a staged measure only)."""
    only = manifest.get('timing_only', False)
    if only not in (True, False) or (only and manifest.get('staged') is not True):
        raise ValueError('timing_only must be true or false, and needs the staged measure')
    return only


# Set for a request that also times the task's reference, after the kernel (manifest time_baseline; the workers
# read it). Evaluations do not ask for it: it is for calibration.
TIME_BASELINE_ENV = 'TIRX_TIME_BASELINE'


# Set for a request whose measure process ends at once after its report (manifest quick_exit, a staged measure only;
# measure_launcher.quick_exit).
QUICK_EXIT_ENV = 'TIRX_QUICK_EXIT'


# Set for a request whose outputs are checked beside the GPU's work (manifest parallel_check, a staged measure only;
# staged_measure.ParallelCheck).
PARALLEL_CHECK_ENV = 'TIRX_PARALLEL_CHECK'


def _switch(manifest, name):
    """The manifest's quick_exit or parallel_check (a staged measure only)."""
    on = manifest.get(name, False)
    if on not in (True, False) or (on and manifest.get('staged') is not True):
        raise ValueError(f'{name} must be true or false, and needs the staged measure')
    return on


def _baseline_env(manifest):
    """The sandbox environment that the manifest's time_baseline adds."""
    asked = manifest.get('time_baseline', False)
    if asked not in (True, False):
        raise ValueError('time_baseline must be true or false')
    return {TIME_BASELINE_ENV: '1'} if asked else {}


def deadline_breach(exit_code, last, deadline, seconds):
    """{'case', 'outcome', 'waited_seconds', 'limit_seconds'} when a measure ended at its launch deadline,
    else None. The exit code and the phase line come from the measure's process, which also runs the
    candidate's code, so they are trusted only as far as this side can check them: the measure was started
    with a deadline (``deadline`` seconds, else None), the line names that limit, and the process ran at
    least that long after go (``seconds``, by this executor's clock). Then a deadline exit code and, as the
    last phase line, the deadline's line with the same outcome make a breach; anything else is the result
    it was before the deadline existed (an exit code alone, or a line alone, is not a breach)."""
    if (deadline is None or seconds < deadline or exit_code not in DEADLINE_EXITS or last is None
            or last[0] != DEADLINE_PHASE):
        return None
    fields = dict(part.partition('=')[::2] for part in last[1].split())
    try:
        found = {'case': int(fields['case']), 'outcome': fields['outcome'],
                 'waited_seconds': float(fields['waited']), 'limit_seconds': float(fields['limit'])}
    except (KeyError, ValueError):
        return None
    if found['outcome'] != DEADLINE_EXITS[exit_code] or abs(found['limit_seconds'] - deadline) > 1e-6:
        return None
    return found


# The GPU check after a deadline breach, under the same lease and in a fresh sandbox: a tiny computation
# with a known result (run_kernel.py's canary). A breach counts against the kernel only when the GPU
# then passes it (kcoral_evaluator.deadline_confirmed). A failed check marks the GPU unhealthy for the
# model's GPU runs, as remote_runner does after its own canary (its UNHEALTHY marker, spelled out here;
# test_launch_deadline requires it to match): they check the GPU first while it is there.
CANARY = ("import torch\n"
          "n = 1 << 20\n"
          "x = torch.arange(n, device='cuda', dtype=torch.int64)\n"
          "total = int((x * 2).sum().item())\n"
          "torch.cuda.synchronize()\n"
          "print('canary ' + ('ok' if total == n * (n - 1) else f'wrong result {total}'))\n")
CANARY_SECONDS = 60
UNHEALTHY = 'tirx-run-gpu-unhealthy.json'


def _mark_unhealthy(canary):
    """remote_runner's marker of a GPU that failed its check; never raises."""
    import json
    import pathlib
    import tempfile
    try:
        (pathlib.Path(tempfile.gettempdir()) / UNHEALTHY).write_text(
            json.dumps({'at': _time.time(), 'canary': canary, 'by': 'measure launch deadline'}, default=str))
    except OSError:
        pass


def _gpu_canary():
    """{'ok', 'exit_code', 'wall_seconds', 'stdout', 'stderr'} of CANARY in a fresh GPU sandbox; never
    raises (any failure to run it is a failed check)."""
    import subprocess
    started = _time.monotonic()
    try:
        box, cmd, env, _ = _sandbox_launch({}, ('-c', CANARY), gpu=True, large_compile=False)
    except Exception as error:
        return {'ok': False, 'error': f'{type(error).__name__}: {error}'[:500]}
    try:
        proc, _, _ = _run_reaped(cmd, env, CANARY_SECONDS)
        return {'ok': proc.returncode == 0 and 'canary ok' in proc.stdout.splitlines(), 'exit_code': proc.returncode,
                'wall_seconds': round(_time.monotonic() - started, 3), 'stdout': proc.stdout[-500:],
                'stderr': proc.stderr[-1000:]}
    except subprocess.TimeoutExpired:
        return {'ok': False, 'timed_out': True, 'wall_seconds': round(_time.monotonic() - started, 3)}
    except Exception as error:
        return {'ok': False, 'error': f'{type(error).__name__}: {error}'[:500]}
    finally:
        box.close()


# Phase times, for the records only: the sandbox's trusted code appends "NAME MONOTONIC_SECONDS" lines to
# MARKS (staged_measure.mark). The candidate's or the model's code runs beside it and could write there
# too, so nothing may decide anything by them.
MARKS = ('.kcoral', 'tirx-marks')       # in the sandbox's /work
MARKS_LIMIT = 16 * 1024


def _sandbox_marks(box, since):
    """[[name, monotonic seconds]] of the sandbox's MARKS file from ``since`` to now, in its order; lines
    that are not marks are left out, and [] when there is no such regular file. Never raises."""
    import os
    import re
    import stat
    try:
        directory = os.open(box.workspace / MARKS[0], os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
        try:
            fd = os.open(MARKS[1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        finally:
            os.close(directory)
        with os.fdopen(fd, 'rb') as handle:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return []
            lines = handle.read(MARKS_LIMIT).decode('ascii', 'replace').splitlines()
        found = [re.fullmatch(r'([a-z_]{1,24}(?: \d{1,3})?) (\d{1,12}\.\d{1,6})', line) for line in lines]
        return [[m[1], float(m[2])] for m in found
                if m and since - 0.001 <= float(m[2]) <= _time.monotonic() + 0.001]
    except Exception:
        return []


def _measure_envelope(files, digests, result, device_uuid, marks):
    # The phase lines leave stderr as it was without them. A crash signal while the candidate's code
    # ran (a candidate_* phase last) is the candidate's: failure_kind runtime_crash. A crash anywhere
    # else, or with no phase line, stays what it was (the client's infrastructure error).
    stderr, last = _phases(result['stderr'])
    envelope = {'isolation':ISOLATION, 'trusted_paths':result['trusted_paths'], 'source_hashes':_source_hashes(files),
                'artifact_sha256':digests, 'worker_step':'measure', 'exit_code':result['exit_code'],
                'stdout':result['stdout'], 'stderr':stderr, 'worker_cpu_seconds':result['worker_cpu_seconds'],
                'wall_seconds':result['wall_seconds'], 'device_uuid':device_uuid, 'marks':marks}
    # The sandbox's CPU-time limits as launched ([soft, hard], _cpu_limits) and its memory-pressure
    # evidence; a fake or older sandboxed result without them leaves them out.
    for key in ('cpu_limits', 'memory_pressure'):
        if result.get(key):
            envelope[key] = result[key]
    signal = crash_signal(result['exit_code'])
    if last is not None:
        envelope['phase'] = ' '.join(part for part in last if part)
    if signal and last is not None and last[0].startswith('candidate_'):
        envelope.update(failure_kind='runtime_crash', signal=signal)
    # A test launch past its deadline (staged_measure.breach) as measure_prepared accepted it
    # (deadline_breach), with the GPU check that followed it.
    if result.get('deadline_breach') is not None:
        envelope.update(failure_kind=DEADLINE_PHASE, deadline=result['deadline_breach'], canary=result.get('canary'))
    return envelope


def measure_isolated(files, entry, manifest):
    """GPU step: load the libraries the client's trusted build uploaded, then test and time them.

    The program first uploads them as files under ``UPLOADS`` of the request workspace (this
    process's working directory; file uploads release the GPU lease). ``manifest`` gives their
    sha256 digests and whether the compile used the large budget. The worker's measure step
    checks the compiler version, timer and resolved sm_100a target recorded at build time and
    loads the libraries through the same ``Executable`` path ``tvm.compile`` returns.
    """
    import shutil
    started = _time.monotonic()
    _check(files, entry)
    seconds = _measure_seconds(manifest, manifest.get('large_compile') is True)
    extra = _baseline_env(manifest)
    artifacts, digests, large_compile = _stage_artifacts(entry, manifest)
    try:
        result, box = _sandboxed(files, entry, ('measure',), gpu=True, large_compile=large_compile,
                                 timeout=seconds, artifacts=artifacts, wall=seconds,
                                 **({'env_extra': extra} if extra else {}),
                                 **_raised_cpu(manifest, seconds))
        box.close()
    finally:
        shutil.rmtree(artifacts, ignore_errors=True)
    device_uuid = _device_uuid()
    return _measure_envelope(files, digests, result, device_uuid,
                             {'module':LOADED, 'measure':[started, _time.monotonic()]})


def _text(data):
    """Decode captured output as subprocess.run(text=True) does."""
    import locale
    return data.decode(locale.getpreferredencoding(False)).replace('\r\n', '\n').replace('\r', '\n')


def _until_ready(proc, deadline):
    """Read the launcher's stdout and stderr until its first stdout line, EOF or ``deadline``.

    Returns (line, stdout after the line, stderr so far); line is None on EOF or timeout.
    Both pipes are drained, so a chatty import cannot block the launcher on a full pipe.
    """
    import os
    import selectors
    out, err = bytearray(), bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ, out)
        selector.register(proc.stderr, selectors.EVENT_READ, err)
        while b'\n' not in out and selector.get_map():
            remaining = deadline - _time.monotonic()
            if remaining <= 0:
                break
            for key, _ in selector.select(remaining):
                chunk = os.read(key.fd, 65536)
                if chunk:
                    key.data.extend(chunk)
                else:
                    selector.unregister(key.fileobj)
    if b'\n' not in out:
        return None, bytes(out), bytes(err)
    line, _, rest = bytes(out).partition(b'\n')
    return line, rest, bytes(err)


class _PreparedMeasure:
    """One launched measure sandbox, from prepare_measure to measure_prepared.

    It owns the launcher process, the subreaper that adopts the bwrap namespace init, the
    sandbox and the staged libraries. ``close`` kills and reaps whatever still runs and frees
    the rest; it runs on every failure, after the measure, and when kcoral drops the handle
    (the engine clears its values before the worker checks for children).
    """

    def __init__(self, files, entry, digests):
        self.files, self.entry, self.digests = files, entry, digests
        self.proc = self.tree = self.box = self.artifacts = None
        self.cpu_before = self.launcher = self.trusted_paths = None
        self.large_compile, self.wall, self.marks = False, 0.0, {}
        self.seconds = None  # the measure's wall budget (_measure_seconds)
        self.deadline = None  # the test launches' deadline it was started with (_launch_deadline), or None
        self.time_baseline = False  # whether it also times the task's reference (_baseline_env)
        self.raised = False  # whether the client set it (and so the CPU limit, _raised_cpu)
        self.stdout, self.stderr = b'', b''
        self.result = None  # set when the launcher exited before go
        self.closed = False
        self.cpu_limits = None  # the sandbox's [soft, hard] CPU-time limits (_cpu_limits)
        # The host's memory counters while the sandbox works: launch to ready, go to exit.
        self.window = _MemoryWindow()

    def reap(self):
        """Kill the launcher if it runs, wait for it and reap the namespace init."""
        try:
            if self.proc is not None:
                if self.proc.poll() is None:
                    self.proc.kill()  # bwrap; --die-with-parent takes the namespace down
                self.proc.wait()
                for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass
        finally:
            tree, self.tree = self.tree, None
            if tree is not None:
                tree.__exit__(None, None, None)
                self.marks['reap_seconds'] = tree.reap_seconds

    def cpu(self):
        import resource
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        return {'user':round(after.ru_utime-self.cpu_before.ru_utime, 3),
                'system':round(after.ru_stime-self.cpu_before.ru_stime, 3)}

    def pressure(self):
        """The sandbox's memory-pressure evidence (_MemoryWindow.evidence), once it is reaped."""
        import resource
        self.window.stop()
        return self.window.evidence(_faults(self.cpu_before, resource.getrusage(resource.RUSAGE_CHILDREN)))

    def outcome(self, exit_code, stdout, stderr, wall):
        """The measure's result (as _sandboxed returns it), once the sandbox is reaped."""
        return {'exit_code':exit_code, 'stdout':stdout, 'stderr':stderr, 'worker_cpu_seconds':self.cpu(),
                'wall_seconds':round(wall, 3), 'trusted_paths':self.trusted_paths,
                'memory_pressure':self.pressure(), 'cpu_limits':self.cpu_limits}

    def close(self):
        import shutil
        if self.closed:
            return
        self.closed = True
        try:
            self.reap()
        finally:
            if self.box is not None:
                self.box.close()
            if self.artifacts is not None:
                shutil.rmtree(self.artifacts, ignore_errors=True)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def prepare_measure(files, entry, manifest):
    """cpu_only step of the split measure: everything before the GPU work, without the lease.

    Verifies and stages the uploads as measure_isolated does, then starts the same sandbox
    with the GPU device and the same prlimits, running ``measure_launcher.py <entry>``: it
    imports the runtime without touching the GPU and reports ``ready``. Returns the handle
    for measure_prepared. If the launcher exits first (for example killed by its CPU limit),
    the handle carries that exit as the measure's result. Missing ``ready`` within
    READY_TIMEOUT, or any error here, kills and reaps the sandbox and raises.
    """
    import resource
    import subprocess
    started = _time.monotonic()
    _check(files, entry)
    if LAUNCHER not in files:
        raise ValueError('The split measure needs the trusted launcher')
    if manifest.get('staged', False) not in (True, False):
        raise ValueError('staged must be true or false')
    oracle = (staged_oracle(files, entry),) if manifest.get('staged') else ()
    seconds = _measure_seconds(manifest, manifest.get('large_compile') is True)
    deadline = _launch_deadline(manifest)
    extra = {**({DEADLINE_ENV: repr(deadline)} if deadline is not None else {}),
             **({TIMING_ONLY_ENV: '1'} if _timing_only(manifest) else {}), **_baseline_env(manifest),
             **({QUICK_EXIT_ENV: '1'} if _switch(manifest, 'quick_exit') else {}),
             **({PARALLEL_CHECK_ENV: '1'} if _switch(manifest, 'parallel_check') else {})}
    artifacts, digests, large_compile = _stage_artifacts(entry, manifest)
    prepared = _PreparedMeasure(files, entry, digests)
    prepared.artifacts, prepared.large_compile, prepared.seconds = artifacts, large_compile, seconds
    prepared.deadline = deadline
    prepared.time_baseline = manifest.get('time_baseline', False)
    prepared.raised = manifest.get('measure_seconds') is not None
    try:
        prepared.box, cmd, env, prepared.trusted_paths = _sandbox_launch(
            files, ('/opt/trusted/' + LAUNCHER, entry, str(GO_TIMEOUT), *oracle), gpu=True,
            large_compile=large_compile, artifacts=artifacts, wall=seconds,
            **({'env_extra': extra} if extra else {}),
            **_raised_cpu(manifest, seconds))
        prepared.cpu_limits = list(_cpu_limits(large_compile, wall=seconds, **_raised_cpu(manifest, seconds)))
        prepared.cpu_before = resource.getrusage(resource.RUSAGE_CHILDREN)
        prepared.tree = _ReapedSandboxTree().__enter__()
        prepared.window.start()
        launched = _time.monotonic()
        prepared.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE)
        ready_seconds = READY_TIMEOUT + (PLAN_TIMEOUT if oracle else 0)
        line, prepared.stdout, prepared.stderr = _until_ready(prepared.proc, launched + ready_seconds)
        prepared.wall = _time.monotonic() - launched
        if line is not None and line.startswith(b'ready '):
            import json
            prepared.window.stop()  # the lease wait until go is not the sandbox's
            prepared.launcher = json.loads(line[len(b'ready '):])
        elif line is not None:
            raise RuntimeError('Unexpected measure launcher output: ' + _text(line)[:200])
        else:
            try:  # both pipes closed: the launcher is exiting
                prepared.proc.wait(timeout=max(1.0, launched + ready_seconds - _time.monotonic()))
            except subprocess.TimeoutExpired:
                if oracle and _phases(_text(prepared.stderr))[1] is not None:
                    # Still deriving the test cases (its trusted_plan phase line): work the unstaged
                    # measure did under its own budget, so this is that measure's timeout, as the
                    # client reads it (kcoral_evaluator.judge_timed_out), not an outage.
                    prepared.reap()
                    raise subprocess.TimeoutExpired(
                        _timeout_summary(_phases(_text(prepared.stderr))[1], prepared.cpu(), prepared.pressure()),
                        ready_seconds) from None
                raise RuntimeError(f'The measure launcher was not ready within {ready_seconds} s: '
                                   + _text(prepared.stderr)[-2000:]) from None
            # It exited before ready: that exit is the measure's result, as in a single run.
            out, err = prepared.proc.communicate()
            prepared.wall = _time.monotonic() - launched
            prepared.reap()
            prepared.result = prepared.outcome(prepared.proc.returncode, _text(prepared.stdout + out),
                                               _text(prepared.stderr + err), prepared.wall)
            prepared.close()
        prepared.marks.update(module=LOADED, prepare=[started, _time.monotonic()], measure_seconds=seconds)
        prepared.marks.update({name: True for name in ('quick_exit', 'parallel_check') if manifest.get(name)})
        if prepared.result is None:
            prepared.marks['launcher'] = prepared.launcher
        return prepared
    except BaseException:
        prepared.close()
        raise


def measure_prepared(prepared):
    """GPU step of the split measure: start the prepared sandbox's measure and collect it.

    Writes ``go``; the measure has its own wall budget (_measure_seconds) from that moment, so no
    wait for the lease counts against it; the launcher only sleeps until then. Then reaps the
    sandbox and returns the envelope measure_isolated returns, with prepare/measure marks.
    wall_seconds is the sandbox's own time: launch to ready plus go to exit. A launcher that
    exited after ready (no go within GO_TIMEOUT, or killed) cannot measure: the measure then
    runs as measure_isolated under this lease, and marks['fallback'] records the launcher's exit.
    """
    import subprocess
    started = _time.monotonic()
    fallback = None
    try:
        if prepared.result is None and (prepared.closed or prepared.proc.poll() is not None):
            out = err = b''
            if not prepared.closed:
                out, err = prepared.proc.communicate()
            fallback = {'reason':'The measure launcher exited before go',
                        'launcher_exit_code':prepared.proc.returncode,
                        'launcher_stdout':_text(prepared.stdout + out)[-2000:],
                        'launcher_stderr':_text(prepared.stderr + err)[-2000:]}
        elif prepared.result is None:
            prepared.window.start()
            go = _time.monotonic()
            try:
                out, err = prepared.proc.communicate(b'go\n', timeout=prepared.seconds)
            except subprocess.TimeoutExpired:
                prepared.proc.kill()
                _, err = prepared.proc.communicate()
                prepared.reap()
                # kcoral reports only this exception's text: name where the measure was and the
                # sandbox's CPU split, so a hang in the candidate's code and a slow host differ.
                raise subprocess.TimeoutExpired(
                    _timeout_summary(_phases(_text(prepared.stderr + err))[1], prepared.cpu(), prepared.pressure()),
                    prepared.seconds) from None
            ended = _time.monotonic()
            prepared.reap()
            prepared.marks.update(exit=ended, reaped=_time.monotonic(), phases=_sandbox_marks(prepared.box, go))
            prepared.result = prepared.outcome(prepared.proc.returncode, _text(prepared.stdout + out),
                                               _text(prepared.stderr + err), prepared.wall + ended - go)
            prepared.marks['go'] = go
            breach = deadline_breach(prepared.result['exit_code'], _phases(prepared.result['stderr'])[1],
                                     prepared.deadline, ended - go)
            if breach is not None:
                # The measure's sandbox is gone (and its CUDA context with it): check the GPU, still
                # under this lease, before the breach can count against the kernel.
                prepared.result['deadline_breach'] = breach
                prepared.result['canary'] = _gpu_canary()
                prepared.marks['canary'] = [ended, _time.monotonic()]
                prepared.marks['canary_reason'] = 'launch deadline'
                if not prepared.result['canary']['ok']:
                    _mark_unhealthy(prepared.result['canary'])
    finally:
        prepared.close()
    if fallback is not None:
        envelope = measure_isolated(prepared.files, prepared.entry, {'artifact_sha256':prepared.digests,
                                                                     'large_compile':prepared.large_compile,
                                                                     **({'time_baseline':True}
                                                                        if prepared.time_baseline else {}),
                                                                     **({'measure_seconds':prepared.seconds}
                                                                        if prepared.raised else {})})
        envelope['marks'] = {**prepared.marks, 'fallback':fallback, 'measure':[started, _time.monotonic()]}
        return envelope
    device_uuid = _device_uuid()
    return _measure_envelope(prepared.files, prepared.digests, prepared.result, device_uuid,
                             {**prepared.marks, 'measure':[started, _time.monotonic()]})
