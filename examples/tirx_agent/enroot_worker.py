"""Trusted RPC worker, launched in its own Slurm step and outer user namespace.

Only Enroot executes candidate commands. The worker owns a bounded tmpfs
outside the candidate's PID/mount namespaces, so tool calls can share files.

``judge_prepare`` runs the B200 judge's own ``prepare`` step (compile, source
contract and CPU-side checks, library export) in a fresh Enroot sandbox laid
out as the judge's: read-only /opt/trusted, writable /work, sandbox UID 65534,
no GPU device. The judge then only loads and times the exported libraries.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import select
import selectors
import shutil
import stat
import subprocess
import sys
import time

# The judge's trusted entry points and the files they may read: remote_executor.py's lists,
# including the registry tasks' (REGISTRY_ENTRIES, REGISTRY_FILES there).
REGISTRY_ENTRIES = {'gemm_worker.py', 'gemm_1024_worker.py', 'gemm_2048_worker.py',
                    'silu_and_mul_worker.py', 'add_rmsnorm_worker.py', 'mxfp8_quantize_worker.py',
                    'nvfp4_quantize_worker.py', 'gdn_decode_worker.py', 'grouped_fp8_gemm_worker.py',
                    'gqa_window_attention_worker.py', 'gqa_causal_prefill_worker.py',
                    'gqa_prefill_d256_worker.py', 'paged_gqa_decode_worker.py', 'gemm_mlp_worker.py',
                    'fp8_blockwise_gemm_worker.py', 'gemm_swiglu_worker.py', 'gemv_decode_worker.py',
                    'grouped_gemm_worker.py', 'gdn_verify_worker.py',
                    'gdn_prefill_worker.py', 'kda_decode_worker.py', 'kda_prefill_worker.py',
                    'mxfp8_gemm_worker.py', 'nvfp4_gemm_worker.py',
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
JUDGE_ENTRIES = REGISTRY_ENTRIES
JUDGE_FILES = {'gemm_oracle.py', 'gemm_reference.py', 'gemm_1024_reference.py', 'gemm_2048_reference.py',
               'harness_benchmark_common.py', 'kernel.py',
               'gpu_timing.py', 'factory_contract.py', 'zoo_reference.py',
               'exploration_contract.py', 'public_case.py', 'endless_iteration.py',
               'task_worker.py', 'oracle_common.py', 'quant_formats.py', 'silu_mul_reference.py',
               'add_rmsnorm_reference.py', 'mxfp8_reference.py', 'nvfp4_reference.py',
               'gdn_decode_reference.py', 'grouped_fp8_gemm_reference.py', 'attention_oracle.py',
               'gqa_window_attention_reference.py', 'gqa_causal_prefill_reference.py',
               'gqa_prefill_d256_reference.py', 'paged_gqa_decode_reference.py', 'gemm_mlp_reference.py',
               'fp8_blockwise_gemm_reference.py', 'gemm_swiglu_reference.py', 'gemv_decode_reference.py',
               'grouped_gemm_reference.py', 'gdn_verify_reference.py',
               'gdn_prefill_reference.py', 'kda_decode_reference.py',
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
               'gqa_window_attention_s8192_hq4_hkv1_d256_w512_reference.py', 'grouped_mxfp8_gemm_reference.py'} | REGISTRY_ENTRIES
# What a prepare step exports for the judge's measure step (remote_executor.ARTIFACTS).
JUDGE_ARTIFACTS = ('prepare.json', 'candidate.so')
JUDGE_ARTIFACT_LIMIT = 64 * 1024**2
# The prepare step's RLIMIT_CPU (soft, hard) and wall seconds, by large_compile: our build of the
# candidate, not the judge measure's 90 s kernel budget. Copies of judge_build.PREPARE_CPU and
# BUILD_TIMEOUT (this file imports nothing of ours), which says why.
JUDGE_PREPARE_CPU = {False: (600, 605), True: (850, 855)}
JUDGE_PREPARE_SECONDS = {False: 660, True: 875}
# CUDA libraries a sandbox may load from a private read-only loader directory on LD_LIBRARY_PATH.
# libcuda.so.1 is always NVIDIA's stub, never cuda/compat's real driver; no GPU device is present.
# The judge build exposes only the two the compiler must load (never call), so NVRTC and its
# builtins resolve as in the judge; tool commands also get NVRTC and nvJitLink.
JUDGE_LOADER_NAMES = {'libcuda.so.1', 'libcudart.so.13'}
TOOL_LOADER_NAMES = JUDGE_LOADER_NAMES | {'libnvrtc.so.13', 'libnvJitLink.so.13'}
SANDBOX_UID = 65534
# The address-space limit (RLIMIT_AS, enroot_entry.py) of tool commands and CPU gates. Resident
# memory is bounded by this worker's Slurm step cgroup (--memory; main refuses to start without
# one). RLIMIT_AS counts reservations, not use: rustc building a large generated checker failed an
# allocation at a 16 GiB limit with 12.3 GiB resident, and reserves up to about 4x what it uses. A
# sandbox of more than 32 GiB (a CPU gate) gets twice its memory.
SANDBOX_ADDRESS_SPACE = 64 * 1024**3


def address_space(memory):
    """The RLIMIT_AS (bytes) of a sandbox with this much memory."""
    return max(2 * memory, SANDBOX_ADDRESS_SPACE)


# The judge sandbox's private directories and environment (kcoral.support.sandbox).
JUDGE_PRIVATE = '/work/.kcoral'
JUDGE_PRIVATE_DIRECTORIES = ('home', 'tmp', 'cache', 'cuda', 'triton', 'extensions', 'shm')


def become_sandbox_user(argv):
    """Exec argv as UID/GID 65534 of a new user namespace (only that ID is mapped).

    Enroot then starts unprivileged and keeps this ID, which is what the judge's
    workers require; the namespace grants nothing outside the caller's own.
    """
    os.unshare(os.CLONE_NEWUSER)
    Path('/proc/self/setgroups').write_text('deny')
    Path('/proc/self/uid_map').write_text(f'{SANDBOX_UID} 0 1')
    Path('/proc/self/gid_map').write_text(f'{SANDBOX_UID} 0 1')
    os.execvp(argv[0], argv)


# The NumSim native-build cache the harness uses under HOME=/workspace. The sandbox image carries a
# prebuilt copy of its engine/pyo3 dependency builds (cargo-target/ and dependencies/; never
# per-kernel artifacts) at /opt/tirx-numsim-build, made at image build time by running the gate
# command below in this sandbox environment (build_sandbox_image.sh, prebuild_numsim_cache.py).
BUILD_CACHE = Path('.cache/tirx-numsim/build')
SEED_PARTS = ('cargo-target', 'dependencies')
PREBUILT = Path('opt/tirx-numsim-build')
# Reads the model's kernel. Only a regular file or a link to one, and none of /proc, /sys and /dev, where entries
# that count as regular files fail to read or never end: a pipe or device would hold the read until its time
# limit. Exit ARTIFACT_MISSING: there is no such file, or it cannot be read (any step's exit 1). Any other failure
# (cat killed for memory, or this worker's entry script, whose exit 1 is outside this shell) may be ours
# (core.read_kernel).
ARTIFACT_MISSING = 66
ARTIFACT_SECONDS = 60  # its wall-clock limit; it takes 0.1 s
# A load that takes longer is left to the CPU gate (load_check.py). Of 2,984 kernels, 99% loaded within 6 s and all within
# 82 s; an iteration that never ends reaches the load's memory limit (harness_check.TRACE_BYTES) after about 55 s.
LOAD_CHECK_SECONDS = 90
LOAD_CHECK_ARGV = ['/usr/bin/env', '-C', '/', '/opt/venv/bin/python', '/opt/load_check.py']
NO_LOAD_CHECK_ARGV = ['/bin/echo', '{}']  # the executor does not pin it: undecided
REQUEST_SECONDS = {'artifact': ARTIFACT_SECONDS, 'load_check': LOAD_CHECK_SECONDS}
ARTIFACT_ARGV = ['/bin/sh', '-c', 'p=$(readlink -f /workspace/kernel.py) && '
                 'case $p in /proc/*|/sys/*|/dev/*) false;; esac && test -f "$p" && test -r "$p" && cat "$p"; '
                 f's=$?; test $s = 1 && exit {ARTIFACT_MISSING}; exit $s']
# Stderr markers around the gate's registry copy and checker run (stdout carries only the checks).
GATE_TIMING = 'tirx-gate-timing'
GATE_COMMAND = (
    f't() {{ echo "{GATE_TIMING} $1 $(date +%s.%N)" >&2; }}; t registry_copy_start; '
    'mkdir -p /workspace/cargo && cp -r /opt/cargo/registry /workspace/cargo/ && t registry_copy_done && '
    't python_start && { python /opt/cpu_gate.py --gate; s=$?; t python_done; exit $s; }')


# Tasks a sandbox may run: a registry task whose specification the executor pins (executor.json
# task_files: task_registry.task_file_pins). Its files never come from the image: the worker reads
# each from this checkout's setup/tirx-b200, checks it against its pin, and bind-mounts a private copy
# read-only at its sandbox path, which shadows any copy an older image carries. A file that does not
# match its pin stops the sandbox from starting. A task pin may not replace the trusted gate and tool files (harness_check.py,
# cpu_gate.py, the contracts); the gate files have their own pins (gate_files below).
SPEC_ROOT = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SPEC_FILE_LIMIT = 4 * 1024**2
# Through image v9 every registry task's guide was also mounted under this generic name. A task's
# guide now has only its own name, and no pin may put task content under the generic one.
GENERIC_GUIDE = '/opt/tirx-docs/EXPLORATION.md'
IMAGE_TOOL_FILES = {'harness_check.py', 'check_record.py', 'cpu_gate.py', 'factory_contract.py', 'exploration_contract.py',
                    'checker_compat.py', 'public_case.py', 'load_check.py', 'endless_iteration.py', 'tirx-exec.py',
                    'tirx-command-end.sh'}


# Knowledge-base files (task_registry.knowledge_base_mounts) may replace or add documents anywhere
# under /opt/tirx-docs: these suffixes, plain path components only.
KNOWLEDGE_BASE_SUFFIXES = ('.md', '.rst', '.py')


def _plain_component(part):
    return bool(part) and not part.startswith('.') and part.replace('_', '').replace('-', '').replace('.', '').isalnum()


def _spec_destination(task, destination):
    """Whether a pinned sandbox path is one a task specification may occupy."""
    if not isinstance(destination, str):
        return False
    parts = destination.split('/')
    name = parts[-1]
    if not _plain_component(name):
        return False
    return (destination == f'/opt/tirx-tasks/{task}.json'
            or (len(parts) == 3 and parts[:2] == ['', 'opt'] and name.endswith('.py')
                and name not in IMAGE_TOOL_FILES)
            or (len(parts) == 4 and parts[:3] == ['', 'opt', 'tirx-docs'] and name.endswith('.md')
                and destination != GENERIC_GUIDE)
            or (len(parts) > 4 and parts[:3] == ['', 'opt', 'tirx-docs'] and name.endswith(KNOWLEDGE_BASE_SUFFIXES)
                and all(_plain_component(part) for part in parts[3:])))


def _read_spec_file(root, source):
    """The bytes of one regular file under root, refusing absolute paths, '..' and symbolic links."""
    if not isinstance(source, str) or source.startswith('/') or not source:
        raise RuntimeError(f'Invalid pinned source {source!r}')
    parts = source.split('/')
    if any(part in ('', '.', '..') for part in parts):
        raise RuntimeError(f'Invalid pinned source {source!r}')
    directory = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd, 'rb') as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > SPEC_FILE_LIMIT:
            raise RuntimeError(f'Pinned source {source} is not a bounded regular file')
        return handle.read()


def task_specification(task, pins, root=SPEC_ROOT):
    """(files {sandbox path: verified bytes}, the guide's sandbox path) for a task's sandboxes.

    The executor pins at least the task file and the guide; every pinned file must match its sha256, or
    this raises and the sandbox never starts.
    """
    if not task.replace('_', '').isalnum() or not task[:1].isalpha() or task != task.lower():
        raise RuntimeError(f'Invalid task name: {task!r}')
    if not isinstance(pins, dict) or not pins:
        raise RuntimeError(f'The executor pins no specification files for task {task}; re-validate and re-promote it')
    files = {}
    for destination, pin in pins.items():
        if not _spec_destination(task, destination) or not isinstance(pin, dict):
            raise RuntimeError(f'Task {task} pins an invalid sandbox path {destination!r}')
        data = _read_spec_file(root, pin.get('source'))
        if hashlib.sha256(data).hexdigest() != pin.get('sha256'):
            raise RuntimeError(f"Task file {pin.get('source')} does not match the executor's pin for {destination}; "
                               're-validate and re-promote the executor')
        files[destination] = data
    spec_path = f'/opt/tirx-tasks/{task}.json'
    if spec_path not in files:
        raise RuntimeError(f'The executor does not pin {spec_path}')
    spec = json.loads(files[spec_path])
    sandbox = spec.get('sandbox', {})
    if spec.get('name') != task or sandbox.get('tirx_task') != task:
        raise RuntimeError(f'{spec_path} does not describe task {task}')
    guide = f"/opt/tirx-docs/{sandbox.get('docs')}"
    if not isinstance(sandbox.get('docs'), str) or guide not in files:
        raise RuntimeError(f'Task {task} has no pinned guide: {sandbox.get("docs")!r}')
    return files, guide


# Per-task masks (task_registry sandbox.mask, pinned as executor.json task_masks): image paths under
# /opt that the task's tool sandboxes see as an empty read-only directory, or an empty file, so a
# ported kernel of the task's operator and its copies are not there to copy. The executor pins either
# the task file's whole list (a held-out task) or none (a training task, which reads them as they
# are: task_registry.task_masks). The sandbox's copy of the task file leaves the list out either way,
# so nothing a command can read names what is or would be covered. Judge builds run on the image as
# it is: a submission may import only txl, which no mask touches.
MASK_LIMIT = 256


def sandbox_masks(task, files, masks):
    """(files, masks): the verified sandbox files with the task file's sandbox.mask removed, and the
    pinned mask paths, which must be the task file's own list or none for a registry task."""
    if (not isinstance(masks, list) or len(masks) > MASK_LIMIT or masks != sorted(set(masks))
            or not all(isinstance(path, str) for path in masks)):
        raise RuntimeError(f'Invalid sandbox masks for task {task}: {masks!r}')
    spec_path = f'/opt/tirx-tasks/{task}.json'
    if spec_path not in files:
        return files, masks
    spec = json.loads(files[spec_path])
    if masks and spec.get('sandbox', {}).get('mask', []) != masks:
        raise RuntimeError(f"The executor's masks for task {task} are not its task file's; re-validate and re-promote it")
    if 'mask' not in spec['sandbox']:
        return files, masks
    del spec['sandbox']['mask']
    return {**files, spec_path: (json.dumps(spec, indent=2) + '\n').encode()}, masks


# The task fields a non-default shape may override (task_registry.SHAPE_OVERRIDES), copied onto the
# top level of the sandbox's task file so the CPU gate reads the shape's oracle.
SHAPE_OVERRIDES = ('summary', 'prompt', 'docs', 'oracle', 'cpu_gate')


def select_shape(task, files, shape):
    """The sandbox files with the task file narrowed to one non-default shape (None: unchanged): its
    overrides at the top level, default_shape and shapes naming only it. The executor's shape pins
    already put the shape's guide at the task's guide path."""
    if shape is None:
        return files
    spec_path = f'/opt/tirx-tasks/{task}.json'
    if not isinstance(shape, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_]*', shape) or spec_path not in files:
        raise RuntimeError(f'Invalid shape {shape!r} for task {task}')
    spec = json.loads(files[spec_path])
    entry = spec.get('shapes', {}).get(shape)
    if not isinstance(entry, dict) or shape == spec.get('default_shape'):
        raise RuntimeError(f'Task {task} has no non-default shape {shape!r}')
    for key in SHAPE_OVERRIDES:
        if key in entry:
            spec[key] = entry.pop(key)
    spec.pop('docs', None)  # the guide path stays sandbox.docs; the shape's guide is mounted there
    spec['default_shape'], spec['shapes'] = shape, {shape: entry}
    return {**files, spec_path: (json.dumps(spec, indent=2) + '\n').encode()}


# A start-kernel episode's workspace starts with a correct kernel.py (start_kernel.py), which the task
# guide's from-scratch wording denies. Its sandbox shows the pinned guide with that sentence replaced, so
# both variants come from one guide.
NO_STARTER = re.compile(r'There\s+is\s+no\s+starter\s+or\s+designated\s+example\.')
NO_PRELOADED = re.compile(r'No\s+designated\s+starter\s+is\s+preloaded\s+in\s+the\s+workspace\.\s+')  # not in guide_layout
START_GUIDE = 'The workspace starts with a correct kernel in\n`/workspace/kernel.py`.'


# The start kernel's copy in that workspace: the model must not lose it, yet a plain `cp` of it must give a file
# the model can write. A 0444 file gives its mode to every copy, so the file is 0644 and mounted read-only.
START_COPY = '/workspace/start_kernel.py'


def start_copy(sha256, workspace, specs, root=SPEC_ROOT):
    """Put the start kernel with this sha256 into the workspace and, for the mount over it, into the private
    `specs`; the mount's fstab line."""
    if not re.fullmatch('[0-9a-f]{64}', sha256):
        raise RuntimeError(f'Invalid start kernel: {sha256!r}')
    data = _read_spec_file(root, f'start-kernels/kernels/{sha256}.py')
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f'Start kernel {sha256}.py does not have the bytes of its name')
    name = START_COPY.rsplit('/', 1)[1]
    for path in (Path(workspace) / name, Path(specs) / name):
        path.write_bytes(data)
        path.chmod(0o644)
    return f'{Path(specs) / name} {START_COPY} none bind,ro,nosuid,nodev 0 -1\n'


# The read-only file with which harness_check.py uses the result of a finished step of a check again ("check_reuse"), and
# the folder with such results of the start kernel, made before the run (start_steps.py).
CHECK_REUSE = '/opt/check_reuse'
START_STEPS = '/opt/start_steps'
START_STEPS_LIMIT = 6 * 1024**2  # beside the other files in the worker's 16 MB


def start_steps(path, digest, start_kernel):
    """{sandbox path: bytes} of the step results in a record, which must have this digest and be about this start kernel."""
    with open(path, 'rb') as handle:
        data = handle.read(START_STEPS_LIMIT + 1)
    if len(data) > START_STEPS_LIMIT or hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError("The start kernel's step record does not have the bytes the controller read")
    record = json.loads(data)
    if not start_kernel or record['identity']['sha256'] != start_kernel:
        raise RuntimeError('The step record is not about this start kernel')
    if not all(re.fullmatch(r'[0-9a-f]{64}\.json', name) for name in record['steps']):
        raise RuntimeError('The step record names a file that is none of a step')
    return {f'{START_STEPS}/{name}': text.encode() for name, text in record['steps'].items()}


def check_reuse_files(check_reuse, record, start_kernel):
    """({sandbox path: bytes} for "check_reuse", why the step record [path, sha256] is not among them or None). A record
    that is gone or was made again since the controller read it only means that the checks run."""
    files = {CHECK_REUSE: b'on\n'} if check_reuse else {}
    if not files or not record:
        return files, None
    try:
        return {**files, **start_steps(*record, start_kernel)}, None
    except Exception as error:  # whatever it is, the episode can go on without the record
        return files, f'{type(error).__name__}: {error}'


def start_guide(files, guide):
    """The verified sandbox files with the task guide worded for a start-kernel episode; raises unless
    the guide has the from-scratch sentence exactly once."""
    text = files[guide].decode() if guide in files else ''
    text, found = NO_STARTER.subn(START_GUIDE, text)
    if found != 1:
        raise RuntimeError(f'The guide {guide} does not state once that there is no starter')
    return {**files, guide: NO_PRELOADED.sub('', text).encode()}


def mask_mounts(image_opt, empty, masks, occupied):
    """enroot --mount arguments covering each mask path with `empty` (an empty directory) or
    `empty`.file (an empty file), mounted read-only over the image's entry. Every path must be a plain
    path under /opt whose components are real directories in the image and whose entry is a
    directory or a regular file; it may neither be nor contain nor lie inside an `occupied` sandbox
    path (a verified file or bind). A path the image does not have stops the sandbox from starting."""
    mounts = []
    for path in masks:
        relative = Path(path).relative_to(OPT) if path.startswith(OPT + '/') else None
        if (relative is None or str(relative) == '.' or OPT + '/' + relative.as_posix() != path
                or any(part in ('', '.', '..') or part.startswith('.') for part in relative.parts)):
            raise RuntimeError(f'A sandbox mask outside {OPT}: {path!r}')
        for other in occupied:
            if other == path or other.startswith(path + '/') or path.startswith(other + '/'):
                raise RuntimeError(f'A sandbox mask {path} covers or lies in {other}')
        entry = Path(image_opt)
        for part in relative.parts[:-1]:
            entry = entry / part
            if entry.is_symlink() or not entry.is_dir():
                raise RuntimeError(f'Sandbox mask {path}: {entry.name} is not a directory in the image')
        entry = entry / relative.parts[-1]
        if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
            raise RuntimeError(f'Sandbox mask {path} is not a directory or file in the image')
        source = empty if entry.is_dir() else Path(str(empty) + '.file')
        mounts += ['--mount', f'{source}:{path}:none:bind,ro,nosuid,nodev']
    return mounts


DOCS = '/opt/tirx-docs'
OPT = '/opt'
# Directories of /opt where tasks' files are mounted: always private views, whatever the task.
VIEW_DIRECTORIES = ('tirx-docs', 'tirx-tasks')
# Names of the files mounted into sandboxes (task files, oracles, guides, the entry script): an empty
# one in the image is another sandbox's leftover mount point. Other empty files (markers) are shown.
LEFTOVER_SUFFIXES = ('.py', '.json', '.md')


def opt_view(image_opt, view, files, binds=None, masks=()):
    """enroot --mount arguments for a private /opt: the `view` directory (on the worker's private
    tmpfs) holds the verified files {sandbox path under /opt: bytes} (task file, oracle, guide, gate
    files) and one placeholder per image entry, each bind-mounted read-only from the image; `binds`
    {name: host path} are mounted read-only at /opt/<name> over placeholders, and the `masks` paths
    are covered last (mask_mounts) by an empty directory or file beside the view.

    Sandboxes of several tasks share one node-local extraction, and a file mount with x-create used
    to leave an empty mount point there for every task's file, so `ls /opt`, `ls /opt/tirx-tasks` and
    `ls /opt/tirx-docs` listed the other tasks' oracle, task and guide names. Empty .py, .json and .md
    files in the image's directories are such leftovers and are not shown; VIEW_DIRECTORIES and directories
    holding a verified file are views themselves, and nothing is created in the extraction."""
    image_opt, view, binds = Path(image_opt), Path(view), binds or {}
    view.mkdir()
    for destination, data in sorted(files.items()):
        relative = Path(destination).relative_to(OPT) if destination.startswith(OPT + '/') else None
        if relative is None or any(part in ('', '.', '..') for part in relative.parts):
            raise RuntimeError(f'A sandbox file outside {OPT}: {destination!r}')
        (view / relative.parent).mkdir(parents=True, exist_ok=True)
        (view / relative).write_bytes(data)
    for name in binds:
        if '/' in name or name in ('', '.', '..') or (view / name).exists():
            raise RuntimeError(f'Invalid {OPT} bind: {name!r}')
        (view / name).touch()
    for name in VIEW_DIRECTORIES:
        if (image_opt / name).is_dir() and not (image_opt / name).is_symlink():
            (view / name).mkdir(exist_ok=True)
    mounts = ['--mount', f'{view}:{OPT}:none:bind,ro,nosuid,nodev']

    def mirror(image, here, sandbox):
        if not image.is_dir() or image.is_symlink():
            return
        for entry in sorted(image.iterdir()):
            target = here / entry.name
            if target.is_dir() and not target.is_symlink():
                if entry.is_dir() and not entry.is_symlink():
                    mirror(entry, target, f'{sandbox}/{entry.name}')
                continue
            if os.path.lexists(target):
                continue
            if entry.is_symlink():
                os.symlink(os.readlink(entry), target)
            elif entry.is_dir():
                target.mkdir()
                mounts.extend(['--mount', f'{entry}:{sandbox}/{entry.name}:none:rbind,ro,nosuid,nodev'])
            elif entry.is_file() and (entry.stat().st_size > 0 or not entry.name.endswith(LEFTOVER_SUFFIXES)):
                target.touch()
                mounts.extend(['--mount', f'{entry}:{sandbox}/{entry.name}:none:bind,ro,nosuid,nodev'])

    mirror(image_opt, view, OPT)
    for name, source in sorted(binds.items()):
        mounts += ['--mount', f'{source}:{OPT}/{name}:none:bind,ro,nosuid,nodev']
    if masks:
        empty = view.with_name('empty')
        mounts += mask_mounts(image_opt, empty, masks, [*files, *(f'{OPT}/{name}' for name in binds)])
        empty.mkdir(mode=0o555)
        Path(str(empty) + '.file').touch(mode=0o444)
    for directory, dirnames, filenames in os.walk(view, topdown=False):
        for name in filenames:
            if not os.path.islink(os.path.join(directory, name)):
                os.chmod(os.path.join(directory, name), 0o444)
        os.chmod(directory, 0o555)
    return mounts


# The trusted CPU gate's files (task_registry.GATE_FILES): the executor pins exactly these
# (executor.json gate_files: task_registry.gate_file_pins), and the worker mounts this checkout's
# verified copies over the image's, for every task, as it mounts a task specification. The source
# contract (factory_contract.py and the exploration_contract.py it imports) is pinned with them, so a
# contract message can change by re-promoting an executor instead of rebuilding the image. An
# executor promoted before gate pins existed pins none, and one promoted before the contracts were
# pinned pins only LEGACY_GATE_FILES; their sandboxes keep the image's copies of the rest. Only an executor that
# pins load_check.py has the load check; the CPU gate alone decides for the others.
GATE_FILES = ('cpu_gate.py', 'checker_compat.py', 'harness_check.py', 'check_record.py', 'factory_contract.py',
              'exploration_contract.py', 'public_case.py', 'endless_iteration.py', 'load_check.py')
GATE_FILES_WITHOUT_LOAD_CHECK = tuple(name for name in GATE_FILES if name not in ('endless_iteration.py', 'load_check.py'))
LEGACY_GATE_FILES = ('cpu_gate.py', 'checker_compat.py', 'harness_check.py')


def gate_files(pins, root=SPEC_ROOT):
    """{sandbox path: verified bytes} of the pinned gate files; empty when the executor pins none."""
    if pins == {}:
        return {}
    accepted = [{f'/opt/{name}': name for name in names} for names in (GATE_FILES, GATE_FILES_WITHOUT_LOAD_CHECK, LEGACY_GATE_FILES)]
    expected = next((names for names in accepted if isinstance(pins, dict) and set(pins) == set(names)), None)
    if expected is None:
        raise RuntimeError(f'The executor must pin exactly the gate files {sorted(accepted[0])} '
                           f'(or, promoted earlier, {sorted(accepted[1])} or {sorted(accepted[2])}); re-validate and re-promote it')
    files = {}
    for destination, source in expected.items():
        pin = pins[destination]
        if not isinstance(pin, dict) or pin.get('source') != source:
            raise RuntimeError(f'Gate file {destination} must come from {source}')
        data = _read_spec_file(root, source)
        if hashlib.sha256(data).hexdigest() != pin.get('sha256'):
            raise RuntimeError(f"Gate file {source} does not match the executor's pin; "
                               're-validate and re-promote the executor')
        files[destination] = data
    return files


# On PYTHONPATH in the model's commands only: run_tool.py seeds a sitecustomize.py there (endless_iteration.py).
COMMAND_PYTHON = '/workspace/.tirx/python'
# Read by a command's shell when it starts (BASH_ENV). That shell is process 1 of the sandbox, so every process still
# running when it ends is killed; its EXIT trap counts them, after a moment for those that are ending (the tee of
# `> >(tee log)`), and writes the count to COMMAND_ENDED, a file of the worker's: the command may have redirected its
# output. A command that replaces the shell (exec) or sets its own EXIT trap writes none. Built-in commands only, but for
# the sleep. With an EXIT trap bash also handles the signals that end it, and one of them (`pkill -f X`, whose own
# command line has the X) then ended the shell; without a handler the kernel keeps them from a process 1. So each is
# trapped with a command that does nothing. The shell's children get these signals as they would without the trap; a
# `wait` during which one arrives returns early. A child that a signal reaches before it has become its program would
# still run the EXIT trap, hence BASHPID.
# The shell closes its output before it counts, so that a tee of it ends, and drops the command's other traps.
# `set -v` prints the EXIT trap's text to the command's output, so that is short.
COMMAND_END = '/opt/tirx-command-end.sh'
COMMAND_ENDED = '/run/tirx-command-ended'
COMMAND_END_SOURCE = r"""unset BASH_ENV
if [ $$ = 1 ]; then
  tirx_running() {
    local IFS=' ' stat path; tirx_count=0
    for path in /proc/[0-9]*/stat; do
      if [ "$path" != /proc/1/stat ] && read -r stat < "$path"; then
        case ${stat##*) } in Z*|X*) ;; *) tirx_count=$((tirx_count + 1)) ;; esac
      fi
    done
  } 2>/dev/null
  tirx_end() {
    shopt -u failglob nullglob; tirx_running
    if [ $tirx_count != 0 ]; then /bin/sleep .2; tirx_running; fi
    if [ $tirx_count != 0 ]; then echo $tirx_count >| /run/tirx-command-ended; fi
  } 2>/dev/null
  tirx_quiet() { set +eufxv; }
  tirx_exit() { if [ $BASHPID = 1 ]; then exec >&- 2>&-; tirx_end; fi; }
  trap '{ trap - DEBUG RETURN ERR; tirx_quiet; } 2>/dev/null; tirx_exit' EXIT
  trap : HUP INT USR1 USR2 PIPE ALRM TERM XCPU XFSZ VTALRM
fi
"""


# A command's program and arguments but for the command. unshare ignores TERM and INT, and what it starts inherits that:
# `kill PID` of a process that the command had started did nothing. They have their default effect again here.
COMMAND_ARGV = ['/usr/bin/env', '--default-signal=TERM,INT', 'PYTHONPATH=' + COMMAND_PYTHON, 'BASH_ENV=' + COMMAND_END,
                '/bin/bash', '-c']


def take_ended(path):
    """The count that the last command's shell wrote to `path` (COMMAND_ENDED), or None; the file is emptied for the next."""
    with open(path, 'r+b') as file:
        text = file.read(16)
        file.truncate(0)
    return int(text) if re.fullmatch(rb'[1-9][0-9]{0,3}\n', text) else None


def sandbox_environment(task, cpus):
    """The exact environment of every sandbox command; NumSim's build identity depends on it."""
    # /run/tirx-loader is the worker's read-only CUDA stub directory; the image-build prebuild has
    # no such mount, where the same (then missing) entry is ignored by the dynamic loader.
    return ['PATH=/opt/venv/bin:/opt/cargo/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin',
            'HOME=/workspace', 'CARGO_HOME=/workspace/cargo', 'RUSTUP_HOME=/opt/rustup', f'TIRX_TASK={task}',
            'CARGO_NET_OFFLINE=true',
            f'OMP_NUM_THREADS={cpus}', f'OPENBLAS_NUM_THREADS={cpus}',
            'TVM_FFI_CACHE_DIR=/tmp/tvm-ffi', 'TVM_CACHE_DIR=/tmp/tvm-cache', 'LD_LIBRARY_PATH=/run/tirx-loader',
            'CUDA_VISIBLE_DEVICES=', 'NVIDIA_VISIBLE_DEVICES=void']


def cpu_model():
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        key, _, value = line.partition(':')
        if key.strip() == 'model name':
            return value.strip()
    return ''


# Flags that report speculative-execution mitigations (MSRs the kernel uses), not instructions a
# compiler can emit. Nodes of one CPU model differ in these with microcode and kernel versions.
MITIGATION_FLAGS = frozenset(('arch_capabilities', 'flush_l1d', 'ibpb', 'ibrs', 'ibrs_enhanced',
                              'intel_stibp', 'md_clear', 'spec_ctrl', 'ssbd', 'stibp'))


def cpu_flags():
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        key, _, value = line.partition(':')
        if key.strip() == 'flags':
            return value.split()
    return []


def _identity(flags):
    return hashlib.sha256(f'{cpu_model()}\n{" ".join(sorted(flags))}'.encode()).hexdigest()


def cpu_identity():
    """Generated code uses target-cpu=native, which the harness keys only as the literal 'native'."""
    return _identity(cpu_flags())


def compatible_cpu_identities():
    """This node's identity with any combination of mitigation flags: the same instruction set.

    A manifest records only the hash of its build node's flags, so a node that differs from the
    build node only in mitigation flags matches one of these.
    """
    isa = sorted(set(cpu_flags()) - MITIGATION_FLAGS)
    mitigations = sorted(MITIGATION_FLAGS)
    return {_identity(isa + [flag for bit, flag in enumerate(mitigations) if mask >> bit & 1])
            for mask in range(1 << len(mitigations))}


def _seed_path(relative):
    path = Path(relative)
    if (path.is_absolute() or not path.parts or path.parts[0] not in SEED_PARTS
            or any(part in ('', '.', '..') for part in path.parts)):
        raise ValueError(f'Unexpected seed path: {relative}')
    return path


def _copy_hashed(source, target):
    """Copy without following a final symlink; return (sha256, size) of the bytes written."""
    digest, size = hashlib.sha256(), 0
    with open(os.open(source, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as reader, \
            open(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as writer:
        while chunk := reader.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
            writer.write(chunk)
    return digest.hexdigest(), size


def export_build_cache(build, destination):
    """Trusted image build only: copy a finished build cache's dependency builds with a manifest."""
    build, destination = Path(build), Path(destination)
    destination.mkdir(mode=0o755)
    entries, total = [], 0
    for part in SEED_PARTS:
        if not (build / part).is_dir() or (build / part).is_symlink():
            raise RuntimeError(f'NumSim build cache lacks {part}/')
        for directory, dirnames, filenames in os.walk(build / part):
            dirnames.sort()
            names = sorted(dirnames) + sorted(filenames)
            for source in ([build / part] if directory == str(build / part) else []) + [
                    Path(directory) / name for name in names]:
                relative = source.relative_to(build)
                target = destination / relative
                metadata = source.lstat()
                entry = {'path': str(relative), 'mode': metadata.st_mode & 0o755,
                         'mtime_ns': metadata.st_mtime_ns}
                if source.is_symlink():
                    link = os.readlink(source)
                    if os.path.isabs(link) or not (source.parent / link).resolve().is_relative_to(build.resolve()):
                        raise RuntimeError(f'NumSim build cache symlink leaves the cache: {relative}')
                    entry.update(type='symlink', target=link)
                    os.symlink(link, target)
                elif source.is_dir():
                    entry['type'] = 'dir'
                    target.mkdir(mode=0o755)
                elif source.is_file():
                    digest, size = _copy_hashed(source, target)
                    target.chmod(0o444)
                    entry.update(type='file', size=size, sha256=digest)
                    total += size
                else:
                    raise RuntimeError(f'Unsupported file in NumSim build cache: {relative}')
                entries.append(entry)
    manifest = {'format': 1, 'cpu': cpu_identity(), 'cpu_model': cpu_model(), 'bytes': total,
                'entries': entries, 'dependency_keys': sorted(os.listdir(build / 'dependencies'))}
    encoded = json.dumps(manifest, indent=1, sort_keys=True).encode()
    (destination / 'manifest.json').write_bytes(encoded)
    (destination / 'manifest.json').chmod(0o444)
    return {'manifest_sha256': hashlib.sha256(encoded).hexdigest(), 'bytes': total, 'entries': len(entries),
            'dependency_keys': manifest['dependency_keys'], 'cpu': manifest['cpu'],
            'cpu_model': manifest['cpu_model']}


def seed_build_cache(seed, expected_sha256, workspace):
    """Copy a verified prebuilt cache into a fresh workspace; any mismatch leaves a cold workspace.

    Files are hashed as they are written, so the bytes the sandbox sees are the bytes in the
    manifest whose SHA-256 is pinned by the image's task provenance.
    """
    started = time.monotonic()
    cache = Path(workspace) / '.cache'
    try:
        if cache.exists() or cache.is_symlink():
            raise RuntimeError('Workspace is not fresh')
        encoded = (Path(seed) / 'manifest.json').read_bytes()
        if hashlib.sha256(encoded).hexdigest() != expected_sha256:
            raise RuntimeError('Prebuilt manifest hash mismatch')
        manifest = json.loads(encoded)
        if manifest.get('format') != 1:
            raise RuntimeError('Unknown prebuilt manifest format')
        if manifest.get('cpu') not in compatible_cpu_identities():
            raise RuntimeError(f'Prebuilt for a different CPU ({manifest.get("cpu_model")}, '
                               f'this node: {cpu_model()})')
        build = Path(workspace) / BUILD_CACHE
        build.mkdir(mode=0o700, parents=True)
        for directory in (cache, build.parent, build):
            directory.chmod(0o700)
        times = []
        for entry in manifest['entries']:
            relative = _seed_path(entry['path'])
            target = build / relative
            if entry['type'] == 'dir':
                target.mkdir(mode=0o700)
            elif entry['type'] == 'symlink':
                if os.path.isabs(entry['target']) or not os.path.normpath(
                        relative.parent / entry['target']).startswith(relative.parts[0] + os.sep):
                    raise RuntimeError(f'Prebuilt symlink leaves the cache: {relative}')
                os.symlink(entry['target'], target)
                continue
            elif entry['type'] == 'file':
                digest, size = _copy_hashed(Path(seed) / relative, target)
                if digest != entry['sha256'] or size != entry['size']:
                    raise RuntimeError(f'Prebuilt file hash mismatch: {relative}')
            else:
                raise RuntimeError(f'Unknown prebuilt entry type: {entry["type"]}')
            os.chmod(target, ((entry['mode'] & 0o755) | 0o600) if entry['type'] == 'file' else 0o700)
            times.append((target, entry['mtime_ns']))
        # Cargo fingerprints compare mtimes; restore them (directories last, deepest first).
        for target, mtime in sorted(times, key=lambda item: (item[0].is_dir(), -len(item[0].parts))):
            os.utime(target, ns=(mtime, mtime))
        return {'seeded': True, 'manifest_sha256': expected_sha256, 'bytes': manifest['bytes'],
                'entries': len(manifest['entries']), 'seconds': round(time.monotonic() - started, 3)}
    except Exception as error:
        shutil.rmtree(cache, ignore_errors=True)
        return {'seeded': False, 'reason': f'{type(error).__name__}: {error}',
                'seconds': round(time.monotonic() - started, 3)}


def seed_from_image(rootfs, workspace):
    """The image's prebuilt cache, pinned by its /opt/task-provenance.json entry."""
    seed = Path(rootfs) / PREBUILT
    if not (seed / 'manifest.json').is_file():
        return {'seeded': False, 'reason': 'This image has no prebuilt NumSim cache', 'seconds': 0}
    try:
        provenance = json.loads((Path(rootfs) / 'opt/task-provenance.json').read_text())
        expected = provenance['/' + str(PREBUILT / 'manifest.json')]
    except (OSError, ValueError, KeyError) as error:
        return {'seeded': False, 'reason': f'Prebuilt manifest is not in task provenance: {error}', 'seconds': 0}
    return seed_build_cache(seed, expected, workspace)


def seed_from_layer(cache, expected_sha256, workspace):
    """A prebuilt cache built for this node's CPU beside the image (prebuild_numsim_layer.py), pinned
    by the SHA-256 of its manifest that the controller read from the layer's layer.json."""
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64:
        return {'seeded': False, 'reason': 'The NumSim layer has no manifest pin', 'seconds': 0}
    return {**seed_build_cache(cache, expected_sha256, workspace), 'layer': str(cache)}


def dependency_builds(workspace):
    """Identity of each NumSim dependency build present (inode and mtime of its manifest)."""
    root = Path(workspace) / BUILD_CACHE / 'dependencies'
    if root.is_symlink() or not root.is_dir():
        return {}
    state = {}
    for name in sorted(os.listdir(root))[:64]:
        manifest = root / name / 'manifest.json'
        if (root / name).is_symlink() or manifest.is_symlink():
            state[name] = None
            continue
        try:
            metadata = manifest.lstat()
            state[name] = [metadata.st_ino, metadata.st_mtime_ns]
        except OSError:
            state[name] = None
    return state


def cache_outcome(seed, before, after):
    """A hit means a verified prebuilt seed and no dependency build during the command."""
    built = sorted(name for name in after if after[name] is None or before.get(name) != after[name])
    return {'seeded': bool(seed and seed.get('seeded')),
            'cache_hit': bool(seed and seed.get('seeded')) and not built, 'dependency_builds': built}


def step_memory_cgroups():
    """[(memory.max, cgroup directory)] of this worker's Slurm step cgroups with a finite limit."""
    relative = Path(Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]).relative_to('/')
    current = Path('/sys/fs/cgroup') / relative
    limits = []
    while any(part.startswith('step_') for part in current.parts):
        file = current / 'memory.max'
        if file.exists() and file.read_text().strip() != 'max':
            limits.append((int(file.read_text()), current))
        current = current.parent
    return limits


def step_memory_limit():
    limits = step_memory_cgroups()
    if not limits:
        raise RuntimeError('A finite Slurm STEP memory cgroup is required')
    return min(limit for limit, _ in limits)


def oom_kills():
    """How many processes the kernel's OOM killer has ended under this worker's binding step memory
    limit (memory.events oom_kill, which counts the cgroup's whole subtree), or None when it cannot
    be read. The difference around a request tells a kill at the memory limit from other SIGKILLs."""
    try:
        _, cgroup = min(step_memory_cgroups(), key=lambda item: item[0])
        for line in (cgroup / 'memory.events').read_text().splitlines():
            name, _, value = line.partition(' ')
            if name == 'oom_kill':
                return int(value)
    except (OSError, ValueError, IndexError):
        pass
    return None


# How often execute samples the CPU time of a request's processes, and the share of the per-process
# CPU-time limit (RLIMIT_CPU, enroot_entry.py) a process that then vanished must have reached to count
# as killed at it (core.CPU_LIMIT_FRACTION). Between samples a process gains at most the interval
# times its threads (the sandbox's CPUs, at most 8): 4 s, under 1% of a command's or a gate's limit.
CPU_SAMPLE_SECONDS = .5
CPU_LIMIT_FRACTION = .95


def process_table():
    """{pid: (parent pid, CPU seconds of all its threads)} of the processes this worker can see."""
    ticks = os.sysconf('SC_CLK_TCK')
    table = {}
    for entry in os.scandir('/proc'):
        if not entry.name.isdigit():
            continue
        try:
            with open(f'/proc/{entry.name}/stat', 'rb') as handle:
                fields = handle.read().rsplit(b')', 1)[1].split()
        except (OSError, IndexError):
            continue  # exited while being read
        # After the command name: state, ppid, ... utime and stime are fields 14 and 15 of stat(5).
        table[int(entry.name)] = (int(fields[1]), (int(fields[11]) + int(fields[12])) / ticks)
    return table


class CpuLimitWatch:
    """Counts the descendants of one process that vanished after using nearly the per-process
    CPU-time limit: the kernel killed them at RLIMIT_CPU. It is the sandbox's own evidence of such a
    kill, which a pipe or a later command hides from the exit status. A process that ends by itself
    within the last 5% of the limit counts too; the limit is the command's wall-clock limit, so such
    a process is rare."""

    def __init__(self, root, limit):
        self.root, self.threshold = root, CPU_LIMIT_FRACTION * limit
        self.seen, self.kills, self.next = {}, 0, 0.

    def sample(self, final=False):
        if not final and time.monotonic() < self.next:
            return
        self.next = time.monotonic() + CPU_SAMPLE_SECONDS
        table = process_table() if not final else {}
        live, frontier = {}, {self.root}
        while frontier:  # the root's descendants, breadth first
            frontier = {pid for pid, (parent, _) in table.items() if parent in frontier and pid not in live}
            live.update((pid, table[pid][1]) for pid in frontier)
        self.kills += sum(1 for pid, cpu in self.seen.items() if pid not in live and cpu >= self.threshold)
        self.seen = live


def cpu_time_limit(method, wall_seconds, cpus):
    """The per-process CPU-time limit (RLIMIT_CPU, seconds) of a request whose wall-clock limit is
    wall_seconds, in a sandbox allotted `cpus` hardware threads. The CPU gate's budget is wall-clock
    time: RLIMIT_CPU counts every thread of a process, so a limit equal to the budget stopped a
    multithreaded checker at about budget / cpus of wall time (v12d/v12e: 133 gates killed at about
    156 s of a 600 s budget). The model's commands (run) are timed the same way and run the same
    checker (harness_check; v12e: 106 killed at the per-command limit's CPU time, none timed out).
    Their limit is therefore the wall-clock limit on every allotted thread, and the wall-clock limit
    (execute's timeout) is the one that binds. Other requests (artifact, snapshot) keep the wall-clock
    limit as their CPU-time limit."""
    return wall_seconds * cpus if method in ('cpu_gate', 'run') else wall_seconds


# ---- GPU tool requests from inside a command (the GPU tools' channel; gpu_run.GpuRunner.serve) -----
#
# A GPU tool in the sandbox (gpu_channel.py) writes a request directory under /workspace/.tirx/requests
# and waits. While a `run` that allows it executes, this worker takes one request at a time: it reads
# the directory without following links, marks it accepted, passes it to the controller as an event
# line on stdout and writes the controller's reply (its next stdin line) as response.json, with its
# text as result.txt beside it (the tool removes both; they stay only when the tool was stopped before
# the reply came). The command's wall-clock limit pauses while a request is out, up to GPU_PAUSE_CAP in all.
# A tool stopped by a signal writes `cancel` in its directory: the worker passes that on as a gpu_cancel
# event, and the controller withdraws the request if it has not been sent to the GPU yet. The
# controller may send gpu_status lines (the request's place in its queue) before the reply; each is
# written as status.json for the waiting tool to print.
GPU_REQUESTS = ('.tirx', 'requests')
GPU_REQUEST_LIMIT = 1024**2              # request.json
GPU_INPUT_LIMIT = 33 * 1024**2           # inputs.tar: at most 32 MiB of files, with the tar headers
GPU_REPLY_LIMIT = 128 * 1024**2          # one reply line from the controller
GPU_PAUSE_CAP = 3600                     # seconds a command's limit may pause for GPU requests in all


def _directory_fd(name, dir_fd=None):
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)


def gpu_requests_fd(workspace):
    """A descriptor of <workspace>/.tirx/requests reached without following links, or None."""
    fd = _directory_fd(str(workspace))
    try:
        for part in GPU_REQUESTS:
            following = _directory_fd(part, dir_fd=fd)
            os.close(fd)
            fd = following
        return fd
    except OSError:
        os.close(fd)
        return None


def _read_regular(dir_fd, name, limit):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=dir_fd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f'{name} is not a regular file')
        if info.st_size > limit:
            raise ValueError(f'{name} exceeds {limit // 1024**2} MiB')
        with os.fdopen(os.dup(fd), 'rb') as handle:
            data = handle.read(limit + 1)
        if len(data) > limit:
            raise ValueError(f'{name} exceeds {limit // 1024**2} MiB')
        return data
    finally:
        os.close(fd)


def _write_new(dir_fd, name, data):
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o644, dir_fd=dir_fd)
    with os.fdopen(fd, 'wb') as handle:
        handle.write(data)


def gpu_request_names(workspace):
    """The request directories there now (a command's requests are only the ones made after it starts)."""
    fd = gpu_requests_fd(workspace)
    if fd is None:
        return set()
    try:
        return set(os.listdir(fd))
    finally:
        os.close(fd)


def next_gpu_request(workspace, seen):
    """(name, request, inputs, error) of the oldest new request directory, marked accepted; or None.
    A name that is not a plain directory is skipped without being followed."""
    fd = gpu_requests_fd(workspace)
    if fd is None:
        return None
    try:
        for name in sorted(os.listdir(fd)):
            if name.startswith('.') or name in seen:
                continue
            seen.add(name)
            try:
                sub = _directory_fd(name, dir_fd=fd)
            except OSError:
                continue
            try:
                try:
                    _write_new(sub, 'accepted', b'')
                except OSError:
                    continue  # not ours to answer (made by the command itself, or gone)
                try:
                    request = json.loads(_read_regular(sub, 'request.json', GPU_REQUEST_LIMIT))
                    inputs = _read_regular(sub, 'inputs.tar', GPU_INPUT_LIMIT)
                    if not isinstance(request, dict):
                        raise ValueError('request.json is not a JSON object')
                except (OSError, ValueError) as error:
                    return name, None, b'', str(error)
                return name, request, inputs, None
            finally:
                os.close(sub)
        return None
    finally:
        os.close(fd)


def _replace(sub, name, data):
    """Write `name` in the directory `sub` whole (a new .part file renamed over it, links never followed)."""
    part = name + '.part'
    try:
        os.unlink(part, dir_fd=sub)
    except OSError:
        pass
    _write_new(sub, part, data)
    os.rename(part, name, src_dir_fd=sub, dst_dir_fd=sub)


def result_text(response):
    """result.txt of a reply: what the tool would have printed, for a tool stopped before the reply came."""
    lines = [str(response.get('output') or '').rstrip('\n')]
    unsaved = [entry.get('path') for entry in response.get('files') or [] if isinstance(entry, dict)]
    if unsaved:
        lines.append('Not saved, because the command was stopped before this result arrived: '
                     + ', '.join(str(path) for path in unsaved))
    return '\n'.join(filter(None, lines)) + '\n'


def write_gpu_response(workspace, name, response):
    """Answer request `name` (response.json, written whole, after its text as result.txt); False when
    its directory is gone."""
    return _write_request_files(workspace, name, [('result.txt', result_text(response).encode()),
                                                  ('response.json', json.dumps(response).encode())])


def write_gpu_status(workspace, name, status):
    """The request's status (status.json) for the waiting tool; False when its directory is gone."""
    return _write_request_files(workspace, name, [('status.json', json.dumps(status).encode())])


def _write_request_files(workspace, name, files):
    fd = gpu_requests_fd(workspace)
    if fd is None:
        return False
    try:
        sub = _directory_fd(name, dir_fd=fd)
    except OSError:
        os.close(fd)
        return False
    try:
        for file, data in files:
            _replace(sub, file, data)
        return True
    except OSError:
        return False
    finally:
        os.close(sub)
        os.close(fd)


def gpu_request_cancelled(workspace, name):
    """Whether the tool that made request `name` was stopped (it wrote `cancel` there)."""
    fd = gpu_requests_fd(workspace)
    if fd is None:
        return False
    try:
        sub = _directory_fd(name, dir_fd=fd)
    except OSError:
        os.close(fd)
        return False
    try:
        os.stat('cancel', dir_fd=sub, follow_symlinks=False)
        return True
    except OSError:
        return False
    finally:
        os.close(sub)
        os.close(fd)


class GpuChannel:
    """One command's GPU-tool requests: forwarded to the controller one at a time (`out` on stdout,
    replies read from `reply_fd`), with the time they were out, to pause the command's limit."""

    CANCEL_POLL = 0.2  # seconds between looks for the outstanding request's withdrawal

    def __init__(self, workspace, out=None, reply_fd=0):
        self.workspace, self.out, self.reply_fd = workspace, out or sys.stdout, reply_fd
        self.seen = gpu_request_names(workspace)
        self.outstanding = self.started = None
        self.cancel_sent, self.next_cancel_look = False, 0.0
        self.paused, self.count, self.buffer = 0.0, 0, bytearray()

    def pause(self):
        """Seconds the command's wall-clock limit is paused for: GPU requests out, capped."""
        current = time.monotonic() - self.started if self.outstanding else 0.0
        return min(self.paused + current, GPU_PAUSE_CAP)

    def poll(self, wait=0.0):
        """Forward one new request when none is out; otherwise take the controller's reply if it came."""
        if self.outstanding is None:
            found = next_gpu_request(self.workspace, self.seen)
            if found is None:
                return
            name, request, inputs, error = found
            if error is not None:
                write_gpu_response(self.workspace, name, {'exit_code': 2, 'output': f'GPU request refused: {error}'})
                return
            if gpu_request_cancelled(self.workspace, name):  # its tool was stopped before it was taken
                write_gpu_response(self.workspace, name, {'exit_code': 1, 'cancelled': True,
                                                          'output': 'GPU request withdrawn: nothing ran.'})
                return
            self.count += 1
            self.outstanding, self.started = name, time.monotonic()
            self.cancel_sent, self.next_cancel_look = False, time.monotonic() + self.CANCEL_POLL
            print(json.dumps({'event': 'gpu_request', 'id': name, 'request': request,
                              'inputs': base64.b64encode(inputs).decode()}), file=self.out, flush=True)
            return
        if not self.cancel_sent and time.monotonic() >= self.next_cancel_look:
            self.next_cancel_look = time.monotonic() + self.CANCEL_POLL
            if gpu_request_cancelled(self.workspace, self.outstanding):
                self.cancel_sent = True
                print(json.dumps({'event': 'gpu_cancel', 'id': self.outstanding}), file=self.out, flush=True)
        ready, _, _ = select.select([self.reply_fd], [], [], wait)
        if ready:
            chunk = os.read(self.reply_fd, 1 << 20)
            if not chunk:
                raise RuntimeError('The controller closed the RPC channel')
            self.buffer.extend(chunk)
            if len(self.buffer) > GPU_REPLY_LIMIT:
                raise RuntimeError('GPU reply exceeds limit')
        while b'\n' in self.buffer and self.outstanding is not None:
            line, _, rest = bytes(self.buffer).partition(b'\n')
            self.buffer = bytearray(rest)
            message = json.loads(line)
            if message.get('method') == 'gpu_status':
                if message.get('id') == self.outstanding and isinstance(message.get('status'), dict):
                    write_gpu_status(self.workspace, self.outstanding, message['status'])
                continue
            if message.get('method') != 'gpu_response' or message.get('id') != self.outstanding:
                raise RuntimeError('Unexpected RPC message during a command')
            response = message.get('response') if isinstance(message.get('response'), dict) else {
                'exit_code': 1, 'output': 'GPU request failed: no reply'}
            write_gpu_response(self.workspace, self.outstanding, response)
            self.paused += time.monotonic() - self.started
            self.outstanding = None

    def drain(self, seconds=4 * GPU_PAUSE_CAP):
        """After the command ended: take the reply still due, so the RPC stays in step."""
        end = time.monotonic() + seconds
        while self.outstanding is not None and time.monotonic() < end:
            self.poll(wait=1.0)


def command_limit(timeout):
    """The variable that tells a command when its wall-clock limit ends (harness_check.time_left)."""
    return f'TIRX_COMMAND_LIMIT={timeout} {time.time() + timeout:.0f}'


def gate_limit(timeout):
    """The same for the CPU gate, under a name of its own: a command's checks leave time for the steps after them
    (harness_check.end_run_seconds)."""
    return f'TIRX_GATE_LIMIT={timeout} {time.time() + timeout:.0f}'


def execute(argv, *, timeout, limit, input_bytes=None, env=None, cpu_limit=None, gpu=None):
    """Run argv with a wall-clock timeout and capped output. cpu_limit: the per-process CPU-time
    limit of argv's processes; the result then counts the processes killed at it (CpuLimitWatch).
    gpu: the workspace whose GPU-tool requests the command may send (GpuChannel), or None."""
    # A regular temporary input file avoids deadlocks when source is larger
    # than a pipe buffer. It is never mounted into the candidate filesystem.
    import tempfile
    with tempfile.TemporaryFile() as source:
        if input_bytes:
            source.write(input_bytes)
            source.seek(0)
        channel = gpu if isinstance(gpu, GpuChannel) or gpu is None else GpuChannel(gpu)
        proc = subprocess.Popen(argv, stdin=source, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env)
        captured = {'stdout': bytearray(), 'stderr': bytearray()}
        totals = {'stdout': 0, 'stderr': 0}
        begun = time.monotonic()
        deadline = begun + timeout
        timed_out = False
        watch = CpuLimitWatch(proc.pid, cpu_limit) if cpu_limit else None
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ, 'stdout')
                selector.register(proc.stderr, selectors.EVENT_READ, 'stderr')
                while selector.get_map():
                    if time.monotonic() >= deadline + (channel.pause() if channel else 0):
                        timed_out = True
                        proc.kill()
                        break
                    if watch:
                        watch.sample()
                    if channel:
                        channel.poll()
                    for key, _ in selector.select(.1):
                        chunk = os.read(key.fileobj.fileno(), 8192)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        name = key.data
                        totals[name] += len(chunk)
                        cap = limit if name == 'stdout' else 16000
                        captured[name].extend(chunk[:max(0, cap - len(captured[name]))])
            if proc.poll() is None:
                proc.wait(timeout=max(.1, deadline + (channel.pause() if channel else 0) - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            ended = time.monotonic()
            proc.stdout.close()
            proc.stderr.close()
            if channel:
                channel.drain()
        cpu_limit_kills = None
        if watch:
            # Processes still running at the wall-clock limit were killed by it, not by RLIMIT_CPU.
            if not timed_out:
                watch.sample(final=True)
            cpu_limit_kills = watch.kills
        return {'exit_code': proc.returncode, 'timed_out': timed_out, 'wall_seconds': round(ended - begun, 1),
                **({} if cpu_limit_kills is None else {'cpu_limit_kills': cpu_limit_kills}),
                **({} if channel is None else {'gpu_requests': channel.count,
                                               'gpu_paused_seconds': round(channel.paused, 3)}),
                'truncated': totals['stdout'] > limit or totals['stderr'] > 16000,
                'stdout_bytes': totals['stdout'], 'stderr_bytes': totals['stderr'],
                'stdout_limit': limit, 'stderr_limit': 16000,
                'stdout': bytes(captured['stdout']), 'stderr': bytes(captured['stderr'])}


def check_loader(loader, rootfs, names):
    """Validate a {library name: path in the rootfs} map before linking it into a sandbox."""
    if not isinstance(loader, dict) or set(loader) != names:
        raise ValueError('Unexpected loader library')
    for name, target in loader.items():
        resolved = (rootfs / str(target).lstrip('/')).resolve()
        if (not isinstance(target, str) or not target.startswith('/usr/local/cuda-') or '..' in target
                or '/compat/' in target or not resolved.is_file() or not resolved.is_relative_to(rootfs)
                or '/compat/' in str(resolved.relative_to(rootfs))
                or (name == 'libcuda.so.1') != (target.endswith('/stubs/libcuda.so'))):
            raise ValueError('Unexpected loader library: ' + name)
    return loader


def link_loader(directory, loader):
    directory.mkdir()
    for name, target in loader.items():
        (directory / name).symlink_to(target)  # resolved inside the sandbox's root


def read_artifact(path):
    """Read one regular file the sandbox exported, never following its links."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    with os.fdopen(fd, 'rb') as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > JUDGE_ARTIFACT_LIMIT:
            raise RuntimeError('Exported artifact is not a bounded regular file: ' + path.name)
        return handle.read()


def judge_prepare(request, *, args, rootfs, state, entry_script, environment, count):
    """The judge's prepare step in a fresh sandbox; returns its result and exported libraries."""
    files, entry = request['files'], request['entry']
    large_compile = request.get('large_compile') is True
    if entry not in JUDGE_ENTRIES or entry not in files or 'kernel.py' not in files:
        raise ValueError('Unknown trusted entry')
    if set(files) - JUDGE_FILES or not all(isinstance(v, str) for v in files.values()):
        raise ValueError('Unexpected upload name')
    loader = check_loader(request['loader'], rootfs, JUDGE_LOADER_NAMES)
    build = state / f'judge-build-{count}'
    build.mkdir()
    subprocess.run(['mount', '-t', 'tmpfs', '-o', f'size={args.workspace_size},mode=0755,nosuid,nodev',
                    'tmpfs', str(build)], check=True)
    try:
        trusted, work, libraries, system = (build / name for name in ('trusted', 'work', 'loader', 'system'))
        for directory in (trusted, system / 'mounts.d'):
            directory.mkdir(parents=True)
        for name, source in files.items():
            (trusted / name).write_text(source)
        link_loader(libraries, loader)
        # Owned by the worker's UID, which is 65534 inside the sandbox's namespace.
        work.mkdir(mode=0o700)
        for name in JUDGE_PRIVATE_DIRECTORIES:
            (work / '.kcoral' / name).mkdir(parents=True, mode=0o700)
        # x-create makes /opt/trusted and /work as empty mountpoints in the rootfs on first use,
        # like /opt/tirx-exec.py; the rootfs is remounted read-only before the worker runs.
        (system / 'mounts.d/10-judge-build.fstab').write_text(f"""
/proc /proc none rbind,ro,nosuid,nodev,noexec 0 -1
tmpfs /dev tmpfs x-create=dir,rw,nosuid,noexec,size=1m,mode=755 0 -1
/dev/null /dev/null none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/zero /dev/zero none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/random /dev/random none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/urandom /dev/urandom none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/full /dev/full none x-create=file,bind,rw,nosuid,noexec 0 -1
tmpfs /dev/shm tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=16m,mode=1777 0 -1
tmpfs /tmp tmpfs x-create=dir,rw,nosuid,nodev,size={args.workspace_size},mode=1777 0 -1
tmpfs /run tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=1m 0 -1
{libraries} /run/judge-loader none x-create=dir,bind,ro,nosuid,nodev 0 -1
{trusted} /opt/trusted none x-create=dir,bind,ro,nosuid,nodev 0 -1
{work} /work none x-create=dir,bind,rw,nosuid,nodev 0 -1
""".lstrip())
        # The judge's own limits for this worker (remote_executor._sandboxed) but for CPU time, the
        # build's own (JUDGE_PREPARE_CPU); the entry installs them as hard limits and prlimit then
        # sets the soft CPU limit.
        cpu = JUDGE_PREPARE_CPU[large_compile]
        memory, size = 34359738368, 1073741824
        private = {name: f'{JUDGE_PRIVATE}/{name}' for name in JUDGE_PRIVATE_DIRECTORIES}
        command = [
            'unshare', '--mount', '--pid', '--mount-proc', '--fork', '--kill-child', '--net', '--ipc', '--uts',
            sys.executable, str(Path(__file__).resolve()), '--sandbox-user',
            args.enroot, 'start', '--rc', str(state / 'rc'),
            '--mount', f'{entry_script}:/opt/tirx-exec.py:none:bind,ro,nosuid,nodev,x-create=file', rootfs.name,
            '/usr/bin/env', '-i', 'PATH=/opt/venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin',
            'LD_LIBRARY_PATH=/run/judge-loader', f"HOME={private['home']}",
            *(f"{key}={private['tmp']}" for key in ('TMPDIR', 'TMP', 'TEMP')),
            f"XDG_CACHE_HOME={private['cache']}", f"CUDA_CACHE_PATH={private['cuda']}",
            f"TRITON_CACHE_DIR={private['triton']}", f"TORCH_EXTENSIONS_DIR={private['extensions']}",
            f"TVM_FFI_CACHE_DIR={private['cache']}/tvm-ffi", 'PYTHONDONTWRITEBYTECODE=1', 'PYTHONNOUSERSITE=1',
            'OMP_NUM_THREADS=2', 'OPENBLAS_NUM_THREADS=2', 'CUDA_VISIBLE_DEVICES=', 'NVIDIA_VISIBLE_DEVICES=void',
            '/usr/bin/python3', '/opt/tirx-exec.py', str(memory), str(size), str(cpu[1]),
            '/usr/bin/env', '-C', '/work', '/usr/bin/prlimit', f'--as={memory}', f'--cpu={cpu[0]}:{cpu[1]}',
            f'--fsize={size}', '--', '/opt/venv/bin/python3', '/opt/trusted/' + entry, 'prepare']
        build_environment = environment | {'ENROOT_SYSCONF_PATH': str(system)}
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        started = time.monotonic()
        result = execute(command, timeout=JUDGE_PREPARE_SECONDS[large_compile], limit=1_000_000,
                         env=build_environment)
        elapsed = time.monotonic() - started
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        exported = {}
        if not (result['exit_code'] or result['timed_out']):
            for name in JUDGE_ARTIFACTS:
                data = read_artifact(work / 'artifacts' / name)
                if data is not None:
                    exported[name] = data
        return result | {
            'artifacts': {name: base64.b64encode(data).decode() for name, data in exported.items()},
            'artifact_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in exported.items()},
            'source_hashes': {name: hashlib.sha256(source.encode()).hexdigest() for name, source in files.items()},
            'worker_cpu_seconds': {'user': round(after.ru_utime - before.ru_utime, 3),
                                   'system': round(after.ru_stime - before.ru_stime, 3)},
            'wall_seconds': round(elapsed, 3), 'large_compile': large_compile}
    finally:
        subprocess.run(['umount', str(build)], check=True)
        build.rmdir()


def main():
    if sys.argv[1:2] == ['--sandbox-user']:
        return become_sandbox_user(sys.argv[2:])
    parser = argparse.ArgumentParser()
    parser.add_argument('--enroot', default='/usr/bin/enroot')
    parser.add_argument('--rootfs', required=True)
    parser.add_argument('--state', required=True)
    parser.add_argument('--memory', type=int, required=True)
    parser.add_argument('--workspace-size', type=int, required=True)
    parser.add_argument('--cpus', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--task', required=True, help='a registry task')
    parser.add_argument('--task-files', default='{}',
                        help="JSON {sandbox path: {source, sha256}}: the executor's pins of the task's files")
    parser.add_argument('--gate-files', default='{}',
                        help="JSON {sandbox path: {source, sha256}}: the executor's pins of the gate files")
    parser.add_argument('--masks', default='[]',
                        help="JSON [sandbox path]: the executor's pinned masks of the task (sandbox_masks)")
    parser.add_argument('--shape', help="a non-default shape of the registry task (select_shape)")
    parser.add_argument('--start-kernel', metavar='SHA256',
                        help='a start-kernel episode: its guide (start_guide) and its read-only start kernel (start_copy)')
    parser.add_argument('--check-reuse', action='store_true',
                        help='harness_check.py uses the results of finished steps on the same bytes again (CHECK_REUSE)')
    parser.add_argument('--start-steps', nargs=2, metavar=('PATH', 'SHA256'),
                        help='the recorded step results of the start kernel (start_steps), for --check-reuse')
    parser.add_argument('--loader', required=True, help='JSON {library name: path in the rootfs}')
    # Validation only: leave the image's prebuilt NumSim cache unused (a cold build, as before).
    parser.add_argument('--cold-numsim', action='store_true')
    # A cache built for this node's CPU beside the image (prebuild_numsim_layer.py), used instead of
    # the image's: its directory and the SHA-256 of its manifest.
    parser.add_argument('--numsim-layer')
    parser.add_argument('--numsim-layer-sha256')
    args = parser.parse_args()
    started = time.time()
    if not os.environ.get('SLURM_STEP_ID') or step_memory_limit() > args.memory:
        raise RuntimeError('Worker requires its own bounded CPU Slurm step')
    rootfs = Path(args.rootfs).resolve(strict=True)
    if rootfs == Path('/') or not (rootfs / 'usr/bin/prlimit').exists():
        raise RuntimeError('An explicit prepared root filesystem with prlimit is required')
    state = Path(args.state).resolve(strict=True)
    # Refuse a task whose pinned specification does not match before anything starts.
    spec_files, guide = task_specification(args.task, json.loads(args.task_files))
    spec_files, masks = sandbox_masks(args.task, spec_files, json.loads(args.masks))
    spec_files = select_shape(args.task, spec_files, args.shape)
    if args.start_kernel:
        spec_files = start_guide(spec_files, guide)
    spec_files = {**spec_files, **gate_files(json.loads(args.gate_files))}
    reuse_files, unused_steps = check_reuse_files(args.check_reuse, args.start_steps, args.start_kernel)
    spec_files.update(reuse_files)
    loader = check_loader(json.loads(args.loader), rootfs, TOOL_LOADER_NAMES)
    # mount is trusted setup, before reading any candidate request. This mount
    # exists only in the worker's private mount namespace.
    subprocess.run(['mount', '--make-rprivate', '/'], check=True)
    workspace = state / 'workspace'
    workspace.mkdir()
    subprocess.run(['mount', '-t', 'tmpfs', '-o', f'size={args.workspace_size},mode=1777,nosuid,nodev',
                    'tmpfs', str(workspace)], check=True)
    # The verified specification, in private memory: what the sandbox mounts can no longer change.
    specs = state / 'specs'
    specs.mkdir()
    subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=16m,mode=0755,nosuid,nodev,noexec', 'tmpfs', str(specs)],
                   check=True)
    # COMMAND_ENDED, which a command can write: in a mount of its own, so that it cannot fill the disk or the one above.
    ended = state / 'ended'
    ended.mkdir()
    subprocess.run(['mount', '-t', 'tmpfs', '-o', 'size=64k,mode=0755,nosuid,nodev,noexec', 'tmpfs', str(ended)], check=True)
    (ended / 'count').touch()
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.cpus])
    # The hardware threads the sandbox's processes may run on: its Slurm step's allotment, cut to --cpus.
    allotted_cpus = len(os.sched_getaffinity(0))
    # Trusted setup in the empty tmpfs, before any candidate request.
    if args.cold_numsim:
        seed = {'seeded': False, 'reason': 'disabled (--cold-numsim)', 'seconds': 0}
    elif args.numsim_layer:
        seed = seed_from_layer(args.numsim_layer, args.numsim_layer_sha256, workspace)
    else:
        seed = seed_from_image(rootfs, workspace)
    print('numsim_prebuilt ' + json.dumps(seed), file=sys.stderr, flush=True)
    builds = dependency_builds(workspace)
    system = state / 'system'
    (system / 'mounts.d').mkdir(parents=True)
    for directory in ('user', 'runtime', 'home'):
        (state / directory).mkdir()
    link_loader(state / 'loader', loader)
    fstab = rootfs / 'etc/fstab'
    if fstab.exists() and any(line.strip() and not line.lstrip().startswith('#') for line in fstab.read_text().splitlines()):
        raise RuntimeError('Rollout rootfs must not supply additional mounts')
    (system / 'mounts.d/10-isolated.fstab').write_text(f"""
/proc /proc none rbind,ro,nosuid,nodev,noexec 0 -1
tmpfs /dev tmpfs x-create=dir,rw,nosuid,noexec,size=1m,mode=755 0 -1
/dev/null /dev/null none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/zero /dev/zero none x-create=file,bind,rw,nosuid,noexec 0 -1
/dev/urandom /dev/urandom none x-create=file,bind,rw,nosuid,noexec 0 -1
tmpfs /dev/shm tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=16m,mode=1777 0 -1
tmpfs /tmp tmpfs x-create=dir,rw,nosuid,nodev,size={args.workspace_size},mode=1777 0 -1
tmpfs /run tmpfs x-create=dir,rw,nosuid,nodev,noexec,size=1m 0 -1
{state / 'loader'} /run/tirx-loader none x-create=dir,bind,ro,nosuid,nodev 0 -1
{ended / 'count'} {COMMAND_ENDED} none x-create=file,bind,rw,nosuid,nodev,noexec 0 -1
{workspace} /workspace none x-create=dir,bind,rw,nosuid,nodev 0 -1
""".lstrip() + (start_copy(args.start_kernel, workspace, specs) if args.start_kernel else ''))
    rc = state / 'rc'
    rc.write_text('exec "$@"\n')
    entry = Path(__file__).with_name('enroot_entry.py').resolve()
    environment = {'PATH': '/usr/bin:/bin:/usr/sbin:/sbin', 'HOME': str(state / 'home'),
        'ENROOT_SYSCONF_PATH': str(system), 'ENROOT_CONFIG_PATH': str(state / 'user'),
        'ENROOT_RUNTIME_PATH': str(state / 'runtime'), 'ENROOT_DATA_PATH': str(rootfs.parent),
        'ENROOT_MOUNT_HOME': 'no', 'ENROOT_LOGIN_SHELL': 'no', 'ENROOT_ROOTFS_WRITABLE': 'no',
        'NVIDIA_VISIBLE_DEVICES': 'void', 'CUDA_VISIBLE_DEVICES': ''}
    # The private /opt view (opt_view) carries the entry script's mount point too.
    base = ['unshare', '--mount', '--pid', '--mount-proc', '--fork', '--kill-child',
        '--net', '--ipc', '--uts', args.enroot, 'start', '--root', '--rc', str(rc), rootfs.name,
        '/usr/bin/env', '-i', *sandbox_environment(args.task, args.cpus),
        '/usr/bin/python3', '/opt/tirx-exec.py', str(address_space(args.memory)),
        str(args.workspace_size), str(args.timeout)]  # last: RLIMIT_CPU, which a request may replace
    position = base.index(rootfs.name)
    # The image's /opt through a mount of its own: enroot mounts the view over <rootfs>/opt before the
    # image entries, and a source path under <rootfs>/opt would then resolve to the view's placeholder.
    image_opt = state / 'image-opt'
    image_opt.mkdir()
    subprocess.run(['mount', '--bind', str(rootfs / OPT.lstrip('/')), str(image_opt)], check=True)
    command_end = state / 'command-end.sh'
    command_end.write_text(COMMAND_END_SOURCE)
    base[position:position] = opt_view(image_opt, specs / 'opt', spec_files,
                                       {'tirx-exec.py': entry, Path(COMMAND_END).name: command_end}, masks)
    startup = execute(base + ['/bin/true'], timeout=15, limit=16000, env=environment)
    if startup['exit_code'] or startup['timed_out']:
        raise RuntimeError(f'Enroot startup failed: {startup}')
    print(json.dumps({'ready': True, 'memory_limit': step_memory_limit(),
                      'cpus': sorted(os.sched_getaffinity(0)), 'started': started,
                      'numsim_prebuilt': seed, **({'start_steps_unused': unused_steps} if unused_steps else {})}), flush=True)
    judge_builds = 0
    try:
        while line := sys.stdin.buffer.readline(2_000_001):
            if len(line) > 2_000_000:
                raise RuntimeError('RPC request exceeds limit')
            request = json.loads(line)
            method = request['method']
            if method == 'close':
                break
            if method == 'gpu_response':
                continue  # a reply that came after its command was stopped: nobody waits for it
            if method == 'judge_prepare':
                judge_builds += 1
                result = judge_prepare(request, args=args, rootfs=rootfs, state=state, entry_script=entry,
                                       environment=environment, count=judge_builds)
                if result['exit_code'] or result['timed_out']:
                    health = execute(base + ['/bin/true'], timeout=15, limit=16000, env=environment)
                    if health['exit_code'] or health['timed_out']:
                        result['infrastructure_error'] = 'Independent Enroot startup probe failed'
                result['stdout'] = base64.b64encode(result['stdout']).decode()
                result['stderr'] = result['stderr'].decode(errors='replace')
                print(json.dumps(result), flush=True)
                continue
            if method == 'run':
                argv, limit = ['/usr/bin/env', command_limit(args.timeout), *COMMAND_ARGV, request['command']], 16000
            elif method == 'artifact':
                argv, limit = ARTIFACT_ARGV, 1_000_000
            elif method == 'snapshot':
                argv = ['/bin/tar', '--exclude=./cargo', '--exclude=./.cache', '-C', '/workspace', '-cf', '-', '.']
                limit = 64 * 1024**2
            elif method == 'cpu_gate':
                argv = ['/usr/bin/env', gate_limit(args.timeout), '/bin/sh', '-c', GATE_COMMAND]
                limit = 1_000_000
            elif method == 'load_check':  # from /, where no file of the model can be imported
                argv = LOAD_CHECK_ARGV if LOAD_CHECK_ARGV[-1] in spec_files else NO_LOAD_CHECK_ARGV
                limit = 1_000_000
            else:
                raise ValueError('Unknown RPC method')
            # The CPU time of the request's processes, as judge_prepare reports it: each process runs
            # under RLIMIT_CPU (enroot_entry.py), so a kill at that limit is told apart from other kills
            # by this time (core.cpu_limit_kill). --timeout is the wall-clock limit of every request
            # but those of REQUEST_SECONDS.
            seconds = min(args.timeout, REQUEST_SECONDS.get(method, args.timeout))
            cpu_seconds = cpu_time_limit(method, seconds, allotted_cpus)
            before = resource.getrusage(resource.RUSAGE_CHILDREN)
            killed_before = oom_kills()
            result = execute(base[:-1] + [str(cpu_seconds)] + argv, timeout=seconds, limit=limit,
                             env=environment, input_bytes=request.get('source', '').encode(), cpu_limit=cpu_seconds,
                             gpu=workspace if method == 'run' and request.get('gpu_channel') is True else None)
            result['cpu_time_limit'] = cpu_seconds
            running = take_ended(ended / 'count')
            if method == 'run' and running and not result['timed_out']:
                result['ended_processes'] = running
            after = resource.getrusage(resource.RUSAGE_CHILDREN)
            killed_after = oom_kills()
            result['worker_cpu_seconds'] = {'user': round(after.ru_utime - before.ru_utime, 3),
                                            'system': round(after.ru_stime - before.ru_stime, 3)}
            # Processes the step's memory limit killed during the request (core.memory_kill); absent
            # when the cgroup's events cannot be read.
            if killed_before is not None and killed_after is not None:
                result['oom_kills'] = killed_after - killed_before
            if method in ('run', 'cpu_gate'):
                after = dependency_builds(workspace)
                result['numsim_cache'] = cache_outcome(seed, builds, after)
                builds = after
                print(f'numsim_cache {method} ' + json.dumps(result['numsim_cache']), file=sys.stderr, flush=True)
            if result['exit_code'] or result['timed_out']:
                health = execute(base + ['/bin/true'], timeout=15, limit=16000, env=environment)
                if health['exit_code'] or health['timed_out']:
                    result['infrastructure_error'] = 'Independent Enroot startup probe failed'
            result['stdout'] = base64.b64encode(result['stdout']).decode()
            result['stderr'] = result['stderr'].decode(errors='replace')
            print(json.dumps(result), flush=True)
    finally:
        subprocess.run(['umount', str(workspace)], check=True)
        subprocess.run(['umount', str(specs)], check=True)
        subprocess.run(['umount', str(ended)], check=True)
        subprocess.run(['umount', str(image_opt)], check=True)


if __name__ == '__main__':
    main()
