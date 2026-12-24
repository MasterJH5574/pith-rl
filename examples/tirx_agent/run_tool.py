"""The optional GPU tools (config "run_kernel"; off by default), an A/B arm.

When on, the controller writes the GPU tools into the episode's workspace under /workspace/.tirx
(read-only files) before the first turn, and the instructions gain INSTRUCTIONS:
- the tirx-harness kcoral CLIs (setup/tirx-b200/kcoral_tools: the vendored evolution/remote
  modules and their workspace shims), which run any Python script, NCU, Compute Sanitizer or IKET
  on the B200 with the server implicit;
- run_kernel.py, the one-kernel convenience (values, --expect, --bench, --profile; --cpu on NumSim).
Run as a whole command they go to the judge through the controller (gpu_run.py). They grade
nothing. The files travel as one gzipped tar in one base64 argument, checked by its digest.
"""
import base64
import gzip
import hashlib
import io
from pathlib import Path
import shlex
import tarfile

BASE = Path(__file__).resolve().parents[2] / 'setup/tirx-b200'
SOURCE = BASE / 'run_kernel.py'
DIRECTORY = '/workspace/.tirx'
PATH = f'{DIRECTORY}/run_kernel.py'
TOOLS = ('kcoral_python', 'kcoral_ncu', 'kcoral_nsys', 'kcoral_compute_sanitizer', 'kcoral_iket')


def tool_files():
    """{path under DIRECTORY: source file} of everything seeded."""
    files = {'run_kernel.py': SOURCE, 'tool_shim.py': BASE / 'kcoral_tools/shims/tool_shim.py',
             'gpu_channel.py': BASE / 'kcoral_tools/shims/gpu_channel.py',
             'gpu_precheck.py': BASE / 'kcoral_tools/shims/gpu_precheck.py',
             # Loaded by every Python of a command: its directory is on their PYTHONPATH (enroot_worker.COMMAND_PYTHON).
             'python/sitecustomize.py': BASE / 'endless_iteration.py'}
    files.update({f'{tool}.py': BASE / f'kcoral_tools/shims/{tool}.py' for tool in TOOLS})
    for path in sorted((BASE / 'kcoral_tools/evolution').rglob('*.py')):
        files[path.relative_to(BASE / 'kcoral_tools').as_posix()] = path
    return files


INSTRUCTIONS = f"""Testing tools: run them with run_command. They grade nothing and record no candidate.
- python /opt/harness_check.py MODE /workspace/kernel.py checks the kernel on the CPU. MODE is dump
  (traces and compiles it, and writes the CUDA and PTX code), synccheck (synchronization), racecheck
  (data races), numsim (runs one numerical case in a simulator) or probe (these four in
  turn, up to the first failure).
- python {DIRECTORY}/kcoral_python.py --send FILE -- SCRIPT.py runs any Python script
  on a B200 GPU and returns its output. kcoral_nsys.py, kcoral_ncu.py,
  kcoral_compute_sanitizer.py and kcoral_iket.py in the same directory run Nsight Systems,
  Nsight Compute, Compute Sanitizer and IKET on the GPU the same way, and the profilers' reports
  come back into the workspace.
- python {PATH} FILE runs one kernel in FILE on inputs you choose and prints
  the values it writes; --expect compares them, --bench times the kernel. --task-case is a
  test you can use: it takes the inputs of the task's NumSim case and shows where the outputs
  differ from the expected ones.
- Each tool shows its usage with --help. The GPU tools work from any command, script or
  pipeline; GPU runs go one at a time."""

SCRIPT = r'''
import base64, gzip, hashlib, io, os, sys, tarfile
root, data, digest = sys.argv[1], base64.b64decode(sys.argv[2]), sys.argv[3]
if hashlib.sha256(data).hexdigest() != digest:
    sys.exit("tool bytes do not match")
if os.path.lexists(root):
    sys.exit("%s already exists" % root)
with tarfile.open(fileobj=io.BytesIO(gzip.decompress(data))) as tar:
    for member in tar.getmembers():
        if not member.isfile() or member.name.startswith("/") or ".." in member.name.split("/"):
            sys.exit("bad member %s" % member.name)
        target = os.path.join(root, member.name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "xb") as handle:
            handle.write(tar.extractfile(member).read())
        os.chmod(target, 0o444)
'''


# run_kernel.py's help sentence on the checked launch's deadline (remote_runner.RUN_LAUNCH_DEADLINE_SECONDS).
# With the RL config's "launch_deadline" off, GPU runs have no such limit, so the seeded copy leaves it out.
DEADLINE_HELP = """; the
checked launch may run for up to 10 s on the GPU, the --bench and --profile launches only to the run's
limit"""


def archive(launch_deadline=True):
    """The seeded files as a deterministic gzipped tar; without ``launch_deadline``, run_kernel.py's help
    leaves out the launch deadline (DEADLINE_HELP)."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode='w') as tar:
        for name, source in sorted(tool_files().items()):
            data = source.read_bytes()
            if name == 'run_kernel.py' and not launch_deadline:
                text = data.decode()
                if text.count(DEADLINE_HELP) != 1:
                    raise RuntimeError('run_kernel.py help has no launch-deadline sentence to leave out')
                data = text.replace(DEADLINE_HELP, '').encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o444, 0
            tar.addfile(info, io.BytesIO(data))
    return gzip.compress(buffer.getvalue(), mtime=0)


def configure(config, instructions):
    """(enabled, instructions): unchanged unless "run_kernel" is true, which appends INSTRUCTIONS."""
    enabled = config.get('run_kernel', False)
    if not isinstance(enabled, bool):
        raise ValueError('run_kernel must be true or false')
    return enabled, (instructions + '\n\n' + INSTRUCTIONS if enabled else instructions)


def write_command(root=DIRECTORY, launch_deadline=True):
    data = archive(launch_deadline)
    return (f'/usr/bin/python3 -I -c {shlex.quote(SCRIPT)} {shlex.quote(root)} '
            f'{base64.b64encode(data).decode()} {hashlib.sha256(data).hexdigest()}')


async def seed(environment, launch_deadline=True):
    """Write the tools into the episode's workspace; raises when the sandbox did not."""
    result = await environment.run(write_command(launch_deadline=launch_deadline))
    if result.get('exit_code') or result.get('timed_out'):
        raise RuntimeError('GPU tools write failed: ' + str(result))
    return result
