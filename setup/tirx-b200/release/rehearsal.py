"""rehearsal.py: an episode's checks from nothing: an extraction of the image of its own, checksum and all, no prebuilt simulator (not the node's, and not the
image's), umask 0002 as our runs have it. In the model's sandbox: the runner is seeded, the control of gemm is written with the edit tool's path, checked with
each of the model's commands, and run with run_kernel on the CPU. Then evaluate's CPU gate in its own cold sandbox. The judge is judge.py rehearsal."""
import asyncio, json, os, re, shutil, subprocess, time
from pathlib import Path
from runtime import IMAGE, OUT, REPO, SETUP, STATE, finish, gate, runtime
from examples.tirx_agent import gpu_run, run_tool
from examples.tirx_agent.enroot_environment import EnrootEnvironment
from examples.tirx_agent.task_registry import CPU_GATE_SECONDS

os.umask(0o002); bad, seconds = [], {}


def extract():
    """prepare_local_rootfs.sh with its folders below ours, so that nothing on the node can help."""
    script = (SETUP / 'rl/prepare_local_rootfs.sh').read_text()
    for name, folder in (('ENROOT_DATA_PATH', STATE / 'rootfs'), ('ENROOT_RUNTIME_PATH', STATE / 'rootfs-run')):
        script, n = re.subn(rf'^export {name}=.*$', f'export {name}={folder}', script, flags=re.M); assert n == 1, name
    assert '/tmp/pith-rl-tirx-rootfs' not in script
    copy = STATE / 'copy/setup/tirx-b200/rl/prepare_local_rootfs.sh'; copy.parent.mkdir(parents=True); copy.write_text(script)
    executor = STATE / 'image.json'; executor.write_text(json.dumps({'image_path': os.environ['RELEASE_IMAGE_PATH'], 'tasks': {'gemm': {'source_image': IMAGE}}}))
    r = subprocess.run(['bash', str(copy), str(executor)], capture_output=True, text=True); lines = r.stdout.split()
    assert r.returncode == 0 and Path(lines[-1]).is_dir(), r.stderr[-800:]
    return lines[-1]


async def main():
    began = time.monotonic(); rootfs = extract(); seconds['extraction'] = round(time.monotonic() - began)
    run = runtime(numsim_prebuilt=False); run.pop('numsim_layer', None)
    for t in run['tasks'].values(): t['rootfs'] = rootfs
    source = (SETUP / 'rl/controls/gemm.py').read_text()

    async with EnrootEnvironment(IMAGE, task='gemm', runtime=run, log_dir=OUT / 'model', memory='32g', workspace_size='8g', command_timeout=900) as env:
        # An episode's first command (generate.py): without it cargo finds no crates, and an episode without the prebuilt simulator has no check.
        first, = re.findall(r"env\.run\('(mkdir -p /workspace/cargo [^'\n]*)'\)", (REPO / 'examples/tirx_agent/generate.py').read_text())
        r = await env.run(first); assert not r['exit_code'] and not r['timed_out'], r
        await run_tool.seed(env)
        error = await gpu_run.write_back(env, '/workspace/kernel.py', source.encode(), True); assert error is None, error
        for name, command, wanted in (('dump', 'python /opt/harness_check.py dump kernel.py', r'"status": ?"passed"'), ('synccheck', 'python /opt/harness_check.py synccheck kernel.py', r'"verdict": ?"clean"'),
                                      ('racecheck', 'python /opt/harness_check.py racecheck kernel.py', r'"verdict": ?"clean"'), ('numsim', 'python /opt/harness_check.py numsim kernel.py', r'"status": ?"passed"'),
                                      ('run_kernel', f'python {run_tool.PATH} --cpu kernel.py --task-case', r': MATCH')):
            began = time.monotonic(); r = await env.request('run', command=f'cd /workspace && {command} > /tmp/said 2>&1; s=$?; grep -cE {json.dumps(wanted)} /tmp/said; tail -c 1500 /tmp/said; exit $s', source='')
            text = r['stdout'].decode(errors='replace') if isinstance(r['stdout'], bytes) else r['stdout']; seconds[name] = round(time.monotonic() - began)
            found = (text.splitlines() or ['0'])[0] not in ('0', '')
            if r['exit_code'] or r['timed_out'] or not found: bad.append(f'{name}: exit {r["exit_code"]}, {text[-500:]}')
            print(name, r['exit_code'], found, seconds[name], 's', flush=True)
    row = await gate(source, 'gemm', name='cold', run=run); seconds['evaluate_gate'] = row['seconds']
    clean = {n: (c.get('report') or {}).get('verdict') for n, c in row['checks'].items()}
    if row['error'] or clean != {'synccheck': 'clean', 'racecheck': 'clean'}: bad.append(f"the gate of evaluate gives no clean verdict to the control: {clean} {row['error']} " + ' '.join(str(c.get('error') or '')[:300] for c in row['checks'].values()))
    if row['late'] or row['seconds'] >= CPU_GATE_SECONDS: bad.append(f"the cold gate took {row['seconds']} s of {CPU_GATE_SECONDS}")
    finish(not bad, ' | '.join(bad), seconds=seconds)


asyncio.run(main())
