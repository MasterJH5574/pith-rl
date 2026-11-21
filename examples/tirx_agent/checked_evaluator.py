"""Isolated CPU/GPU evaluation, also usable without a trainer or Slime Sample."""
import asyncio
import hashlib
import json
import subprocess
from .kcoral_evaluator import KcoralEvaluator
from .performance_reward import INVALID
from .environment import SandboxInfrastructureError, make_environment, sandbox_runtime

CPU_GATE_SECONDS = 600


def _out_of_memory(result):
    return 'MemoryError' in (result.stderr or '')[-2500:]


class CheckedEvaluator:
    """Recheck immutable bytes in a separate CPU sandbox before the GPU worker."""
    def __init__(self, directory, image, url, *, size=128, task='gemm', execution_runtime=None):
        self.directory = directory
        self.image = image
        self.count = 0
        self.cpu_cache = {}
        self.task = task
        self.execution_runtime = execution_runtime if execution_runtime is not None else sandbox_runtime()
        # The judge's prepare step runs in this backend's sandbox from the same pinned image.
        self.gpu = KcoralEvaluator(directory / 'gpu', url=url, size=size, task=task,
                                   execution_runtime=self.execution_runtime, image=image)

    async def _evaluate_clean(self, source, metadata, checks):
        if any(item.get('report', {}).get('analysis_normalization', {}).get('verified_refolded_loops')
               for item in checks.values()):
            return await self.gpu(source, metadata, large_compile=True)
        return await self.gpu(source, metadata)

    async def __call__(self, source, metadata):
        self.count += 1
        stem = self.directory / f'preflight-{self.count:03d}'
        stem.with_suffix('.py').write_text(source)
        source_hash = hashlib.sha256(source.encode()).hexdigest()
        if source_hash in self.cpu_cache:
            checks, original = self.cpu_cache[source_hash]
            report = await self._evaluate_clean(source, metadata, checks)
            report.update(cpu_checks=checks, cpu_checks_reused_from=original)
            stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
            return report
        result = await self._run_cpu_gate(source, stem)
        cpu_timeouts = []
        if result.returncode == 124:
            # A timeout under contention is not evidence about the bytes. Repeat the identical
            # check once in a fresh sandbox; a second timeout means these bytes exceed the
            # published CPU analysis budget, a deterministic property of the candidate.
            cpu_timeouts.append({'attempt': stem.name, 'exit_code': 124})
            retry = stem.with_name(stem.name + '-retry1')
            result = await self._run_cpu_gate(source, retry)
            if result.returncode == 124:
                cpu_timeouts.append({'attempt': retry.name, 'exit_code': 124})
                report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                          'failure_kind': 'cpu_check_budget_exceeded', 'stage': 'cpu_analysis',
                          'exit_code': 124, 'cpu_check_timeouts': cpu_timeouts, 'sha256': source_hash,
                          'error': f'CPU safety analysis exceeded its {CPU_GATE_SECONDS} s budget twice '
                                   'on these exact bytes; GPU numerical evaluation was not run.',
                          'next_step': 'The analysis cost grows with the size of the emitted program; large '
                                       'literal loop expansions (such as Python loops in the kernel body) can '
                                       'exceed it. Use a documented device loop and run evaluate again.'}
                stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
                return report
        if result.returncode and _out_of_memory(result):
            # The gate ran out of its sandbox memory, e.g. serializing a huge findings list. Like a
            # timeout, repeat once in a fresh sandbox; a second failure on these exact bytes is a
            # property of the candidate, not of the infrastructure.
            retry = stem.with_name(stem.name + '-retry1')
            result = await self._run_cpu_gate(source, retry)
            if result.returncode and _out_of_memory(result):
                report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                          'failure_kind': 'cpu_check_memory_exceeded', 'stage': 'cpu_analysis',
                          'exit_code': result.returncode, 'sha256': source_hash,
                          'error': 'CPU safety analysis ran out of memory twice on these exact bytes; '
                                   'GPU numerical evaluation was not run.',
                          'next_step': 'The analysis output grows with the number of conflicting accesses; a '
                                       'kernel where every thread writes every output produces enormous race '
                                       'reports. Give each thread its own outputs and run evaluate again.'}
                stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
                return report
        if result.returncode in (125, 126, 127):
            raise SandboxInfrastructureError(
                f'CPU evaluation sandbox could not start (exit {result.returncode}): {result.stderr[-2500:]}')
        if result.returncode:
            report = {'correct': False, 'eligible': False, 'numerically_correct': None,
                      'failure_kind': 'cpu_check_timeout' if result.returncode == 124 else 'cpu_check_execution',
                      'exit_code': result.returncode, 'error': result.stderr[-2500:]}
        else:
            checks = json.loads(result.stdout)
            if any(checks[name].get('source_sha256') != source_hash or checks[name].get('tool') != name
                   for name in ('synccheck', 'racecheck')):
                raise RuntimeError('CPU checker/source identity mismatch')
            for item in checks.values():
                if 'report' in item:
                    item['report'] = {k: item['report'][k] for k in ('verdict', 'findings', 'summary', 'analysis_normalization') if k in item['report']}
            clean = all(checks[name].get('report', {}).get('verdict') == 'clean'
                        for name in ('synccheck', 'racecheck'))
            if clean:
                self.cpu_cache[source_hash] = checks, stem.name
                report = await self._evaluate_clean(source, metadata, checks)
                report['cpu_checks'] = checks
            else:
                blocked = [item for item in checks.values()
                           if item.get('report', {}).get('verdict') != 'clean']
                failed = next((item for item in blocked if item.get('failure_kind') in INVALID), blocked[0])
                report = {'correct': False, 'eligible': False,
                          'numerically_correct': None,
                          'failure_kind': failed.get('failure_kind') or 'cpu_checks',
                          'stage': failed.get('stage', failed['tool']),
                          'next_step': failed.get('next_step', 'Inspect CPU findings; GPU evaluation was not run.'),
                          'cpu_checks': checks}
        report['sha256'] = source_hash
        if cpu_timeouts:
            report['cpu_check_timeouts'] = cpu_timeouts
        stem.with_suffix('.json').write_text(json.dumps(report, indent=2))
        return report

    async def _run_cpu_gate(self, source, stem):
        """One trusted CPU preflight in a fresh sandbox; a timeout is returned as exit 124."""
        argv = ['docker', 'run', '--rm', '-i', '--runtime=runc', '--network=none',
                '--read-only', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                '--user=65534:65534', '--memory=16g', '--cpus=4', '--pids-limit=256',
                '-e', 'NVIDIA_VISIBLE_DEVICES=void', '-e', 'CUDA_VISIBLE_DEVICES=',
                '--tmpfs', '/workspace:rw,exec,size=2g,mode=1777',
                '--tmpfs', '/tmp:rw,exec,size=2g,mode=1777', '--entrypoint', '/bin/sh',
                self.image, '-c', f'mkdir /workspace/cargo; cp -r /opt/cargo/registry /workspace/cargo/; timeout -k 2 {CPU_GATE_SECONDS} python /opt/cpu_gate.py']
        try:
            if self.execution_runtime['backend'] == 'enroot':
                async with make_environment(self.image, task=self.task, runtime=self.execution_runtime,
                        log_dir=stem.with_suffix('.sandbox'), memory='16g', workspace_size='2g',
                        command_timeout=CPU_GATE_SECONDS) as env:
                    checked = await env.request('cpu_gate', source=source)
                if checked['truncated']:
                    raise SandboxInfrastructureError('CPU checker output exceeded the capture limit')
                result = subprocess.CompletedProcess([], 124 if checked['timed_out'] else checked['exit_code'],
                    checked['stdout'].decode(errors='replace'), checked['stderr'])
            else:
                result = await asyncio.to_thread(subprocess.run, argv, input=source, text=True,
                                                 capture_output=True, timeout=CPU_GATE_SECONDS + 20)
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess(argv, 124, '', 'CPU analysis timed out')
        stem.with_suffix('.stdout').write_text(result.stdout)
        stem.with_suffix('.stderr').write_text(result.stderr)
        return result
