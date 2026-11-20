"""Post-budget audit only: never send feedback to an agent or change trial scores."""
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from examples.tirx_agent.explore_b200 import CheckedEvaluator


async def main(root=None, run_directory=None):
    output = run_directory/'terminal-evaluation' if run_directory else root/'post-budget-audit'
    output.mkdir(exist_ok=True)
    semaphore = asyncio.Semaphore(3)

    async def check(run):
        if not (run/'launcher-result.json').exists():
            return
        recheck = run/'bridge/recheck.json'
        if recheck.exists():
            checked = json.loads(recheck.read_text())
            if checked.get('correct') and checked.get('eligible'):
                return
        target = output if run_directory else output/run.name
        if (target/'result.json').exists():
            return
        target.mkdir(exist_ok=True)
        source_path = run/'bridge/last_kernel.py'
        result = {'run':run.name,'post_budget_only':True,'no_model_feedback':True,
                  'changes_primary_success_metric':False,
                  'origin':'terminal_option' if run_directory else 'post_budget_audit'}
        launcher = json.loads((run/'launcher-result.json').read_text())
        if run_directory and launcher.get('exit_code'):
            result['status'] = 'infrastructure_failure_not_scored'
            (target/'result.json').write_text(json.dumps(result,indent=2))
            return
        if not source_path.exists():
            result['status'] = 'no_candidate'
        else:
            source = source_path.read_text()
            digest = hashlib.sha256(source.encode()).hexdigest()
            result['source_sha256'] = digest
            if run_directory:
                for previous in sorted((run/'bridge/evaluations').glob('preflight-*.py')):
                    report_path = previous.with_suffix('.json')
                    if hashlib.sha256(previous.read_bytes()).hexdigest() == digest and report_path.exists():
                        result.update(status='already_evaluated',prior_report=str(report_path))
                        (target/'result.json').write_text(json.dumps(result,indent=2))
                        return
            config = json.loads((run/'run-config.json').read_text())
            # Replaying a sealed native-MMA study needs its archived evaluator,
            # not the current unrestricted task with a different acceptance rule.
            prompt = (run/'prompt.txt').read_text()
            if 'Use native tcgen05 MMA and tensor memory' in prompt:
                raise ValueError('Legacy native-MMA run: use its archived evaluator, not the v4 judge')
            evaluator = CheckedEvaluator(target,config['image'],'http://127.0.0.1:8901',task=config.get('task','gemm'))
            async with semaphore:
                report = await evaluator(source,{'task_id':evaluator.gpu.task_id})
                result['report'] = report
                result['status'] = 'correct' if report.get('correct') and report.get('eligible') else 'failed'
                if result['status'] == 'correct':
                    result['fresh_recheck'] = await evaluator(source,{'task_id':evaluator.gpu.task_id})
                    if not (result['fresh_recheck'].get('correct') and result['fresh_recheck'].get('eligible')):
                        result['status'] = 'recheck_failed'
            assert hashlib.sha256(source_path.read_bytes()).hexdigest() == digest
        (target/'result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({'run':run.name,'post_budget_status':result['status']}),flush=True)

    runs = [run_directory] if run_directory else sorted((root/'runs').iterdir())
    await asyncio.gather(*(check(run) for run in runs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--root',type=Path)
    group.add_argument('--run-directory',type=Path)
    args = parser.parse_args()
    if not os.environ.get('DOCKER_HOST'):
        parser.error('Set DOCKER_HOST to the selected private Docker endpoint')
    if not os.environ.get('TIRX_RL_RUNTIME'):
        parser.error('Source runtime-env.sh: TIRX_RL_RUNTIME holds the kcoral request slots')
    asyncio.run(main(args.root.resolve() if args.root else None,
                     args.run_directory.resolve() if args.run_directory else None))
