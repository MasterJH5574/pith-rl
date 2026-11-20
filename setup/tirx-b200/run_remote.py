"""Submit only the controller-owned wrapper; execute uploaded code in nested isolation."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from kcoral.client import Client, Program

BASE=Path(__file__).resolve().parent

def run(files, entry):
    p=Program()
    m=p.upload(kind='module',source=(BASE/'remote_executor.py').read_text())
    f=p.get_function(module=m,name='execute_isolated')
    r=p.run(fn=f,args=[files,entry])
    p.return_(key='evaluation',value=r)
    with Client('http://127.0.0.1:8901') as c:
        health=c.health()
        if health['load']['requests_in_progress'] or health['load']['requests_waiting']:
            raise RuntimeError('kcoral is busy; retry when idle')
        result=c.execute(p,timeout_seconds=140,output_limit_bytes=2000000)
    return {'health':health,'result':asdict(result)}

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--entry',default='probe_worker.py')
    parser.add_argument('--output',required=True)
    parser.add_argument('--candidate')
    args=parser.parse_args()
    files={args.entry:(BASE/args.entry).read_text()}
    if args.entry == 'b200_worker.py':
        files.update({n:(BASE/n).read_text() for n in ['native_reference.py','factory_contract.py','exploration_contract.py','zoo_reference.py']})
        files['kernel.py']=(Path(args.candidate) if args.candidate else BASE/'native_reference.py').read_text()
    Path(args.output).with_suffix('.request.json').write_text(json.dumps({'entry':args.entry,'files':files,'wrapper':(BASE/'remote_executor.py').read_text()},indent=2))
    result=run(files,args.entry)
    Path(args.output).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
