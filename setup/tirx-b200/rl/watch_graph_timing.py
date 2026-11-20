"""Read-only monitor for graph output validation; never starts training."""
import json
from pathlib import Path
import subprocess
import time
from defer_cpu_validation import remote

root=Path(__file__).resolve().parents[3]
queue=root/'workspace/graph-timing-queue';queue.mkdir(exist_ok=True)
state={'status':'SUBMITTING_OR_RUNNING','allocation':'2555920','array':2394207,
       'step':'2555920.65','launch_log':str(root/'workspace/graph-output-validation-retry.log'),
       'scope':'diagnostic only; benchmark adoption awaits user decision',
       'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
while True:
    try:
        codes=[]
        for task in ('gemm','attention'):
            r=remote(f'cat ~/pith-rl/tirx-rl-integration/workspace/graph-timing/2555920.65-{task}/exit-status.txt',capture_output=True,text=True,timeout=45)
            if r.returncode==0:codes.append(int(r.stdout.strip().split('=')[1]))
        if any(codes):state.update(status='FAILED',exit_code=next(c for c in codes if c))
        elif len(codes)==2:state.update(status='SUCCEEDED',exit_code=0)
        else:
            r=remote('scontrol show step 2555920.65 -o',capture_output=True,text=True,timeout=45)
            if r.returncode and 'Invalid job' in r.stderr:state['status']='INTERRUPTED'
    except (ValueError,subprocess.TimeoutExpired) as error:state['last_poll_error']=str(error)
    temp=queue/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(queue/'status.json')
    if state['status'] in ('SUCCEEDED','FAILED','INTERRUPTED'):break
    time.sleep(180)
