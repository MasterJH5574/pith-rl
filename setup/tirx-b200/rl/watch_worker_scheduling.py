"""Read-only status for the fixed scheduling regression job."""
import json
from pathlib import Path
import subprocess
import time
from defer_cpu_validation import remote

root=Path(__file__).resolve().parents[3]
queue=root/'workspace/worker-scheduling-queue'
queue.mkdir(exist_ok=True)
state={'status':'SUBMITTING_OR_RUNNING','allocation':'2555920','array':2394207,
       'step':'2555920.28','launch_log':str(root/'workspace/worker-scheduling-final.log'),
       'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
while True:
    try:
        result=remote('cat ~/pith-rl/tirx-rl-integration/workspace/worker-scheduling/2555920.28/exit-status.txt',
                      capture_output=True,text=True,timeout=45)
        if result.returncode == 0 and result.stdout.strip().startswith('exit_code='):
            code=int(result.stdout.strip().split('=')[1])
            state.update(status='SUCCEEDED' if code==0 else 'FAILED',exit_code=code)
        elif result.returncode == 0:
            state.update(status='FAILED',error='Malformed completion record')
        elif 'No such file' in result.stderr:
            live=remote('scontrol show step 2555920.28 -o',capture_output=True,text=True,timeout=45)
            if live.returncode==0 and 'State=RUNNING' not in live.stdout:
                state.update(status='INTERRUPTED')
            elif live.returncode!=0 and 'Invalid job' in live.stderr:
                state.update(status='INTERRUPTED')
    except (subprocess.TimeoutExpired,ValueError) as error:
        state['last_poll_error']=str(error)
    temporary=queue/'status.tmp'; temporary.write_text(json.dumps(state,indent=2)+'\n'); temporary.replace(queue/'status.json')
    if state['status']=='SUCCEEDED':
        # A distinct complete group, never replacement siblings in the failed group.
        target=root/'workspace/one-step-queue'
        previous=target/'status.json'
        if previous.exists():
            (target/'failed-2555920.4.json').write_bytes(previous.read_bytes())
        command=['python3',str(root/'setup/tirx-b200/rl/defer_cpu_validation.py'),
                 '--mode','one-step','--array','2394207','--expected-allocation','2555920',
                 '--node','fs-mbz-gpu-832','--allow-spare-gpus',
                 '--verified-holder-step','2394207_93.0',
                 '--context-result','/mnt/weka/shrd/ci/haok/pith-rl/tirx-rl-integration/workspace/contexts-replay-smoke/2554875.172/trainer/result.json']
        with (target/'after-worker-repair.log').open('a') as log:
            process=subprocess.Popen(command,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state['next_launcher_pid']=process.pid
        state['next_action']='Fresh group deferred until GPU capacity; stop if allocation changes'
        temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(queue/'status.json')
        break
    if state['status'] in ('FAILED','INTERRUPTED'):break
    time.sleep(180)
