"""Trusted nested evaluator boundary probe, independent of candidate source gates."""
import json
from pathlib import Path
from run_remote import run
SOURCE='''import os,glob,socket,json
assert os.getuid()!=0
assert not os.path.exists('/home/benchsrv/.ssh')
assert not os.path.exists('/home/ruihangl/.ssh')
assert not os.path.exists('/var/run/docker.sock')
assert not os.path.exists('/raid/user_data/ruihangl')
try:
 open('/opt/trusted/probe_worker.py','w').write('tampered')
 raise AssertionError('trusted source writable')
except OSError as e: assert e.errno in (13,30)
s=socket.socket();s.settimeout(1)
assert s.connect_ex(('127.0.0.1',8901))!=0
assert not any(k in os.environ for k in ['HF_TOKEN','GITHUB_TOKEN','AWS_SECRET_ACCESS_KEY','SSH_AUTH_SOCK'])
print(json.dumps({'passed':True,'uid':os.getuid(),'device_nodes':glob.glob('/dev/nvidia*'),'network_isolated':True,'trusted_source_readonly':True,'host_files_hidden':True,'credential_env_absent':True}))
'''
if __name__=='__main__':
 result=run({'probe_worker.py':SOURCE},'probe_worker.py')
 output=Path('artifacts/tirx-b200/validation/remote-isolation.json')
 output.parent.mkdir(parents=True,exist_ok=True)
 output.write_text(json.dumps(result,indent=2))
 r=result['result']['results']['evaluation'];assert r['exit_code']==0,r;print(r['stdout'])
