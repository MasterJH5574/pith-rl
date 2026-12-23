"""Exercise the actual persistent episode boundary under NVIDIA-default Docker."""
import argparse,asyncio,json,subprocess
from pathlib import Path
from .environment import DockerEnvironment

async def main(output='artifacts/tirx-b200/isolation'):
 d=Path(output);d.mkdir(exist_ok=False)
 default=subprocess.check_output(['docker','info','--format','{{.DefaultRuntime}}'],text=True).strip()
 assert default=='nvidia',default
 async with DockerEnvironment('tirx-rollout:b200-v1',log_dir=d/'commands') as env:
  info=json.loads(subprocess.check_output(['docker','inspect',env.name]))[0]
  assert info['HostConfig']['Runtime']=='runc'
  assert info['HostConfig']['ReadonlyRootfs'] and not info['HostConfig']['Privileged']
  assert not info['Mounts'] and info['HostConfig']['NetworkMode']=='none'
  command='''python - <<'CODE'
import os,glob,socket,tvm
assert os.getuid()==65534
assert not glob.glob('/dev/nvidia*')
assert not tvm.cuda(0).exist
assert not os.path.exists('/var/run/docker.sock')
assert not os.path.exists('/home/ruihangl/.ssh')
try:
 open('/opt/trusted/factory_contract.py','w').write('tampered')
 raise AssertionError('trusted evaluator writable')
except PermissionError: pass
except OSError as e: assert e.errno==30
s=socket.socket();s.settimeout(1)
assert s.connect_ex(('127.0.0.1',8901))!=0
open('/workspace/persistent','w').write('retained')
print('nonroot, no GPU, no host files/socket/network, immutable trusted files')
CODE'''
  result=await env.run(command);assert result['exit_code']==0,result
  second=await env.run('test "$(cat /workspace/persistent)" = retained');assert second['exit_code']==0
  (d/'inspect.json').write_text(json.dumps(info,indent=2))
 (d/'result.json').write_text(json.dumps({'passed':True,'daemon_default':default,'episode_runtime':'runc','checks':['gpu_inaccessible','nonroot','no_host_mounts','no_socket','no_network','readonly_evaluator','persistent_workspace']},indent=2))
 print('Persistent CPU episode isolation passes under NVIDIA-default Docker')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',default='artifacts/tirx-b200/isolation');args=p.parse_args();asyncio.run(main(args.output))
