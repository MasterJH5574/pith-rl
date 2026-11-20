"""Read-only, trusted service capability probe; never uploads candidate code."""
import json
from dataclasses import asdict
from pathlib import Path
from kcoral.client import Client, Program
SOURCE = '''def probe():
 import os, sys, shutil, glob, importlib.util, subprocess
 import torch
 from kcoral.support import sandbox
 p=torch.cuda.get_device_properties(0)
 r={"sandbox_active":sandbox.active(),"cwd":os.getcwd(),"python":sys.executable,"prefix":sys.prefix,
    "device":{"name":p.name,"uuid":str(p.uuid),"capability":[p.major,p.minor]},
    "bwrap":shutil.which("bwrap"),"devices":glob.glob("/dev/nvidia*"),
    "packages":{m:importlib.util.find_spec(m).origin if importlib.util.find_spec(m) else None for m in ["tvm","tvm_ffi","tirx_kernels","kcoral"]},
    "host_home_visible":os.path.exists("/home/ruihangl/.ssh"),"docker_socket_visible":os.path.exists("/var/run/docker.sock")}
 if r["bwrap"]:
  q=subprocess.run(["bwrap","--unshare-all","--die-with-parent","--ro-bind","/usr","/usr","--symlink","usr/bin","/bin","--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64","--proc","/proc","--dev","/dev","/bin/true"],capture_output=True,timeout=5)
  r["nested_bwrap"]={"exit_code":q.returncode,"stderr":q.stderr.decode()[-2000:]}
 return r
'''
if __name__ == '__main__':
 p=Program(); m=p.upload(kind='module',source=SOURCE)
 f=p.get_function(module=m,name='probe'); p.return_(key='probe',value=p.run(fn=f))
 with Client('http://127.0.0.1:8901') as c:
  result={"health":c.health(),"result":asdict(c.execute(p,timeout_seconds=15))}
 print(json.dumps(result,indent=2))
 Path('artifacts/tirx-b200/setup/kcoral-service-probe.json').write_text(json.dumps(result,indent=2))
