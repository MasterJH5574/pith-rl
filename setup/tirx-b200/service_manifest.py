"""Capture runtime/compiler identity without credentials or process environments."""
import json
from pathlib import Path
from dataclasses import asdict
from kcoral.client import Client,Program
SOURCE='''def manifest():
 import hashlib, importlib.metadata, inspect, pathlib, subprocess, shutil
 import tvm, tvm.base, kcoral
 from kcoral.support import sandbox
 result={"versions":{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},"libraries":{},"git":{},"tools":{},"sandbox_source":inspect.getsource(sandbox)}
 for name,lib in tvm.base._LOADED_LIBS.items():
  path=pathlib.Path(lib._name).resolve()
  result["libraries"][name]={"path":str(path),"sha256":hashlib.file_digest(path.open('rb'),'sha256').hexdigest()}
 for name,root in [("tvm",pathlib.Path(tvm.__file__).parents[2]),("kcoral",pathlib.Path(kcoral.__file__).parents[2])]:
  p=subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],capture_output=True,text=True,timeout=5)
  result["git"][name]={"commit":p.stdout.strip(),"exit_code":p.returncode}
 for tool in ['nvcc','ptxas']:
  executable=shutil.which(tool)
  p=subprocess.run([executable,'--version'],capture_output=True,text=True,timeout=5) if executable else None
  result['tools'][tool]={"path":executable,"version":p.stdout if p else None}
 return result
'''
if __name__=='__main__':
 p=Program();m=p.upload(kind='module',source=SOURCE);f=p.get_function(module=m,name='manifest',cpu_only=True);p.return_(key='manifest',value=p.run(fn=f))
 with Client('http://127.0.0.1:8901') as c:r={'health':c.health(),'result':asdict(c.execute(p,timeout_seconds=30,output_limit_bytes=1000000))}
 Path('artifacts/tirx-b200/setup/service-manifest.json').write_text(json.dumps(r,indent=2))
 print(r['result']['status'],r['result'].get('error'))
