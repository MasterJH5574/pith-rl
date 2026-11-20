import json, os, glob, importlib.util
import tvm
import tvm.tirx
from tvm.script import tirx as T
from tvm.script.tirx import tile as Tx
from tvm.tirx.cuda.tile_primitive.tma_utils import mma_shared_layout
print(json.dumps({'tvm':tvm.__version__, 'cwd':os.getcwd(),
 'devices':glob.glob('/dev/nvidia*'), 'home_visible':os.path.exists('/home/benchsrv/.ssh'),
 'docker_socket':os.path.exists('/var/run/docker.sock'),
 'gpu_exists':tvm.cuda(0).exist,'name':tvm.cuda(0).device_name,
 'compute':tvm.cuda(0).compute_version,
 'harness_available':importlib.util.find_spec('tirx_harness') is not None}))
