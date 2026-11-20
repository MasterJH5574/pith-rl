"""CPU-only checker runner, executed inside the image."""
import json
import sys
import numpy as np
sys.path.insert(0,'/opt/trusted')
import native_reference
from tirx_harness import synccheck, racecheck
inputs={x:np.zeros((128,128),dtype='uint16') for x in ['A','B','C']}
reports={name:fn(native_reference.gemm,inputs).to_dict() for name,fn in [('synccheck',synccheck),('racecheck',racecheck)]}
print(json.dumps(reports,indent=2))
