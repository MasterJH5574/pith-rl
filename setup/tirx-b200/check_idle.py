"""Reject active GPU jobs; allow only tiny idle driver bookkeeping allocations."""
import csv
import io
import json
import os
import subprocess
import sys

def check(uuid):
    text=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    rows=list(csv.reader(io.StringIO(text)))
    row=next((r for r in rows if r[0].strip()==uuid),None)
    # This shared driver can retain 4 MiB on otherwise idle devices after a
    # CUDA process exits. That is not a resident model. Process and utilization
    # checks still reject active jobs, including jobs with small allocations.
    if row is None or int(row[2]) > 16 or int(row[3]) != 0:
        raise RuntimeError(f'Selected GPU unavailable or busy: {row}')
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    if any(r[0].strip()==uuid for r in csv.reader(io.StringIO(processes))):
        raise RuntimeError('Selected GPU has a compute process')
    return {'uuid':uuid,'name':row[1].strip(),'memory_used_mib':int(row[2]),'utilization_percent':int(row[3])}

if __name__=='__main__':
    selected = sys.argv[1].split(',')
    if not all(selected) or len(set(selected)) != len(selected):
        raise ValueError('Select distinct GPU UUIDs')
    checked = [check(uuid) for uuid in selected]
    print(json.dumps(checked[0] if len(checked) == 1 else checked))
