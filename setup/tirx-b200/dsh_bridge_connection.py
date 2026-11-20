"""Give MCP protocol probes and the real connection independent evidence directories."""
import argparse
import os
from pathlib import Path
import uuid

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--image',required=True)
args=parser.parse_args()
connection=args.output/'connections'/uuid.uuid4().hex
connection.parent.mkdir(parents=True,exist_ok=True)
python='/tmp/ruihangl-b200/exploration/inference/bin/python'
bridge=Path(__file__).with_name('codex_baseline_bridge.py')
os.execv(python,[python,str(bridge),'--output',str(connection),'--image',args.image])
