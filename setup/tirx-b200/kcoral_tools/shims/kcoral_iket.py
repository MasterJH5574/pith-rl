#!/usr/bin/env python3
"""Profile remotely with IKET and save the output directory locally.

Put wrapper options before '--', followed by run-iket options and
'profile [options] -- application [args]'. Inspect returned traces locally.

(tirx-harness evolution/remote/kcoral_iket.py; the server is implicit here.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_shim import main

if __name__ == '__main__':
    raise SystemExit(main('kcoral_iket'))
