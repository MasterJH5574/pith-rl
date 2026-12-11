#!/usr/bin/env python3
"""Capture an Nsight Systems profile remotely and save its report to the required local -o path.

Put wrapper and `nsys profile` options before '--', then the application and its arguments.
Upload scripts and inputs with --send. Inspect returned reports with local nsys
(`nsys stats`, `nsys export`).

(kcoral_ncu.py's CLI for `nsys profile`; the server is implicit here.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_shim import main

if __name__ == '__main__':
    raise SystemExit(main('kcoral_nsys'))
