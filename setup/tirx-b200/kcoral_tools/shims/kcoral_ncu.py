#!/usr/bin/env python3
"""Capture NCU remotely and save its report to the required local -o path.

Put wrapper and NCU options before '--', then the application and its arguments.
Upload scripts and inputs with --send. Inspect returned reports with local ncu.

(tirx-harness evolution/remote/kcoral_ncu.py; the server is implicit here.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_shim import main

if __name__ == '__main__':
    raise SystemExit(main('kcoral_ncu'))
