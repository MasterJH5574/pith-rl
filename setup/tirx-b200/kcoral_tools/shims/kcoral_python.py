#!/usr/bin/env python3
"""Run a noninteractive Python script, -c command, or -m module remotely.

Put wrapper options before '--' and Python arguments after it. Upload scripts,
modules, and inputs with --send. Only stdout/stderr and exit status return;
files written remotely are not downloaded.
Use the existing remote environment for kernel diagnostics; do not install
packages, run environment setup, or modify server configuration or shared files.

(tirx-harness evolution/remote/kcoral_python.py; the server is implicit here.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_shim import main

if __name__ == '__main__':
    raise SystemExit(main('kcoral_python'))
