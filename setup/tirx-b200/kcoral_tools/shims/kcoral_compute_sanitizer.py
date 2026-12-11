#!/usr/bin/env python3
"""Run Compute Sanitizer remotely, with optional log/record retrieval.

Put wrapper options before '--', followed by native sanitizer/application args.
Use --error-exitcode 1 to make sanitizer findings fail the command.

(tirx-harness evolution/remote/kcoral_compute_sanitizer.py; the server is implicit here.)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_shim import main

if __name__ == '__main__':
    raise SystemExit(main('kcoral_compute_sanitizer'))
