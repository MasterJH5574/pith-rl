#!/usr/bin/env python3
"""Capture an Nsight Systems profile remotely and save its report to the required local -o path.

Put wrapper and `nsys profile` options before '--', then the application and its arguments.
Upload scripts and inputs with --send. Inspect returned reports with local nsys
(`nsys stats`, `nsys export`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evolution.remote.kcoral_tool import add_wrapper_args, validate_wrapper_args


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_wrapper_args(parser)
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="exact LOCAL report filename, ending in .nsys-rep (required)",
    )
    parser.add_argument(
        "-f", "--force-overwrite", action="store_true", help="replace an existing local report"
    )
    if "--" not in argv:
        if "--help" in argv or "-h" in argv:
            parser.parse_args(["--help"])
        parser.error("separate the application from profile options with '--'")
    boundary = argv.index("--")
    args, nsys_args = parser.parse_known_args(argv[:boundary])
    application = argv[boundary + 1 :]
    if not application:
        parser.error("an application is required after '--'")
    validate_wrapper_args(parser, args)
    if args.output.suffix != ".nsys-rep":
        parser.error("-o must end in .nsys-rep")
    # Profile capture only: the report path is managed by the wrapper.
    for token in nsys_args:
        option = token.split("=", 1)[0]
        if option in {"-o", "--output", "--force-overwrite", "-h", "--help", "-v", "--version"} or (
            token.startswith("-o") and not token.startswith("--")
        ):
            parser.error(f"{option} is managed by the wrapper or belongs to local nsys")
    return args, nsys_args, application
