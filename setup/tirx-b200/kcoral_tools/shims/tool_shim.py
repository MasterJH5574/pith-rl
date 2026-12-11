"""Workspace side of the GPU tools: the tirx-harness kcoral CLIs (evolution/remote), whose requests
the controller sends to the GPU machine.

Each tool keeps the harness CLI, except that the server is implicit (no --remote). Parsing, checks
and input packing are the harness's own code. Run as the whole command, the controller runs the
request on the GPU and returns its output; anywhere else (a pipeline, a script) this only checks the
arguments and says so. `--prepare-request` is the controller's mode: it writes the parsed request
and the packed inputs under .tirx/request/ for the controller to send.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REQUEST = HERE / 'request'
INPUT_LIMIT = 32 * 1024**2
NOTE = ('In this workspace: the server is implicit (no --remote). Run the tool as the whole command, '
        'with no cd, pipes, redirection or && around it. Each run is stopped after 90 s on the GPU and '
        "counts against the episode's GPU runs; ncu, nsys, compute-sanitizer and iket runs count as two. "
        'kcoral_ncu and kcoral_nsys also save a text summary of the report beside it, with .txt added.')
WHOLE_COMMAND = ('{tool}: GPU tools run only as the whole command, e.g.\n'
                 '  python /workspace/.tirx/{tool}.py --send /workspace/probe.py -- probe.py\n'
                 'with no cd, pipes, redirection or && around it. Nothing ran.')


def module(tool):
    import importlib
    return importlib.import_module(f'evolution.remote.{tool}')


def with_remote(argv):
    """The harness CLI requires --remote; the server here is implicit."""
    return ['--remote', 'implicit', *argv]


def help_text(tool):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            module(tool).parse_args(['--help'])
        except SystemExit:
            pass
    lines = []
    skip = False
    for line in out.getvalue().splitlines():
        if line.strip().startswith('--remote'):
            skip = True
            continue
        line = line.replace(' --remote REMOTE', '')
        if skip and line.startswith('    ') and not line.lstrip().startswith('-'):
            continue
        skip = False
        lines.append(line)
    return '\n'.join(lines) + '\n\n' + NOTE


class _Usage(io.TextIOBase):
    """stderr without the implicit --remote in argparse's usage lines."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        return self.stream.write(text.replace(' --remote REMOTE', ''))

    def flush(self):
        self.stream.flush()


def prepare(tool, argv):
    """Parse as the harness does, apply its local checks, pack the inputs; write the request."""
    from evolution.remote.kcoral_tool import pack_inputs
    parsed = module(tool).parse_args(with_remote(argv))
    request = {'tool': tool}
    if tool == 'kcoral_python':
        args, arguments = parsed
        request['arguments'] = arguments
    elif tool == 'kcoral_ncu':
        args, ncu_args, application = parsed
        output = args.export.absolute()
        if output.is_dir():
            sys.exit(f'{tool}: ValueError: -o must name a local file, not a directory: {output}')
        if os.path.lexists(output) and not args.force_overwrite:
            sys.exit(f'{tool}: ValueError: output already exists (use -f to replace): {output}')
        request.update(ncu_args=ncu_args, application=application, export=str(output),
                       force_overwrite=args.force_overwrite)
    elif tool == 'kcoral_nsys':
        args, nsys_args, application = parsed
        output = args.output.absolute()
        if output.is_dir():
            sys.exit(f'{tool}: ValueError: -o must name a local file, not a directory: {output}')
        if os.path.lexists(output) and not args.force_overwrite:
            sys.exit(f'{tool}: ValueError: output already exists (use -f to replace): {output}')
        request.update(nsys_args=nsys_args, application=application, export=str(output),
                       force_overwrite=args.force_overwrite)
    elif tool == 'kcoral_compute_sanitizer':
        args, forwarded = parsed
        request.update(arguments=forwarded, fetch=args.fetch, force_overwrite=args.force_overwrite,
                       output_dir=str(args.output_dir.absolute()) if args.output_dir else None)
    else:  # kcoral_iket
        args, forwarded = parsed
        request.update(arguments=forwarded, output_dir=str(args.output_dir.absolute()),
                       force_overwrite=args.force_overwrite)
    request.update(env=args.env, timeout=args.timeout)
    try:
        archive = pack_inputs(args.send)
    except ValueError as error:
        sys.exit(f'{tool}: ValueError: {error}')
    if len(archive) > INPUT_LIMIT:
        sys.exit(f'{tool}: the --send inputs take {len(archive) / 1024**2:.1f} MiB; the limit is '
                 f'{INPUT_LIMIT // 1024**2} MiB')
    REQUEST.mkdir(exist_ok=True)
    (REQUEST / 'inputs.tar').write_bytes(archive)
    (REQUEST / 'request.json').write_text(json.dumps(request))
    print('request prepared')
    return 0


def main(tool):
    argv = sys.argv[1:]
    sys.stderr = _Usage(sys.stderr)
    if argv[:1] == ['--prepare-request']:
        return prepare(tool, argv[1:])
    if '-h' in argv or '--help' in argv:
        print(help_text(tool))
        return 0
    module(tool).parse_args(with_remote(argv))  # the harness's own argument errors
    print(WHOLE_COMMAND.format(tool=tool), file=sys.stderr)
    return 2
