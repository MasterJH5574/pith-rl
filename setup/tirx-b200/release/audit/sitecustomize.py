"""Writes down every file of the checkout that this Python process opens (core.py, "WHEN AN OLD RESULT HOLDS"). part.sh puts this folder on PYTHONPATH."""
import os
import sys


def _watch(tree, out):
    seen, base = set(), tree.rstrip('/') + '/'
    also = {os.path.realpath(p): n for n, _, p in (x.partition('=') for x in os.environ.get('RELEASE_AUDIT_SITE', '').split(':') if x)}
    log = os.open(os.path.join(out, f'{os.getpid()}-{os.urandom(4).hex()}'), os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)

    def hook(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes, os.PathLike)): return
        try:
            path = os.fsdecode(args[0])
            if path in seen: return
            seen.add(path)
            full = os.path.realpath(path)
            if full.startswith(base): os.write(log, (full[len(base):] + '\n').encode())
            elif full in also: os.write(log, ('SITE ' + also[full] + '\n').encode())
        except (OSError, ValueError, TypeError): pass
    sys.addaudithook(hook)


if os.environ.get('RELEASE_AUDIT_TREE') and os.environ.get('RELEASE_AUDIT_OUT'):
    _watch(os.path.realpath(os.environ['RELEASE_AUDIT_TREE']), os.environ['RELEASE_AUDIT_OUT'])
