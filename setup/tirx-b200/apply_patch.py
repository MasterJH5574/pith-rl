#!/usr/bin/env python3
"""Exact-context patch editor for the disposable workspace; no fuzzy matching."""
from pathlib import Path
import sys


def apply_patch(text, root):
    root = Path(root).resolve()
    lines = text.strip().splitlines()
    if not lines or lines[0] != '*** Begin Patch' or lines[-1] != '*** End Patch':
        raise ValueError('Expected *** Begin Patch / *** End Patch')
    changes = {}
    i = 1
    while i < len(lines)-1:
        header = lines[i]
        kind = next((k for k in ('Add', 'Update', 'Delete') if header.startswith(f'*** {k} File: ')), None)
        if kind is None:
            raise ValueError('Expected Add/Update/Delete File header: '+header)
        path = (root / header.split(': ', 1)[1]).resolve()
        if not path.is_relative_to(root) or path == root:
            raise ValueError('Patch paths must stay inside '+str(root))
        if path in changes:
            raise ValueError('Combine changes to each file into one section')
        i += 1
        if kind == 'Delete':
            if not path.is_file(): raise ValueError('Missing file: '+str(path))
            changes[path] = None
            continue
        end = i
        while end < len(lines)-1 and not lines[end].startswith(('*** Add File:', '*** Update File:', '*** Delete File:')):
            end += 1
        body = lines[i:end]
        i = end
        if kind == 'Add':
            if path.exists(): raise ValueError('File already exists: '+str(path))
            if any(not x.startswith('+') for x in body): raise ValueError('Added lines must start with +')
            changes[path] = '\n'.join(x[1:] for x in body)+'\n'
            continue
        content = path.read_text().splitlines()
        if not body or not body[0].startswith('@@'):
            raise ValueError('Update requires @@ hunks')
        j = 0
        cursor = 0
        while j < len(body):
            if not body[j].startswith('@@'): raise ValueError('Expected @@ hunk')
            j += 1
            old, new = [], []
            eof = False
            while j < len(body) and not body[j].startswith('@@'):
                line = body[j]; j += 1
                if line == '*** End of File':
                    eof = True
                    continue
                if not line or line[0] not in ' +-': raise ValueError('Hunk lines need space, + or - prefixes')
                if line[0] in ' -': old.append(line[1:])
                if line[0] in ' +': new.append(line[1:])
            if not old:
                if content: raise ValueError('Insertion needs existing context lines')
                matches = [0]
            else:
                matches = [k for k in range(cursor, len(content)-len(old)+1)
                           if content[k:k+len(old)] == old and (not eof or k+len(old)==len(content))]
            if len(matches) != 1:
                raise ValueError(f'Hunk in {path.name} matched {len(matches)} locations; provide unique exact context')
            start = matches[0]
            content[start:start+len(old)] = new
            cursor = start + len(new)
        changes[path] = '\n'.join(content)+'\n'
    # Validate the entire patch before changing any file.
    for path, content in changes.items():
        if content is None: path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
    return [str(path) for path in changes]


if __name__ == '__main__':
    try:
        print('\n'.join(apply_patch(sys.argv[1] if len(sys.argv)==2 else sys.stdin.read(), '/workspace')))
    except (ValueError, OSError) as exc:
        print('apply_patch: '+str(exc), file=sys.stderr)
        raise SystemExit(1)
