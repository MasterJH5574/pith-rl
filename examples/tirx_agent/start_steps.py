"""The recorded check steps of a start kernel, for the episodes that start from it.

Many episodes check the unchanged start kernel: the same bytes, tool and image each time, for up to 15 minutes. With
"check_reuse": true (generate.py; off by default) such a check gets its results from a record that rl/record_start_steps.py
made in such a sandbox before the run, and says so. harness_check.Steps does all of it: a record holds the files that a
probe left in the sandbox's own store, byte for byte, and an episode's sandbox has them read-only in a second folder
(enroot_worker.start_steps). There a file is found only by a name that covers the bytes, their place, the task's files, the
checker's files and the environment, so a file of anything else is never read.

What such a name cannot cover is the image and the executor, so a record is only for the setup that made it (identity).
Without one for this setup the checks run as always, and the episode's tirx_start_steps says so. evaluate has no record.
"""
import hashlib
import json
import os
from pathlib import Path

from .enroot_worker import START_STEPS_LIMIT

SCHEMA = 1
STEPS = ('dump', 'racecheck', 'synccheck', 'numsim')


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def identity(variant, image, runtime, shape=None):
    """What a check of these bytes in an episode's sandbox depends on, as digests."""
    files = (runtime.get('shape_files', {}).get(variant.task, {}).get(shape) if shape
             else runtime.get('task_files', {}).get(variant.task))
    return {'sha256': variant.sha256, 'task': variant.task, 'shape': shape, 'image': _digest(image),
            'executor': _digest([runtime.get('runtime_id'), runtime.get('execution_sha256')]), 'task_files': _digest(files),
            'check_files': _digest(runtime.get('gate_files')),
            'masks': _digest(runtime.get('task_masks', {}).get(variant.task, []))}


def folder():
    return Path(os.environ['TIRX_RL_RUNTIME']) / 'start-steps'


def record_path(parts, directory=None):
    return Path(directory or folder()) / f"{parts['sha256']}-{_digest(parts)[:16]}.json"


def record(parts, files, seconds):
    """The record of one passed probe from {name: text} of the sandbox's step store; ValueError unless every step is there."""
    found, at = {}, []
    for name, text in files.items():
        digest, content = text.split('\n', 1)
        step = json.loads(content)
        if (hashlib.sha256(content.encode()).hexdigest() != digest or step['sha256'] != parts['sha256']
                or step['result']['status'] != 'passed'):
            raise ValueError(f"{name} is not a passed step of the start kernel: {step['step']} {step['result']['status']}")
        found[step['step']] = name
        at.append(step['at'])
    if sorted(found) != sorted(STEPS) or len(files) != len(STEPS):
        raise ValueError(f'the probe left the steps {sorted(found)}, not {sorted(STEPS)}')
    return {'schema': SCHEMA, 'identity': parts, 'at': min(at), 'seconds': round(seconds, 1), 'steps': files}


def save(content, directory=None):
    """Write the record atomically: a reader sees all of it or none. Its path."""
    path, data = record_path(content['identity'], directory), json.dumps(content).encode()
    if len(data) > START_STEPS_LIMIT:
        raise ValueError(f'the record has {len(data)} bytes, more than {START_STEPS_LIMIT}')
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(f'.{path.name}.{os.getpid()}')
    scratch.write_bytes(data)
    os.replace(scratch, path)
    return path


def find(variant, image, runtime, shape=None, directory=None):
    """({'path', 'sha256'} of the record file for the sandbox or None, the episode's tirx_start_steps)."""
    parts = identity(variant, image, runtime, shape)
    try:
        path = record_path(parts, directory)
        data = path.read_bytes()
        content = json.loads(data)
        if len(data) > START_STEPS_LIMIT or content['schema'] != SCHEMA or content['identity'] != parts:
            return None, {'available': False, 'reason': 'a record of another setup'}
        return ({'path': str(path), 'sha256': hashlib.sha256(data).hexdigest()},
                {'available': True, 'recorded_at': content['at'], 'seconds': content['seconds']})
    except FileNotFoundError:
        return None, {'available': False, 'reason': 'no record of this start kernel for this setup'}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, {'available': False, 'reason': f'unreadable record: {type(error).__name__}'}
