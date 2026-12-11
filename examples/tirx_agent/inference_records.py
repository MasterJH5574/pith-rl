"""Inference records of an RL episode (generate.py), stored as deltas, and their reader.

Each request of an episode is kept as inference/generation-NNNN.json: {'request': ..., 'output': ...}.
A full record holds the request's whole input_ids, so an episode of N turns at a long context stores
the growing context N times over. The "inference_records" option of an RL config chooses the form:

- "delta" (the default): a request whose input_ids extend the previous request's stores only the
  appended IDs, with 'input_ids_prefix': {'generation': the previous record's number, 'length': the
  prefix length, 'sha256': prefix_digest of the prefix} and 'input_ids_appended' in place of
  'input_ids'. The first request, and one after a compaction or any other change that does not
  append, keeps the full 'input_ids'.
- "full": every request keeps its full input_ids, as before.

The output, sampling params and every other request field are kept unchanged in both forms.
reconstruct(episode_dir) rebuilds the full input_ids of every record, from the inference/ directory
or from its archive (inference.tar.zst or inference.tar.gz, made by compressing a finished run), and
reads full records unchanged. This module uses only the standard library, so analysis scripts can
import it from a checkout's examples/tirx_agent directory.
"""
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile

MODES = ('delta', 'full')
RECORD = re.compile(r'generation-(\d+)\.json$')
ARCHIVES = ('inference.tar.zst', 'inference.tar.gz')


def mode(config):
    """The config's inference_records form: 'delta' unless it says 'full'."""
    value = config.get('inference_records', 'delta')
    if value not in MODES:
        raise ValueError(f'inference_records must be one of {MODES}')
    return value


def prefix_digest(ids):
    """The SHA-256 of a token-ID list, over its decimal IDs joined by commas."""
    return hashlib.sha256(','.join(map(str, ids)).encode()).hexdigest()


class RecordWriter:
    """The stored form of each request of one episode, in the order they are sent."""

    def __init__(self, form='delta'):
        if form not in MODES:
            raise ValueError(f'inference_records must be one of {MODES}')
        self.form = form
        self.previous = None  # (generation, input_ids) of the last request

    def stored(self, generation, request):
        """The request as its record stores it; the next request's base becomes this one."""
        ids = request['input_ids']
        previous, self.previous = self.previous, (generation, list(ids))
        if self.form == 'full' or previous is None:
            return request
        base, prefix = previous
        if len(ids) < len(prefix) or ids[:len(prefix)] != prefix:
            return request
        stored = {}
        for key, value in request.items():
            if key == 'input_ids':
                stored['input_ids_prefix'] = {'generation': base, 'length': len(prefix),
                                              'sha256': prefix_digest(prefix)}
                stored['input_ids_appended'] = list(ids[len(prefix):])
            else:
                stored[key] = value
        return stored


def inference_files(episode_dir):
    """(name, bytes) of each file of an episode's inference records, sorted by name: from the
    inference/ directory, else from its archive. None when the episode has neither."""
    episode_dir = Path(episode_dir)
    directory = episode_dir / 'inference'
    if directory.is_dir():
        return [(path.name, path.read_bytes()) for path in sorted(directory.iterdir()) if path.is_file()]
    for name in ARCHIVES:
        archive = episode_dir / name
        if archive.is_file():
            return sorted(_archive_members(archive))
    return None


def _archive_members(archive):
    if archive.name.endswith('.gz'):
        with tarfile.open(archive, 'r:gz') as tar:
            return [(Path(m.name).name, tar.extractfile(m).read()) for m in tar if m.isfile()]
    return [(Path(m.name).name, data) for m, data in _zstd_tar(archive)]


def _zstd_tar(archive):
    """The regular members of a .tar.zst archive with their bytes."""
    data = None
    try:
        from compression import zstd  # Python 3.14+
        data = zstd.decompress(archive.read_bytes())
    except ImportError:
        try:
            import zstandard
            with open(archive, 'rb') as handle:
                data = zstandard.ZstdDecompressor(max_window_size=2 ** 31).stream_reader(handle).read()
        except ImportError:
            if shutil.which('zstd') is None:
                raise RuntimeError(f'Reading {archive} needs Python 3.14, the zstandard module or zstd')
            data = subprocess.run(['zstd', '-dc', '--long=31', str(archive)], check=True,
                                  stdout=subprocess.PIPE).stdout
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:') as tar:
        return [(m, tar.extractfile(m).read()) for m in tar if m.isfile()]


def full_input_ids(request, previous, verify=True):
    """The full input_ids of a stored request, given (generation, input_ids) of the record before it
    (None for the first)."""
    if 'input_ids' in request:
        return request['input_ids']
    prefix = request['input_ids_prefix']
    if previous is None or previous[0] != prefix['generation']:
        raise ValueError(f'A delta record refers to generation {prefix["generation"]}, '
                         f'which is not the record before it')
    base = previous[1]
    if len(base) != prefix['length'] or (verify and prefix_digest(base) != prefix['sha256']):
        raise ValueError(f'The prefix of generation {prefix["generation"]} does not match its delta')
    return base + request['input_ids_appended']


def reconstruct(episode_dir, verify=True):
    """Yield (name, record) for each generation-NNNN.json of an episode in order, each record's
    request holding its full 'input_ids' (and no delta fields), whichever form and storage the
    episode used. verify checks each delta's prefix length and SHA-256."""
    files = inference_files(episode_dir)
    if files is None:
        return
    records = sorted(((int(match.group(1)), name, data) for name, data in files
                      if (match := RECORD.match(name))))
    previous = None
    for generation, name, data in records:
        record = json.loads(data)
        request = record.get('request')
        if request is not None and ('input_ids' in request or 'input_ids_prefix' in request):
            ids = full_input_ids(request, previous, verify)
            if 'input_ids' not in request:
                rebuilt = {}
                for key, value in request.items():
                    if key == 'input_ids_prefix':
                        rebuilt['input_ids'] = ids
                    elif key != 'input_ids_appended':
                        rebuilt[key] = value
                record['request'] = rebuilt
            previous = (generation, ids)
        yield name, record


def load_records(episode_dir, verify=True):
    """The records of reconstruct as a list."""
    return list(reconstruct(episode_dir, verify))
