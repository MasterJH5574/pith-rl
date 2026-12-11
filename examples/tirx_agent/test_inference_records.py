"""CPU-only checks of the delta inference records: python3 -m unittest examples.tirx_agent.test_inference_records."""
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest

from . import inference_records
from .inference_records import RecordWriter, load_records, mode, prefix_digest, reconstruct

PARAMS = {'temperature': 1.0, 'max_new_tokens': 64, 'top_k': -1}


def episode_requests():
    """An episode's requests: a growing context, a compaction summary request that extends it, the
    resumed context that does not, a repeated request and the turns after it."""
    context = list(range(100, 140))
    requests = []
    for turn in range(4):
        context = context + [1000 + turn] * 7 + [2000 + turn] * 3
        requests.append(list(context))
    requests.append(context + [7, 7, 7])  # summary request: an append
    context = [100, 101, 5, 5, 5]  # resumed context: not an append
    requests.append(list(context))
    requests.append(list(context))  # the same request again: an empty append
    for turn in range(3):
        context = context + [3000 + turn] * 5
        requests.append(list(context))
    return requests


def write_episode(directory, form, requests=None, interrupted_last=False):
    """The records generate.infer writes for the requests, in the given form; the full requests."""
    requests = requests or episode_requests()
    writer = RecordWriter(form)
    inference = directory / 'inference'
    inference.mkdir(parents=True)
    for generation, ids in enumerate(requests, 1):
        request = {'input_ids': ids, 'sampling_params': {**PARAMS, 'seed': generation}, 'return_logprob': True}
        record = {'request': writer.stored(generation, request)}
        if not (interrupted_last and generation == len(requests)):
            record['output'] = {'text': f'out {generation}',
                                'meta_info': {'output_token_logprobs': [[-0.5, 9, None]], 'weight_version': '3'}}
        (inference / f'generation-{generation:04d}.json').write_text(json.dumps(record, indent=2))
    return requests


class InferenceRecords(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_mode_defaults_to_delta(self):
        self.assertEqual(mode({}), 'delta')
        self.assertEqual(mode({'inference_records': 'full'}), 'full')
        with self.assertRaises(ValueError):
            mode({'inference_records': 'none'})

    def test_reconstruct_matches_the_full_records(self):
        write_episode(self.root / 'full', 'full')
        write_episode(self.root / 'delta', 'delta')
        old = [(p.name, json.loads(p.read_text())) for p in sorted((self.root / 'full/inference').iterdir())]
        self.assertEqual(load_records(self.root / 'delta'), old)
        self.assertEqual(load_records(self.root / 'full'), old)

    def test_delta_stores_only_appended_ids(self):
        requests = write_episode(self.root, 'delta')
        stored = [json.loads(p.read_text())['request'] for p in sorted((self.root / 'inference').iterdir())]
        full = [i for i, request in enumerate(stored) if 'input_ids' in request]
        # The first request and the resumed context after compaction are full copies.
        self.assertEqual(full, [0, 5])
        summary = stored[4]
        self.assertEqual(summary['input_ids_prefix'], {'generation': 4, 'length': len(requests[3]),
                                                       'sha256': prefix_digest(requests[3])})
        self.assertEqual(summary['input_ids_appended'], [7, 7, 7])
        self.assertEqual(stored[6]['input_ids_appended'], [])
        self.assertEqual(list(stored[1]), ['input_ids_prefix', 'input_ids_appended', 'sampling_params',
                                           'return_logprob'])
        self.assertEqual(stored[1]['sampling_params'], {**PARAMS, 'seed': 2})
        delta = sum(p.stat().st_size for p in (self.root / 'inference').iterdir())
        write_episode(self.root / 'full', 'full')
        self.assertLess(delta, sum(p.stat().st_size for p in (self.root / 'full/inference').iterdir()))

    def test_writer_keeps_the_request_sent(self):
        writer = RecordWriter()
        first = {'input_ids': [1, 2], 'sampling_params': PARAMS}
        second = {'input_ids': [1, 2, 3], 'sampling_params': PARAMS}
        self.assertIs(writer.stored(1, first), first)
        self.assertEqual(writer.stored(2, second)['input_ids_appended'], [3])
        self.assertEqual(second['input_ids'], [1, 2, 3])

    def test_interrupted_last_request(self):
        requests = write_episode(self.root, 'delta', interrupted_last=True)
        records = load_records(self.root)
        self.assertNotIn('output', records[-1][1])
        self.assertEqual(records[-1][1]['request']['input_ids'], requests[-1])

    def test_a_changed_prefix_is_refused(self):
        write_episode(self.root, 'delta')
        path = self.root / 'inference/generation-0002.json'
        record = json.loads(path.read_text())
        first = self.root / 'inference/generation-0001.json'
        changed = json.loads(first.read_text())
        changed['request']['input_ids'][0] += 1
        first.write_text(json.dumps(changed))
        with self.assertRaisesRegex(ValueError, 'does not match'):
            load_records(self.root)
        self.assertEqual(len(load_records(self.root, verify=False)), 10)
        record['request']['input_ids_prefix']['generation'] = 7
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'not the record before it'):
            load_records(self.root, verify=False)

    def test_archives_read_as_the_directory(self):
        write_episode(self.root / 'episode', 'delta')
        expected = load_records(self.root / 'episode')
        gz = self.root / 'gz'
        gz.mkdir()
        with tarfile.open(gz / 'inference.tar.gz', 'w:gz') as tar:
            tar.add(self.root / 'episode/inference', arcname='inference')
        self.assertEqual(load_records(gz), expected)
        if shutil.which('zstd'):
            zst = self.root / 'zst'
            zst.mkdir()
            tar = subprocess.run(['tar', '-C', str(self.root / 'episode'), '-cf', '-', 'inference'],
                                 check=True, stdout=subprocess.PIPE).stdout
            subprocess.run(['zstd', '-q', '--long=27', '-o', str(zst / 'inference.tar.zst')], input=tar,
                           check=True)
            self.assertEqual(load_records(zst), expected)
        self.assertEqual(list(reconstruct(self.root / 'missing')), [])

    def test_module_needs_only_the_standard_library(self):
        source = Path(inference_records.__file__).read_text()
        self.assertNotIn('from .', source)


if __name__ == '__main__':
    unittest.main()
