"""CPU-only checks for recovery from a saved first-correct acquisition."""
import asyncio
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location('optimization_study', Path(__file__).with_name('run_optimization_study.py'))
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='tirx-resume-test-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.origin = self.root / 'original'
        (self.origin / 'first').mkdir(parents=True)
        (self.origin / 'implementation').mkdir()
        self.source = 'verified kernel bytes\n'
        self.digest = hashlib.sha256(self.source.encode()).hexdigest()
        self.report = {'correct': True, 'eligible': True, 'sha256': self.digest,
                       'latency_ms': 2., 'baseline_ms': 4.}
        self.best = {'source': self.source, 'sha256': self.digest,
                     'report': self.report, 'generated_tokens': 123}
        self.state = {'history': [{'role': 'user', 'content': 'Exact acquisition history'}],
                      'usage': {'input_tokens': 555, 'output_tokens': 123, 'reasoning_tokens': 100},
                      'candidates': [self.best], 'best': self.best, 'events': [],
                      'recheck': self.report, 'termination': 'first_correct'}
        study.save(self.origin / 'config.json', {'model': 'deepseek', 'seed': 301,
                   'additional_tokens': 32768, 'image': 'sha256:original-image',
                   'arms': ['latency', 'profile']})
        study.save(self.origin / 'first/state.json', self.state)
        study.save(self.origin / 'instructions.json', {'role': 'system', 'content': 'Exact original instructions'})
        study.save(self.origin / 'infrastructure-error.json', {'type': 'CalledProcessError', 'error': 'old restore failure'})
        (self.origin / 'prompt.txt').write_text('Exact original prompt')
        (self.origin / 'workspace.tar').write_bytes(b'opaque snapshot; extraction separately tested in Docker')
        (self.origin / 'implementation/old_runner.py').write_text('# old implementation\n')

    def load(self):
        return study.load_first_checkpoint(self.origin, 'deepseek', 301, 32768)

    def test_load_exact_api_state(self):
        config, state, result = self.load()
        self.assertEqual(state, self.state)
        self.assertEqual(config['image'], 'sha256:original-image')
        self.assertEqual(result['generated_tokens'], 123)
        self.assertTrue(result['success'])

    def test_reject_changed_budget_and_started_continuation(self):
        with self.assertRaisesRegex(ValueError, 'preserve'):
            study.load_first_checkpoint(self.origin, 'deepseek', 301, 1234)
        phase = self.origin / 'latency'
        phase.mkdir()
        (phase / 'request-001.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'generation has begun'):
            self.load()

    def test_reject_source_report_mismatch(self):
        self.state['recheck']['sha256'] = 'different source'
        study.save(self.origin / 'first/state.json', self.state)
        with self.assertRaisesRegex(ValueError, 'identity mismatch'):
            self.load()

    def test_load_qwen_sample(self):
        sample = study.Sample(prompt='original', reward=2.)
        sample.tokens = [0, 1, 2, 3]
        sample.response_length = 3
        sample.rollout_log_probs = [-0.2, 0., -0.1]
        sample.loss_mask = [1, 0, 1]
        sample.metadata = {'tirx_report': self.report, 'tirx_best': self.best,
                           'tirx_termination': 'first_correct', 'tirx_candidates': [self.best]}
        study.save(self.origin / 'first/sample.json', sample.to_dict())
        config = json.loads((self.origin / 'config.json').read_text())
        config['model'] = 'qwen'
        study.save(self.origin / 'config.json', config)
        _, loaded, initial = study.load_first_checkpoint(self.origin, 'qwen', 301, 32768)
        self.assertEqual(loaded.to_dict(), sample.to_dict())
        self.assertEqual(initial['generated_tokens'], 2)

    def test_resume_main_skips_acquisition_and_preserves_evidence(self):
        original_bytes = {str(p.relative_to(self.origin)): p.read_bytes()
                          for p in self.origin.rglob('*') if p.is_file()}
        source = self.source
        phases = []
        images = []

        class Environment:
            def __init__(self, image, **kwargs):
                images.append(image)
            async def __aenter__(self): return self
            async def __aexit__(self, *_): pass
            async def artifact(self): return source

        class Evaluator:
            def __init__(self, directory, image, profiling=False):
                images.append(image)
                async def profile(source, report): return {'sha256': report['sha256'], 'metrics': {}}
                self.profiler = profile

        async def phase(directory, env, evaluator, prompt, instructions, endpoint, budget,
                        tokenizer, parent=None, initial=None):
            self.assertIsNotNone(parent, 'Acquisition must never be resampled')
            self.assertEqual(parent, self.state)
            self.assertEqual(prompt, 'Exact original prompt')
            self.assertEqual(instructions['content'], 'Exact original instructions')
            self.assertEqual(budget, 32768)
            phases.append(directory.name)
            result = deepcopy(parent)
            result['usage']['output_tokens'] += 7
            result['termination'] = 'submitted'
            return result

        async def bootstrap(env): pass
        out = self.root / 'resumed'
        args = SimpleNamespace(output=out, model='deepseek', seed=301, additional_tokens=32768,
                               proxy='http://unused.invalid', resume_from_first=self.origin)
        with patch.object(study, 'DockerEnvironment', Environment), \
             patch.object(study, 'StudyEvaluator', Evaluator), \
             patch.object(study, 'api_phase', phase), \
             patch.object(study, 'bootstrap', bootstrap), \
             patch.object(study, 'restore') as restore, \
             patch.object(study, 'snapshot', side_effect=AssertionError('No acquisition snapshot')), \
             patch('transformers.AutoTokenizer.from_pretrained', return_value=object()):
            asyncio.run(study.main(args))
        self.assertEqual(phases, ['latency', 'profile'])
        self.assertEqual(restore.call_count, 2)
        self.assertEqual(set(images), {'sha256:original-image'})
        self.assertEqual((out / 'first/state.json').read_bytes(), original_bytes['first/state.json'])
        self.assertEqual((out / 'workspace.tar').read_bytes(), original_bytes['workspace.tar'])
        self.assertEqual((out / 'acquisition-implementation/old_runner.py').read_bytes(), original_bytes['implementation/old_runner.py'])
        origin = json.loads((out / 'acquisition-origin.json').read_text())
        self.assertEqual(origin['previous_failure']['error'], 'old restore failure')
        self.assertEqual(origin['sha256']['first/state.json'], hashlib.sha256(original_bytes['first/state.json']).hexdigest())
        result = json.loads((out / 'result.json').read_text())
        self.assertEqual([result['continuations'][x]['generated_tokens'] for x in phases], [7, 7])
        self.assertEqual({str(p.relative_to(self.origin)): p.read_bytes()
                          for p in self.origin.rglob('*') if p.is_file()}, original_bytes)


if __name__ == '__main__':
    unittest.main()
