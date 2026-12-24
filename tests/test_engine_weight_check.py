"""The check that the engines hold the trainer's weights: the layout rules on a small Qwen3.5 against a stand-in engine
that loads as SGLang does, and the real sync class around it. setup/tirx-b200/rl/engine_weight_probe.py proves the same
rules on the real engine and checkpoint."""
import importlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch
import torch.distributed as dist

NUM_GPUS = 0
HIDDEN, INNER, HEAD, VOCAB = 32, 48, 4, 128
P = 'model.language_model.'
TEXT = dict(dtype='bfloat16', vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INNER, num_hidden_layers=2,
            layer_types=['linear_attention', 'full_attention'], head_dim=HEAD, num_attention_heads=8, num_key_value_heads=4,
            attn_output_gate=True, attention_bias=False, linear_num_key_heads=8, linear_num_value_heads=16,
            linear_key_head_dim=2, linear_value_head_dim=2, linear_conv_kernel_dim=4)
CONFIG = dict(model_type='qwen3_5', tie_word_embeddings=False, text_config=TEXT)
KEY, VALUE = 16, 32


def checkpoint():
    shapes = {'lm_head.weight': (VOCAB, HIDDEN), P + 'embed_tokens.weight': (VOCAB, HIDDEN), P + 'norm.weight': (HIDDEN,)}
    for layer in range(2):
        shapes.update({f'{P}layers.{layer}.{name}.weight': shape for name, shape in {
            'input_layernorm': (HIDDEN,), 'post_attention_layernorm': (HIDDEN,), 'mlp.gate_proj': (INNER, HIDDEN),
            'mlp.up_proj': (INNER, HIDDEN), 'mlp.down_proj': (HIDDEN, INNER)}.items()})
    shapes.update({f'{P}layers.0.linear_attn.{name}': shape for name, shape in {
        'A_log': (16,), 'dt_bias': (16,), 'norm.weight': (2,), 'conv1d.weight': (2 * KEY + VALUE, 1, 4),
        'in_proj_qkv.weight': (2 * KEY + VALUE, HIDDEN), 'in_proj_z.weight': (VALUE, HIDDEN),
        'in_proj_a.weight': (16, HIDDEN), 'in_proj_b.weight': (16, HIDDEN), 'out_proj.weight': (HIDDEN, VALUE)}.items()})
    shapes.update({f'{P}layers.1.self_attn.{name}.weight': shape for name, shape in {
        'q_proj': (64, HIDDEN), 'k_proj': (16, HIDDEN), 'v_proj': (16, HIDDEN), 'o_proj': (HIDDEN, 32), 'q_norm': (HEAD,),
        'k_norm': (HEAD,)}.items()})
    torch.manual_seed(0)
    return {name: torch.randn(shape).to(torch.bfloat16) for name, shape in shapes.items()}


def empty(*shape, dtype=torch.bfloat16):
    return torch.full(shape, 9., dtype=dtype)


class Engine:
    """`tp` GPUs of SGLang: allocated parameters that each loaded tensor is copied into, by the names and shard rules of
    srt/models/qwen3_5.py and srt/layers/linear.py, and the checksum action."""

    def __init__(self, tp):
        self.tp, self.calls, self.warnings, self.gpus = tp, [], [], []
        self.kv = 4 * HEAD // min(tp, 4)
        norms = ['model.norm', *(f'model.layers.{i}.{n}_layernorm' for i in range(2) for n in ('input', 'post_attention'))]
        sizes = {**dict.fromkeys(norms, HIDDEN), 'model.layers.1.q_norm': HEAD, 'model.layers.1.k_norm': HEAD}
        a = 'model.layers.0.linear_attn.'
        for _ in range(tp):
            gpu = {'lm_head.weight': empty(VOCAB // tp, HIDDEN), 'model.embed_tokens.weight': empty(VOCAB // tp, HIDDEN)}
            for name, size in sizes.items():
                gpu.update({f'{name}.weight': empty(size), f'{name}.gemma_weight': empty(size)})
            for i in range(2):
                gpu.update({f'model.layers.{i}.mlp.gate_up_proj.weight': empty(2 * INNER // tp, HIDDEN),
                            f'model.layers.{i}.mlp.down_proj.weight': empty(HIDDEN, INNER // tp)})
            gpu.update({a + 'A_log': empty(16 // tp, dtype=torch.float32), a + 'dt_bias': empty(16 // tp),
                        a + 'norm.weight': empty(2), a + 'conv1d.weight': empty((2 * KEY + VALUE) // tp, 1, 4),
                        a + 'out_proj.weight': empty(HIDDEN, VALUE // tp),
                        a + 'in_proj_qkvz.weight': empty((2 * KEY + 2 * VALUE) // tp, HIDDEN),
                        a + 'in_proj_ba.weight': empty(32 // tp, HIDDEN),
                        'model.layers.1.qkv_proj.weight': empty(64 // tp + 2 * self.kv, HIDDEN),
                        'model.layers.1.o_proj.weight': empty(HIDDEN, 32 // tp),
                        'visual.blocks.0.norm1.weight': empty(8), 'model.layers.1.rotary_emb.axis_map': torch.arange(4)})
            self.gpus.append(gpu)

    def load(self, tensors):
        for name, tensor in tensors:
            for rank in range(self.tp):
                self._load(rank, name.replace(P, 'model.').replace('.self_attn', ''), tensor)

    def _load(self, rank, name, tensor):
        gpu, tp = self.gpus[rank], self.tp

        def part(target, offset, size, source, shard=rank):
            gpu[target][offset:offset + size].copy_(source[shard * size:(shard + 1) * size])
        for index, old in enumerate(('gate_proj', 'up_proj')):
            if f'.{old}.' in name:
                return part(name.replace(old, 'gate_up_proj'), index * INNER // tp, INNER // tp, tensor)
        for index, old in enumerate(('q_proj', 'k_proj', 'v_proj')):
            if f'.{old}.' in name:
                target, q = name.replace(old, 'qkv_proj'), 64 // tp
                if index == 0:
                    return part(target, 0, q, tensor)
                return part(target, q + (index - 1) * self.kv, self.kv, tensor, rank // max(1, tp // 4))
        if 'in_proj_qkv.' in name or 'conv1d' in name:
            target, offset = name.replace('in_proj_qkv.', 'in_proj_qkvz.'), 0
            for source, size in zip(tensor.split([KEY, KEY, VALUE]), (KEY // tp, KEY // tp, VALUE // tp), strict=True):
                part(target, offset, size, source)
                offset += size
            return None
        if 'in_proj_z.' in name:
            return part(name.replace('in_proj_z', 'in_proj_qkvz'), (2 * KEY + VALUE) // tp, VALUE // tp, tensor)
        for index, old in enumerate(('in_proj_b.', 'in_proj_a.')):
            if old in name:
                return part(name.replace(old, 'in_proj_ba.'), index * 16 // tp, 16 // tp, tensor)
        if name not in gpu:
            self.warnings.append(name)
            return None
        target = gpu[name]
        if any(row in name for row in ('down_proj', 'o_proj', 'out_proj')):
            tensor = tensor.chunk(tp, dim=1)[rank]
        elif target.shape != tensor.shape:
            tensor = tensor.chunk(tp)[rank]
        target.copy_(tensor)
        if (buffer := name.replace('.weight', '.gemma_weight')) != name and buffer in gpu:
            torch.add(target, 1.0, out=gpu[buffer])
        return None

    def check_weights(self, action, timeout=None):
        from slime.backends.pithtrain_utils.engine_weight_check import engine_hash
        assert action == 'checksum'
        self.calls.append('checksum')
        return {'success': True, 'ranks': [
            {'checksums': {name: engine_hash(value) for name, value in gpu.items()}, 'per_gpu_checksum': '',
             'parallelism_info': dict(tp_rank=rank, tp_size=self.tp, dp_rank=0, dp_size=1, pp_rank=0, pp_size=1,
                                      rank=rank, size=self.tp)}
            for rank, gpu in reversed(list(enumerate(self.gpus)))]}

    def __getattr__(self, name):
        return lambda **kwargs: self.calls.append(name)


@pytest.fixture
def check(monkeypatch):
    """engine_weight_check, importable without the training container."""
    stubs = {'pithtrain.contexts': {'distributed': SimpleNamespace(pp_size=1, device='cpu')},
             'pithtrain.modules.checkpoint': {'iter_canonical_parameters': None},
             'slime.backends.megatron_utils.megatron_to_hf.processors.quantizer_fp8': {'_quantize_param': None},
             'slime.backends.megatron_utils.sglang': dict.fromkeys(
                 ('FlattenedTensorBucket', 'MultiprocessingSerializer', 'monkey_patch_torch_reductions'))}
    for name, attributes in stubs.items():
        parts = name.split('.')
        for i in range(1, len(parts) + 1):
            package = '.'.join(parts[:i])
            if package in ('slime', 'slime.backends') or getattr(sys.modules.get(package), 'stub', False):
                continue
            module = ModuleType(package)
            module.__path__, module.stub = [], True
            monkeypatch.setitem(sys.modules, package, module)
        sys.modules[name].__dict__.update(attributes)
    for name in [n for n in sys.modules if n.startswith('slime.backends.pithtrain_utils')]:
        monkeypatch.delitem(sys.modules, name)
    package = ModuleType('slime.backends.pithtrain_utils')  # its __init__ may import the trainer
    package.__path__ = [str(Path(__file__).resolve().parents[1] / 'slime/backends/pithtrain_utils')]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    yield importlib.import_module('slime.backends.pithtrain_utils.engine_weight_check')
    for name in [n for n in sys.modules if n.startswith('slime.backends.pithtrain_utils.')]:
        del sys.modules[name]


def predicted(check, weights, tp, config=CONFIG):
    layout = check.Layout(config, {name: tensor.shape for name, tensor in weights.items()}, tp)
    expected = check.Expected(layout, range(tp))
    for name, tensor in weights.items():
        sent = tensor.clone()
        expected.add(name, sent)
        sent.fill_(0)  # the trainer frees a bucket once it is sent
    return layout, expected.checksums


@pytest.mark.parametrize('tp', [1, 2, 4, 8])
def test_every_engine_tensor_is_predicted(check, tp):
    weights, engine = checkpoint(), Engine(tp)
    engine.load(weights.items())
    layout, expected = predicted(check, weights, tp)
    result = check.compare(layout, expected, [engine.check_weights('checksum')], {})
    assert result['ok'], result['failures']
    assert result['compared'] == tp * (len(engine.gpus[0]) - 2) and result['not_sent'] == 2 and not layout.underivable


def test_each_changed_value_is_found_by_name(check):
    weights, engine = checkpoint(), Engine(8)
    engine.load(weights.items())
    layout, expected = predicted(check, weights, 8)
    for name in layout.targets(5):
        value = engine.gpus[5][name].reshape(-1)
        old = value[-1].clone()
        value[-1] = old + 1
        result = check.compare(layout, expected, [engine.check_weights('checksum')])
        assert result['failures'] == [f'1 mismatched: {name} (engine 0, GPU 5)']
        value[-1] = old


def test_missing_unexpected_and_changed_names_fail(check):
    weights, engine = checkpoint(), Engine(2)
    engine.load(weights.items())
    layout, expected = predicted(check, weights, 2)
    first = {}
    assert check.compare(layout, expected, [engine.check_weights('checksum')], first)['ok']
    engine.gpus[1]['model.layers.1.new.weight'] = engine.gpus[1].pop('model.layers.1.o_proj.weight')
    engine.gpus[0]['visual.blocks.0.norm1.weight'][0] = 5
    result = check.compare(layout, expected, [engine.check_weights('checksum')], first)
    assert result['failures'] == ['1 missing: model.layers.1.o_proj.weight (engine 0, GPU 1)',
                                  '1 unexpected: model.layers.1.new.weight (engine 0, GPU 1)',
                                  '1 changed_without_a_sync: visual.blocks.0.norm1.weight (engine 0, GPU 0)']
    reply = engine.check_weights('checksum')
    reply['ranks'].pop()
    assert 'reported GPUs [1]' in check.compare(layout, expected, [reply])['failures'][0]
    assert not check.compare(layout, expected, [{'success': True}])['ok'] and not check.compare(layout, expected, [])['ok']


def test_every_engine_is_compared(check):
    weights, first, second = checkpoint(), Engine(8), Engine(8)
    first.load(weights.items())
    second.load(weights.items())
    layout, expected = predicted(check, weights, 8)

    def replies():
        return [first.check_weights('checksum'), second.check_weights('checksum')]
    assert check.compare(layout, expected, replies())['ok']
    for ranks in ([], replies()[1]['ranks'][1:]):
        assert not check.compare(layout, expected, [replies()[0], {'ranks': ranks}])['ok']
    assert not check.compare(layout, {**expected, 3: {}}, replies())['ok']  # a shard that no training rank hashed
    second.gpus[7]['model.layers.0.linear_attn.A_log'][0] += 1
    assert check.compare(layout, expected, replies())['failures'] == [
        '1 mismatched: model.layers.0.linear_attn.A_log (engine 1, GPU 7)']


def test_what_cannot_be_derived_is_named(check):
    weights = checkpoint()
    q, z = f'{P}layers.1.self_attn.q_proj.weight', f'{P}layers.0.linear_attn.in_proj_z.weight'
    weights[P + 'layers.1.self_attn.extra.weight'] = torch.zeros(3)
    weights[P + 'layers.9.input_layernorm.weight'] = torch.zeros(HIDDEN)
    weights[q] = torch.zeros(60, HIDDEN)
    del weights[z]
    layout, expected = predicted(check, weights, 8)
    named = layout.underivable
    assert set(named) == {P + 'layers.1.self_attn.extra.weight', P + 'layers.9.input_layernorm.weight', q,
                          q.replace('q_proj', 'k_proj'), q.replace('q_proj', 'v_proj'), z.replace('_z', '_qkv')}
    assert 'has shape (60, 32)' in named[q] and 'is not sent' in named[z.replace('_z', '_qkv')]
    engine = Engine(8)
    engine.load(checkpoint().items())
    assert 'underivable' in check.compare(layout, expected, [engine.check_weights('checksum')])['failures'][0]
    for changed in ({'model_type': 'qwen3'}, {'quantization_config': {'quant_method': 'fp8'}}, {'tie_word_embeddings': True}):
        with pytest.raises(check.Underivable):
            check.Layout({**CONFIG, **changed}, {}, 8)


# The sync around it

@pytest.fixture
def sync(check, monkeypatch, tmp_path):
    """The real UpdateWeightFromDistributed on one rank; its broadcast reaches the stand-in engine through `wire`."""
    tensor_module = importlib.import_module('slime.backends.pithtrain_utils.update_weight_tensor')
    module = importlib.import_module('slime.backends.pithtrain_utils.update_weight_distributed')
    (tmp_path / 'config.json').write_text(json.dumps(CONFIG))
    dist.init_process_group('gloo', init_method=f'file://{tmp_path}/store', rank=0, world_size=1)
    weights, engine = checkpoint(), Engine(8)
    plan = [[tensor_module._Parameter(name, tuple(t.shape), t.dtype, 0, i, 0, 0)] for i, (name, t) in enumerate(weights.items())]
    buckets = [sum(plan[i:i + 7], []) for i in range(0, len(plan), 7)]  # packed tensors span buckets
    monkeypatch.setattr(tensor_module, '_build_plan', lambda *_: tensor_module._Plan(
        buckets, len(plan), len(plan), set(weights), dist.group.WORLD))
    monkeypatch.setattr(tensor_module, 'iter_hf_parameters', lambda *_: iter([(n, t.clone()) for n, t in weights.items()]))
    for target in (tensor_module, module):
        monkeypatch.setattr(target, 'get_gloo_group', lambda: dist.group.WORLD, raising=False)
        monkeypatch.setattr(target, 'ray', SimpleNamespace(get=lambda value: value))
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    state = SimpleNamespace(weights=weights, engine=engine, transfers=0, wire=lambda transfer, name, tensor: (name, tensor))

    def send_bucket(group_name, group, version, engines, named_tensors):
        state.transfers += named_tensors[0][0] == next(iter(weights))
        engine.load([state.wire(state.transfers, *item) for item in named_tensors])
    monkeypatch.setattr(module, 'send_bucket', send_bucket)
    state.args = SimpleNamespace(hf_checkpoint=str(tmp_path), update_weight_buffer_size=0, force_fp8_ue8m0_scale=False,
                                 colocate=False, offload_train=False, flush_cache_interval=0,
                                 engine_weight_check_path='examples.tirx_agent.engine_weights.settle')
    updater = state.updater = module.UpdateWeightFromDistributed(state.args)
    handle = SimpleNamespace(**{name: SimpleNamespace(remote=getattr(engine, name)) for name in (
        'pause_generation', 'continue_generation', 'flush_cache', 'check_weights')})
    updater._engines, updater._engine_gpu_counts = [handle], [8]

    def run(applied=None):
        state.args.optimizer_step_applied, state.transfers = applied, 0
        engine.calls.clear()
        return updater.update_weights()
    state.run = run
    yield state
    dist.destroy_process_group()


CHANGED = P + 'layers.1.self_attn.k_proj.weight'
OLD = 'old weights: an optimizer step ran, but every tensor sent is the one of the sync before'


def corrupt(until):
    def wire(transfer, name, tensor):
        if name == CHANGED and transfer <= until:
            tensor = tensor.clone()
            tensor[5, 3] += 1  # key head 1, which GPUs 2 and 3 both hold
        return name, tensor
    return wire


def test_an_equal_sync_resumes(sync):
    report = sync.run()
    assert report['ok'] and report['attempts'] == 1 and report['weight_version'] == 1 and report['not_sent'] == 2
    assert sync.engine.calls[0] == 'pause_generation' and sync.engine.calls[-2:] == ['checksum', 'continue_generation']
    sync.weights[CHANGED][0] += 1
    assert sync.run(applied=True)['ok'] and sync.run(applied=False)['ok']


def test_a_changed_value_is_sent_once_more(sync):
    sync.wire = corrupt(until=1)
    report = sync.run()
    assert report['ok'] and report['attempts'] == 2 and sync.transfers == 2
    assert report['first_failures'] == ['2 mismatched: model.layers.1.qkv_proj.weight (engine 0, GPU 2), '
                                        'model.layers.1.qkv_proj.weight (engine 0, GPU 3)']
    assert sync.engine.calls[-1] == 'continue_generation'


def test_after_a_second_mismatch_the_engines_stay_paused(sync):
    sync.wire = corrupt(until=9)
    report = sync.run()
    assert not report['ok'] and report['attempts'] == 2 and 'continue_generation' not in sync.engine.calls


@pytest.mark.parametrize('broken, ok', [(1, True), (2, False)])
def test_an_engine_that_does_not_answer_is_asked_once_more(sync, broken, ok):
    asked = []

    def check_weights(action, timeout):
        asked.append(timeout)
        if len(asked) <= broken:
            raise TimeoutError('read timed out')
        return sync.engine.check_weights(action)
    sync.updater._engines[0].check_weights = SimpleNamespace(remote=check_weights)
    report = sync.run()
    assert report['ok'] is ok and report['attempts'] == 2 and asked == [180, 180] and sync.transfers == 1
    assert 'read timed out' in report['first_failures'][0]
    assert ('continue_generation' in sync.engine.calls) is ok


def test_a_name_that_the_engine_only_warns_about_fails(sync):
    assert sync.run()['ok']
    name = P + 'layers.0.mlp.down_proj.weight'
    sync.weights[name] += 1
    sync.wire = lambda transfer, n, tensor: (n.replace('down_proj', 'down_projection') if n == name else n, tensor)
    report = sync.run(applied=True)
    assert sync.engine.warnings and not report['ok']
    assert report['failures'][0].startswith('8 mismatched: model.layers.0.mlp.down_proj.weight (engine 0, GPU 0)')


def test_old_weights_fail_on_either_side(sync):
    assert sync.run()['ok']
    assert sync.run(applied=True)['failures'] == [OLD]  # the trainer sends what it sent before, although a step ran
    old = sync.weights[CHANGED].clone()
    sync.weights[CHANGED] += 1
    sync.wire = lambda transfer, name, tensor: (name, old if name == CHANGED else tensor)  # the engine keeps the old ones
    assert 'qkv_proj' in sync.run(applied=True)['failures'][0]


def test_a_skipped_step_must_leave_the_weights(sync):
    assert sync.run()['ok']
    sync.weights[CHANGED] += 1
    assert sync.run(applied=False)['failures'] == ['8 tensors changed although no optimizer step ran']


def test_without_the_option_nothing_is_asked(sync):
    sync.args.engine_weight_check_path = None
    assert sync.run() is None and 'checksum' not in sync.engine.calls and sync.engine.calls[-1] == 'continue_generation'


# The driver's side

def report(ok, **changed):
    return {'ok': ok, 'weight_version': 3, 'compared': 5, 'attempts': 2, 'failures': [] if ok else ['1 mismatched: x'],
            'first_failures': ['1 mismatched: x'], **changed}


def test_the_run_saves_and_stops(tmp_path, monkeypatch):
    from examples.tirx_agent import alignment_hold, engine_weights
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    args, saves = SimpleNamespace(save=str(tmp_path / 'checkpoint'), load=None, num_rollout=4, save_interval=2), []

    def save_weights(model_saved, on_model_saved):
        saves.append(model_saved)
        on_model_saved(2)
        return 2
    assert engine_weights.settle(args, 1, report(True), save_weights=save_weights) and not saves
    assert not (tmp_path / alignment_hold.STOPPED).exists()
    assert engine_weights.settle(args, 1, report(False), save_weights=save_weights) is False and saves == [False]
    stop = json.loads((tmp_path / alignment_hold.STOPPED).read_text())
    assert stop['cause'] == "the engines do not hold the trainer's weights" and stop['weights']['step'] == 2
    result = alignment_hold.stopped_result(tmp_path, 4, 2)
    assert result['cause'] == stop['cause'] and result['checkpoint_step'] == 2
    assert json.loads((tmp_path / 'engine-weights/v3.json').read_text())['failures'] == ['1 mismatched: x']


def test_a_failure_to_log_comes_after_the_save(tmp_path, monkeypatch):
    from examples.tirx_agent import alignment_hold, engine_weights
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    args = SimpleNamespace(save=str(tmp_path / 'checkpoint'), load=None, num_rollout=4, save_interval=2)

    def log(*_):
        raise ConnectionError('W&B')
    monkeypatch.setattr(engine_weights, 'log', log)
    with pytest.raises(ConnectionError):
        engine_weights.settle(args, 1, report(False), save_weights=lambda **_: 2)
    assert json.loads((tmp_path / alignment_hold.STOPPED).read_text())['weights']['step'] == 2


def test_a_failure_before_the_first_update_saves_nothing(tmp_path, monkeypatch):
    from examples.tirx_agent import alignment_hold, engine_weights
    monkeypatch.setenv('TIRX_RL_OUTPUT', str(tmp_path))
    args = SimpleNamespace(save=str(tmp_path / 'checkpoint'), load=None, num_rollout=4, save_interval=2)
    assert engine_weights.settle(args, -1, report(False), save_weights=lambda **_: None) is False
    assert json.loads((tmp_path / alignment_hold.STOPPED).read_text())['weights']['step'] is None
    assert not (tmp_path / alignment_hold.KEEP).exists()
