"""Prove and time --engine-weight-check-path on real SGLang engines, on one node: eight GPUs, five for transfers alone.

proof:     an engine on eight GPUs loads the checkpoint from disk by itself; every checksum it reports must be the one
           that engine_weight_check.Layout predicts from the checkpoint files. Nothing is sent.
transfers: an engine on four GPUs starts with random weights and gets the checkpoint from the trainer's own
           UpdateWeightFromDistributed on another GPU, with requests in flight. Then the cases that must fail: a changed
           value (once, and twice), a tensor left out, a name the engine does not know, a reply without a name, and old
           weights on either side.
usage: engine_weight_probe.py <output json> [proof] [transfers]
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

# As slime/ray/actor_group.py sets it for the trainer: SGLang always has it off, and both sides have to agree.
os.environ['NCCL_CUMEM_ENABLE'] = os.environ['NCCL_NVLS_ENABLE'] = '0'
os.environ.update(NCCL_DEBUG='INFO', NCCL_DEBUG_FILE=str(Path(sys.argv[1]).parent / 'nccl.%h.%p'))

import requests
import torch
import torch.distributed as dist
from safetensors import safe_open

from pithtrain.contexts import distributed
from slime.backends.pithtrain_utils import engine_weight_check as check
from slime.backends.pithtrain_utils import update_weight_distributed as uw, update_weight_tensor as ut
from slime.backends.sglang_utils.sglang_engine import SGLangEngine

MODEL = os.environ['TIRX_HF_CHECKPOINT']
# This process is the trainer, on cuda:0; the engine for the transfers has the GPUs after it.
GPUS = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
HOST = '127.0.0.1'
BUCKET_BYTES = 2 ** 29
pool = ThreadPoolExecutor(8)


class Engine:
    """One SGLang server and, by attribute, the actor methods that the weight sync calls on it."""

    def __init__(self, gpus, first, port, *options):
        self.url = f'http://{HOST}:{port}'
        started = time.monotonic()
        self.process = subprocess.Popen(
            [sys.executable, '-m', 'sglang.launch_server', '--model-path', MODEL, '--tp-size', str(gpus),
             '--mem-fraction-static', '0.7', '--trust-remote-code', '--skip-server-warmup', '--host', HOST,
             '--port', str(port), '--base-gpu-id', str(first), *options])
        self.actor = SimpleNamespace(node_rank=0, server_host=HOST, server_port=port, _weight_update_groups=set())
        self.actor._make_request = lambda *a, **k: SGLangEngine._make_request(self.actor, *a, **k)
        while True:
            try:
                if requests.get(self.url + '/health', timeout=3).status_code == 200:
                    break
            except requests.RequestException:
                pass
            if self.process.poll() is not None or time.monotonic() - started > 900:
                raise RuntimeError('the engine did not start')
            time.sleep(2)
        self.start_seconds = time.monotonic() - started

    def __getattr__(self, name):
        return SimpleNamespace(remote=lambda *a, **k: pool.submit(getattr(SGLangEngine, name), self.actor, *a, **k))

    def ask(self, text='The capital of France is', tokens=24):
        reply = requests.post(self.url + '/generate', timeout=120, json={
            'text': text, 'sampling_params': {'temperature': 0, 'max_new_tokens': tokens}})
        reply.raise_for_status()
        return reply.json()['text']

    def stop(self):
        self.process.terminate()
        try:
            self.process.wait(30)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def get(refs):
    return [ref.result() for ref in refs] if isinstance(refs, list) else refs.result()


def read_tensors(device, read=lambda tensors, name: tensors.get_tensor(name)):
    """(name, tensor) of what the trainer sends, file by file."""
    index = json.loads(Path(MODEL, 'model.safetensors.index.json').read_text())['weight_map']
    names = ut.trained_index_names(Path(MODEL))
    for file in sorted({index[name] for name in names}):
        with safe_open(f'{MODEL}/{file}', 'pt', device=device) as tensors:
            for name in sorted(name for name in names if index[name] == file):
                yield name, read(tensors, name)


def proof():
    engine = Engine(len(GPUS), 0, 31080)
    try:
        started = time.monotonic()
        reply = get(engine.check_weights.remote(action='checksum'))
        engine_seconds = time.monotonic() - started
        answer = engine.ask()
        shapes = dict(read_tensors('cpu', lambda tensors, name: tensors.get_slice(name).get_shape()))
        layout = check.Layout(check.read_config(MODEL), shapes, len(GPUS))
        expected = check.Expected(layout, range(len(GPUS)))
        for name, tensor in read_tensors('cuda:0'):
            expected.add(name, tensor)
        report = check.compare(layout, expected.checksums, [reply], {})
        others = sorted({name for row in reply['ranks'] for name in row['checksums'] if check.NOT_SENT.fullmatch(name)})
        return {'passed': report['ok'] and 'Paris' in answer, 'sent_tensors': len(shapes), 'report': report,
                'engine_tensors_per_gpu': [len(row['checksums']) for row in reply['ranks']], 'not_sent': others,
                'engine_start_seconds': engine.start_seconds, 'engine_seconds': engine_seconds,
                'one_gpu_hashes_all_shards_seconds': expected.seconds, 'answer': answer}
    finally:
        engine.stop()


def transfers():
    torch.cuda.set_device(0)
    dist.init_process_group('nccl', init_method=f'tcp://{HOST}:29411', world_size=1, rank=0)
    gloo = dist.new_group([0], backend='gloo')
    distributed.pp_size, distributed.device = 1, torch.device('cuda:0')
    tensors = dict(read_tensors('cuda:0'))
    order = list(tensors)
    buckets, size = [[]], 0
    for index, (name, tensor) in enumerate(tensors.items()):
        if size >= BUCKET_BYTES:
            buckets.append([])
            size = 0
        buckets[-1].append(ut._Parameter(name, tuple(tensor.shape), tensor.dtype, 0, index, 0, 0))
        size += tensor.nbytes
    ut._build_plan = lambda *_: ut._Plan(buckets, len(order), len(order), set(order), dist.group.WORLD)
    ut.iter_hf_parameters = lambda *_: iter(list(tensors.items()))
    ut.get_gloo_group = uw.get_gloo_group = lambda: gloo
    ut.ray = uw.ray = SimpleNamespace(get=get, _private=SimpleNamespace(
        services=SimpleNamespace(get_node_ip_address=lambda: HOST)))
    state = SimpleNamespace(transfer=0, wire=None)
    send_bucket = uw.send_bucket

    def wired(group_name, group, version, engines, named):
        state.transfer += named[0][0] == order[0]
        if state.wire is not None:
            named = [item for item in (state.wire(state.transfer, *pair) for pair in named) if item is not None]
        return send_bucket(group_name, group, version, engines, named)
    uw.send_bucket = wired

    engine = Engine(4, 1, 31090, '--load-format', 'dummy')
    cases = {}
    try:
        args = SimpleNamespace(hf_checkpoint=MODEL, update_weight_buffer_size=BUCKET_BYTES, force_fp8_ue8m0_scale=False,
                               colocate=False, offload_train=False, flush_cache_interval=0, update_weight_start_version=0,
                               engine_weight_check_path=None)
        updater = uw.UpdateWeightFromDistributed(args)
        updater.connect_rollout_engines([engine], [4], [0])

        def run(name, ok, attempts=1, *, wire=None, applied=None, says='', checked=True):
            """One sync with two requests in flight; a failed one leaves the engine paused, so resume it for the next."""
            state.wire, state.transfer, args.optimizer_step_applied = wire, 0, applied
            args.engine_weight_check_path = 'on' if checked else None
            running = [pool.submit(engine.ask, 'Write a long story.', 200) for _ in range(2)] if cases else []
            time.sleep(1 if running else 0)
            started = time.monotonic()
            report = updater.update_weights()
            seconds = time.monotonic() - started
            paused = all(not request.done() for request in running)
            if report is not None and not report['ok']:
                get(engine.continue_generation.remote(torch_empty_cache=False))
            for request in running:
                request.result()
            answer = engine.ask()
            passed = (report is None) if not checked else (
                report['ok'] == ok and report['attempts'] == attempts
                and says in '; '.join(report['failures'] or report['first_failures']))
            passed = passed and (not ok or 'Paris' in answer) and (ok or paused)
            cases[name] = {'passed': passed, 'seconds': seconds, 'report': report, 'answer': answer}
            print(f'[{name}] {"passed" if passed else "FAILED"} in {seconds:.2f} s: '
                  f'{"" if report is None else report["failures"] or report["first_failures"]}', flush=True)

        layer = ut.hf_text_prefix(MODEL) + 'layers.3.'
        k, down = layer + 'self_attn.k_proj.weight', layer + 'mlp.down_proj.weight'
        assert k in tensors and down in tensors

        def changed(until):
            def wire(transfer, name, tensor):
                if name == k and transfer <= until:
                    tensor = tensor.clone()
                    tensor[300, 7] += 1
                return name, tensor
            return wire

        def step():
            """What an update does to one tensor; in place, as the trainer's."""
            tensors[down].view(torch.int16)[0, 0] ^= 1

        run('equal', True)
        run('equal again', True)
        run('without the check', True, checked=False)
        run('changed value once', True, 2, wire=changed(1), says='model.layers.3.qkv_proj.weight')
        run('changed value twice', False, 2, wire=changed(2), says='model.layers.3.qkv_proj.weight')
        run('repaired', True)
        step()
        run('a real update', True, applied=True)
        run('a skipped update', True, applied=False)
        run('old weights sent', False, 2, applied=True, says='old weights')
        old = tensors[down].clone()
        step()
        run('old weights kept', False, 2, applied=True, says='model.layers.3.mlp.down_proj.weight',
            wire=lambda transfer, name, tensor: (name, old if name == down else tensor))
        run('tensor left out', False, 2, says='model.layers.3.mlp.down_proj.weight',
            wire=lambda transfer, name, tensor: None if name == down else (name, tensor))
        run('unknown name', False, 2, says='model.layers.3.mlp.down_proj.weight',
            wire=lambda transfer, name, tensor: (name.replace('down_proj', 'down_projection') if name == down else name, tensor))
        asked = SGLangEngine.check_weights

        def lacking(actor, action, timeout=None):
            reply = asked(actor, action, timeout)
            del reply['ranks'][0]['checksums']['model.layers.3.o_proj.weight']
            return reply
        SGLangEngine.check_weights = lacking
        run('reply without a name', False, 2, says='missing: model.layers.3.o_proj.weight')
        SGLangEngine.check_weights = asked
        run('equal at the end', True)
        return {'passed': all(case['passed'] for case in cases.values()), 'engine_start_seconds': engine.start_seconds,
                'cases': cases}
    finally:
        engine.stop()


def main():
    output, phases = Path(sys.argv[1]), sys.argv[2:] or ['proof', 'transfers']
    result = {}
    for name in phases:
        result[name] = {'proof': proof, 'transfers': transfers}[name]()
        output.write_text(json.dumps(result, indent=2, default=str))
        if not result[name]['passed']:
            break  # without the proof the other cases say nothing
    passed = len(result) == len(phases) and all(phase['passed'] for phase in result.values())
    if 'proof' in result:
        print('Proof:', json.dumps({k: v for k, v in result['proof'].items() if k != 'not_sent'}), flush=True)
    print('Engine weight probe:', 'passed' if passed else 'FAILED', flush=True)
    os._exit(0 if passed else 1)  # the transfer group's other members are gone: no orderly teardown


if __name__ == '__main__':
    main()
