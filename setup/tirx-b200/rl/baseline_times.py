"""Derive baseline-times.json: how long PyTorch takes on each task, from recorded judge reports. Sends nothing.

Evaluations do not time the task's Torch reference (remote_executor.TIME_BASELINE_ENV); the torch_ms and speedup
that a from-scratch episode shows come from this file (performance_reward.baseline_ms). They are information for the
model; the reward's reference, PyTorch on some tasks, is in harness-calibration.json (record_calibration.py writes both). A task's value (baseline_ms; baseline_from says which it is) is the median over the
calibration requests alone for the tasks in FROM_CALIBRATION, and for every other over all recorded requests that timed it
- on the judge's present GPU, with the pinned timer and timer backend, and the pinned compiler or one of
  EARLIER_COMPILERS (PyTorch's time does not depend on TIRx);
- with the task's present oracle, or an earlier one with the same Torch code and timed case (EARLIER).
Each request counts once, whatever files hold it. The spread is kept beside it: PyTorch dispatches from the host's CPU,
so its time grows with the load of the judge's host, by up to 2x for the linear-attention tasks. calibration_ms is
the median of the calibration requests alone (workspace/harness-timing), sent one at a time.

Reads episode.json, result.json and evaluation-*.json under each ROOT and the episode.json in salvage archives
(<episode>.tar.gz). To add a task, or after a change of the GPU, compiler, timer or an oracle, time it first with
calibrate_registry_task.py, whose requests do time the reference.

baseline-times.json (its calibration values and every spread) was derived on the cluster at 16:29 UTC on 2026-12-23, by
job 5488017, with P the cluster's shared pith-rl directory and these ROOTs:
    $P/*/workspace $P/image-v12r/gate*-checkout/workspace $P/salvage ~/pith-rl/*/workspace
Runs since then have added, moved and archived requests under them, so the same command can now give other medians.

usage: baseline_times.py OUTPUT.json ROOT... [--jobs N]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import median
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.performance_reward import COMPILER, DEVICE, HARNESS_CALIBRATION  # noqa: E402
from examples.tirx_agent.task_registry import find_task_id  # noqa: E402

EARLIER_COMPILERS = ('0.1.1.dev17+g3b42a814f',)
# Oracles (reference_sha256) before cases other than the timed one were added, before more kernels were accepted
# (mxfp8_quantize), before other cases changed (mla_decode, paged_gqa_decode, rope_kv_append), or before the NumSim case changed (all others):
# torch_reference is the same, and test_oracle_timed_case.py holds the timed case to the same bytes.
EARLIER = {
    'grouped_fp8_gemm_e4m3_b200_4_16384_512_1024_v2': ('35e938da', '96654aa3'),
    'gemm_mlp_bf16_b200_256_8192_4096_v2': ('c98a5b25', 'a1acf76b'),
    'gemm_mlp_bf16_b200_128_14336_4096_v1': ('3670c52b', '7acfa72e'),
    'gemv_decode_bf16_b200_16_4096_14336_v1': ('bba871d0', 'f97ed65c'),
    'gdn_prefill_fp32_b200_3_4096_16_128_v2': ('b6b983a4', '3c64824d'),
    'gdn_verify_fp32_b200_16_4_16_128_v2': ('5769dc4a', '0f4f0299'),
    'kda_prefill_fp32_b200_3_4096_16_128_v2': ('eeb1b6f8', '6f5ddcb7'),
    'mxfp8_quantize_bf16_b200_2048_4096_v3': ('7a5ef7d7', 'e30e1d07'),
    'mxfp8_quantize_bf16_b200_512_14336_v1': ('7fe6cde5', '3dfec58c'),
    'nvfp4_quantize_bf16_b200_512_4096_v2': '3469d79d',
    'gdn_decode_fp32_b200_32_16_128_v2': '0ac5da6d',
    'gemma_add_rmsnorm_bf16_b200_1536_4096_v3': '07f78606',
    'silu_and_mul_bf16_b200_768_8192_v4': '185a20cf',
    'fp8_blockwise_gemm_e4m3_b200_4096_2048_2048_v2': '1365248c',
    'gemm_swiglu_bf16_b200_4096_1024_2048_v2': '58ac7425',
    'kda_decode_fp32_b200_32_16_128_v2': '66c183bd',
    'gqa_causal_prefill_bf16_b200_1024_32_8_128_v2': '24e92eb7',
    'gqa_prefill_d256_bf16_b200_1024_32_8_256_v2': '548f82eb',
    'gqa_window_attention_bf16_b200_8192_8_2_128_w256_v2': '4896c07e',
    'gemv_decode_bf16_b200_16_16384_4096_v2': 'e0c9b182',
    'grouped_gemm_bf16_b200_4_4096_2048_2048_v2': '485c03a5',
    'silu_and_mul_bf16_b200_512_14336_v1': '8f1724d4',
    'gemma_add_rmsnorm_bf16_b200_768_7168_v1': '487dcac0',
    'mxfp8_gemm_e4m3_b200_2048_4096_2048_v1': '7f5d5539',
    'nvfp4_gemm_e2m1_b200_2048_4096_4096_v1': '40161635',
    'paged_gqa_decode_bf16_b200_16_16_4_256_p64_v1': ('5a5f83b8', '0b19ff58'),
    'paged_gqa_decode_bf16_b200_64_32_8_128_p16_v1': 'de869b1e',
    'moe_routing_fp32_b200_32768_256_g8_4_k8_v1': ('64686356', '30fc749d'),
    'gqa_varlen_prefill_bf16_b200_7_2048_32_8_128_v1': '1122d619',
    'mla_decode_bf16_b200_16_128_512_64_p64_v1': ('714ca61e', 'fbcde046'),
    'top_k_top_p_fp32_b200_64_32000_v1': 'c364462b',
    'rope_kv_append_bf16_b200_32_8192_8_128_p64_v1': ('7ba894df', 'b1cba043', '0d35cf45'),
    'top_k_varlen_fp32_b200_64_65536_k2048_v1': ('f8cae3c4', '6ff3f9c1'),
    'causal_conv_silu_bf16_b200_32_16384_4096_w4_v1': 'a0049e85',
}
# Shown at their calibration time: the CPUs of the judge's host were saturated during most of their recorded requests,
# which slows PyTorch on these tasks, while the calibration ran on an unloaded host.
FROM_CALIBRATION = {'gdn_decode_fp32_b200_32_16_128_v2', 'gdn_verify_fp32_b200_16_4_16_128_v2',
                    'gdn_prefill_fp32_b200_3_4096_16_128_v2', 'kda_decode_fp32_b200_32_16_128_v2'}
# Directories that hold no reports and many files.
SKIPPED = {'.git', 'site-packages', 'node_modules', 'rootfs', 'sandboxes', 'commands', 'inference', 'trusted', 'gpu-runs',
           'runtime', 'venvs', 'opt', 'views'}


SOURCE = ('rl/baseline_times.py: median time of the Torch reference over all recorded judge requests, or over the '
          'calibration requests alone where baseline_from is calibration')


def files(roots):
    for root in roots:
        for directory, names, others in os.walk(root):
            names[:] = sorted(name for name in names if name not in SKIPPED)
            for name in sorted(others):
                if (name in ('episode.json', 'result.json') or (name.endswith('.tar.gz') and name.startswith('group-'))
                        or (name.startswith('evaluation-') and name.endswith('.json') and name.count('.') == 1)):
                    yield os.path.join(directory, name)


def reports(value):
    """Every report below value whose own request timed the baseline."""
    if isinstance(value, dict):
        if value.get('baseline_ms') and value.get('service_request_id'):
            if not {'evaluation_reused_from', 'start_graded_from'} & set(value):
                yield value
            return
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from reports(item)


def accepted(report):
    task = report.get('task_id')
    found, pinned = find_task_id(task), HARNESS_CALIBRATION['tasks'].get(task)
    if found is None or pinned is None:
        return False
    oracle = report.get('reference_sha256') or ''
    return (report.get('device_uuid') == DEVICE and report.get('compiler_version') in (COMPILER, *EARLIER_COMPILERS)
            and report.get('timer_id') == HARNESS_CALIBRATION['timer_id']
            and report.get('timing_backends') == pinned['timing_backends']
            and (oracle == pinned['reference_sha256'] or (task in EARLIER and oracle.startswith(EARLIER[task]))))


def read(path):
    """[(request, task_id, baseline_ms, whether a calibration sent it, compiler)] of one file; [] for one that is no JSON."""
    try:
        if path.endswith('.tar.gz'):
            with tarfile.open(path) as archive:
                member = next(m for m in archive if m.name.count('/') == 1 and m.name.endswith('/episode.json'))
                content = json.load(archive.extractfile(member))
        else:
            with open(path) as handle:
                content = json.load(handle)
    except (OSError, EOFError, ValueError, StopIteration, tarfile.TarError):
        return []
    return [((r['service_instance_id'], r['service_request_id']), r['task_id'], r['baseline_ms'], '/harness-timing/' in path,
             r['compiler_version'])
            for r in reports(content) if accepted(r)]


def summarize(rows):
    """{task_id: entry} of read()'s rows, each request counted once."""
    seen, tasks = {}, {}
    for request, task, ms, calibration, _ in rows:
        seen[request] = task, ms, calibration or seen.get(request, (None, None, False))[2]
    for task, ms, calibration in seen.values():
        tasks.setdefault(task, []).append((ms, calibration))
    out = {}
    for task, timed in sorted(tasks.items()):
        times, quiet = sorted(ms for ms, _ in timed), [ms for ms, calibration in timed if calibration]
        spread = {'p10_ms': times[len(times) // 10], 'p90_ms': times[(len(times) * 9 - 1) // 10],
                  'min_ms': times[0], 'max_ms': times[-1]}
        if task in FROM_CALIBRATION and not quiet:
            raise ValueError(f'{task} is shown at its calibration time, and no calibration request was found')
        shown, chosen = ('calibration', quiet) if task in FROM_CALIBRATION else ('all requests', times)
        out[task] = {'baseline_ms': rounded(median(chosen)), 'baseline_from': shown, 'requests': len(times),
                     **{key: rounded(value) for key, value in spread.items()},
                     'calibration_ms': rounded(median(quiet)) if quiet else None, 'calibration_requests': len(quiet)}
    return out


def compilers(rows, before=()):
    """The TIRx versions that rows, and the stored times kept beside them, were measured with."""
    return sorted({*before, *(compiler for *_, compiler in rows)})


def rounded(ms):
    return float(f'{ms:.5g}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path)
    parser.add_argument('roots', nargs='+')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for found in pool.map(read, files(args.roots), chunksize=8) for row in found]
    tasks = summarize(rows)
    args.output.write_text(json.dumps({
        'source': SOURCE,
        'derived_at': datetime.now(timezone.utc).strftime('%Y-%m-%d'), 'device_uuid': DEVICE,
        'compiler_versions': compilers(rows), 'timer_id': HARNESS_CALIBRATION['timer_id'], 'tasks': tasks}, indent=1) + '\n')
    for task, entry in tasks.items():
        print(task, json.dumps(entry))


if __name__ == '__main__':
    main()
