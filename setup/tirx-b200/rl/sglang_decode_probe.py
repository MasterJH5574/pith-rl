"""Sample from saved real prefixes without radix reuse, then score those actions."""
import hashlib
import json
import math
import os
from pathlib import Path

from examples.tirx_agent.generate import policy_versions
from sglang_context_replay import replay_contexts


def probe_decode(source, output, checkpoint, request):
    source, output = Path(source), Path(output)
    points = json.loads(source.read_text())
    if points['checkpoint'] != checkpoint or not points['points']:
        raise ValueError('Require real prefixes from the identical frozen checkpoint')
    manifest = {'checkpoint': checkpoint, 'purpose': 'diagnostic only; ungraded, never train',
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'generated_tokens': 0, 'contexts': [], 'coverage_complete': False,
        'deterministic_inference': os.environ.get('TIRX_DETERMINISTIC_INFERENCE') == '1',
        'disable_radix_cache': True,
        'scope': 'Fresh sampled continuations without radix reuse; no tools executed'}
    path = output / 'decode-contexts.json'
    try:
        for index, point in enumerate(points['points']):
            prefix, budget = point['prefix'], point['max_new_tokens']
            if not prefix or any(type(t) is not int for t in prefix) or not 1 <= budget <= 2048:
                raise ValueError('Invalid exact-prefix IDs or diagnostic token budget')
            payload = {'input_ids': prefix, 'return_logprob': True,
                'sampling_params': {'temperature': 1., 'top_p': 1., 'top_k': -1,
                    'max_new_tokens': budget, 'sampling_seed': point['sampling_seed']}}
            record = {'request': payload}
            raw = output / f'decode-point-{index}.json'
            raw.write_text(json.dumps(record))
            response = request('/generate', payload)
            record['response'] = response
            raw.write_text(json.dumps(record))
            meta = response['meta_info']
            pairs = meta['output_token_logprobs']
            if policy_versions(meta) != {'frozen-checkpoint-smoke'}:
                raise ValueError('Unexpected decode-probe policy version')
            if (not pairs or len(pairs) != meta['completion_tokens'] or
                    [p[1] for p in pairs] != response['output_ids'] or
                    any(not math.isfinite(p[0]) or type(p[1]) is not int for p in pairs)):
                raise ValueError('Invalid or misaligned sampled actions')
            n = len(pairs)
            manifest['contexts'].append({'kind': 'fresh_decode_diagnostic',
                'tokens': prefix + [p[1] for p in pairs], 'response_length': n,
                'loss_mask': [1] * n, 'rollout_log_probs': [p[0] for p in pairs],
                'weight_versions': ['frozen-checkpoint-smoke'] * n})
            manifest['generated_tokens'] += n
            path.write_text(json.dumps(manifest) + '\n')
        return replay_contexts(path, output, checkpoint, request, allow_incomplete=True)
    finally:
        path.write_text(json.dumps(manifest) + '\n')
