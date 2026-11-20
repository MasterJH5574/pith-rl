"""Compare exact-prefix next-token scores at saved outliers; never a training gate."""
import hashlib
import json
import math
from pathlib import Path

from examples.tirx_agent.generate import policy_versions


def probe_prefixes(source, output, checkpoint, request):
    source, output = Path(source), Path(output)
    points = json.loads(source.read_text())
    if points['checkpoint'] != checkpoint or not points['points']:
        raise ValueError('Require saved diagnostic points from the identical checkpoint')
    report = {'status': 'running', 'purpose': 'Selected-prefix numerical diagnosis only; not a training gate',
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'points': []}
    try:
        for index, point in enumerate(points['points']):
            prefix, token = point['prefix'], point['token']
            if not prefix or any(type(t) is not int for t in prefix) or type(token) is not int:
                raise ValueError('Prefix and target must be exact token IDs')
            payload = {'input_ids': prefix, 'return_logprob': True, 'token_ids_logprob': [token],
                'sampling_params': {'temperature': 1., 'top_p': 1., 'top_k': -1, 'max_new_tokens': 1}}
            path = output / f'prefix-point-{index}.json'
            record = {'point': point, 'request': payload}
            path.write_text(json.dumps(record))
            response = request('/generate', payload)
            record['response'] = response
            path.write_text(json.dumps(record))
            meta = response['meta_info']
            if policy_versions(meta) != {'frozen-checkpoint-smoke'}:
                raise ValueError('Unexpected prefix-probe policy version')
            scores = meta['output_token_ids_logprobs']
            if len(scores) != 1 or len(scores[0]) != 1 or scores[0][0][1] != token:
                raise ValueError('Requested target-token probability did not align')
            value = scores[0][0][0]
            if not all(math.isfinite(x) for x in (value, point['recorded_logprob'], point['prefill_logprob'])):
                raise ValueError('Nonfinite prefix probability')
            item = {k: v for k, v in point.items() if k != 'prefix'}
            item.update(prefix_logprob=value,
                prefix_vs_recorded=math.exp(value-point['recorded_logprob']),
                prefix_vs_full_prefill=math.exp(value-point['prefill_logprob']))
            report['points'].append(item)
        report['status'] = 'diagnostic_complete'
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        (output / 'prefix-result.json').write_text(json.dumps(report, indent=2)+'\n')
    return report
