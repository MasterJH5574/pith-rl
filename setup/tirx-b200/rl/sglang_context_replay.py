"""Compare SGLang's full-context prefill with its recorded sampled actions."""
import hashlib
import json
import math
from pathlib import Path

from examples.tirx_agent.generate import policy_versions


def replay_contexts(source, output, checkpoint, request, *, allow_incomplete=False):
    source, output = Path(source), Path(output)
    manifest = json.loads(source.read_text())
    coverage_complete = manifest.get('status') == 'passed'
    if manifest['checkpoint'] != checkpoint or (not coverage_complete and not allow_incomplete):
        raise ValueError('Require a validated capture from the identical checkpoint')
    if not coverage_complete and (manifest.get('purpose') != 'diagnostic only; ungraded, never train'
            or sum(sum(c['loss_mask']) for c in manifest['contexts']) != manifest.get('generated_tokens')):
        raise ValueError('Incomplete capture must retain exact diagnostic action accounting')
    report = {'status': 'running', 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'checkpoint': checkpoint, 'contexts': [], 'coverage_complete': coverage_complete,
        'purpose': 'SGLang prefill versus recorded decode probabilities; no training'}
    try:
        for index, context in enumerate(manifest['contexts']):
            tokens = context['tokens']
            payload = {'input_ids': tokens, 'return_logprob': True, 'logprob_start_len': 0,
                'sampling_params': {'temperature': 1., 'top_p': 1., 'top_k': -1, 'max_new_tokens': 1}}
            path = output / f'prefill-context-{index}.json'
            record = {'request': payload}
            path.write_text(json.dumps(record))
            response = request('/generate', payload)
            record['response'] = response
            path.write_text(json.dumps(record))
            meta = response['meta_info']
            if policy_versions(meta) != {'frozen-checkpoint-smoke'}:
                raise ValueError('Unexpected SGLang policy version')
            pairs = meta['input_token_logprobs']
            # Some runtimes omit the unscorable first prompt token. Establish
            # alignment by exact IDs, never by assuming a response offset.
            if len(pairs) == len(tokens) - 1 and [p[1] for p in pairs] == tokens[1:]:
                pairs = [[None, tokens[0], None], *pairs]
            if len(pairs) != len(tokens) or [p[1] for p in pairs] != tokens:
                raise ValueError('SGLang input-logprob token IDs do not align with the context')
            length = context['response_length']
            values = [p[0] for p in pairs[-length:]]
            ratios = []
            for value, original, mask in zip(values, context['rollout_log_probs'], context['loss_mask'], strict=True):
                if mask not in (0, 1):
                    raise ValueError('Invalid action mask')
                if mask:
                    if value is None or not math.isfinite(value) or not math.isfinite(original):
                        raise ValueError('Nonfinite action probability')
                    difference = value - original
                    ratios.append(math.exp(difference) if difference < 709 else float('inf'))
            if not ratios:
                raise ValueError('Empty action context')
            item = {'kind': context['kind'], 'action_tokens': len(ratios),
                'ratio_min': min(ratios), 'ratio_max': max(ratios),
                'outside_0_8_to_1_2': sum(not math.isfinite(r) or r < .8 or r > 1.2 for r in ratios)}
            record.update(input_logprobs=values, action_ratios=ratios, **item)
            path.write_text(json.dumps(record))
            report['contexts'].append(item)
            (output / 'prefill-result.json').write_text(json.dumps(report, indent=2))
        if any(c['outside_0_8_to_1_2'] for c in report['contexts']):
            raise ValueError('SGLang prefill/decode mismatch; retained per-token evidence')
        report['status'] = 'passed' if coverage_complete else 'diagnostic_passed'
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        (output / 'prefill-result.json').write_text(json.dumps(report, indent=2))
    return report
