"""Audit exact model samples and expose observable harness use, including failures."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def audit(directory):
    directory = Path(directory)
    sample = json.loads((directory / 'sample.json').read_text())
    result = json.loads((directory / 'result.json').read_text())
    tokens, masks, logps = sample['tokens'], sample['loss_mask'], sample['rollout_log_probs']
    prompt_len = len(tokens) - sample['response_length']
    assert len(masks) == len(logps) == sample['response_length']
    previous_end, count = prompt_len, 0
    previous_raw = None
    previous_reason = None
    length_continuations_checked = 0
    native_continuations_checked = 0
    records = sorted((directory / 'inference').glob('generation-*.json'))
    from transformers import AutoTokenizer
    settings = json.loads((directory / 'inference/settings.json').read_text())
    tokenizer = AutoTokenizer.from_pretrained(settings['model'], revision=settings['revision'], local_files_only=True)
    for path in records:
        record = json.loads(path.read_text())
        prefix = record['input_ids']
        pairs = record['output']['meta_info']['output_token_logprobs']
        assert prefix == tokens[:len(prefix)] and len(prefix) >= previous_end
        if previous_reason == 'length':
            assert len(prefix) == previous_end, 'A generation continuation inserted or removed context'
            length_continuations_checked += 1
        if previous_raw is not None and previous_raw.endswith('<|observation|>'):
            continuation = tokenizer.decode(prefix[previous_end:], skip_special_tokens=False)
            # GLM already sampled the observation role as its stop token. A
            # second role delimiter corrupts the native message boundary even
            # if sampled-token/mask bookkeeping is otherwise internally exact.
            assert continuation.startswith('<tool_response>'), 'Duplicated or missing GLM observation boundary'
            frame = json.loads((directory / 'native-template-check.json').read_text())['suffix']
            expected_generation_prompt = frame.rsplit('</tool_response>', 1)[-1]
            assert continuation.endswith(expected_generation_prompt)
            native_continuations_checked += 1
        assert all(m == 0 and lp == 0 for m, lp in zip(
            masks[previous_end-prompt_len:len(prefix)-prompt_len], logps[previous_end-prompt_len:len(prefix)-prompt_len]))
        for j, (lp, token, _) in enumerate(pairs):
            offset = len(prefix) + j
            assert tokens[offset] == token and masks[offset-prompt_len] == 1
            assert logps[offset-prompt_len] == lp and math.isfinite(lp)
        assert record['raw_text'] == tokenizer.decode([p[1] for p in pairs], skip_special_tokens=False)
        count += len(pairs)
        previous_end = len(prefix) + len(pairs)
        previous_raw = record['raw_text']
        previous_reason = record['output']['meta_info']['finish_reason']['type']
    assert sum(masks) == count
    assert all(lp == 0 for m, lp in zip(masks, logps) if m == 0)
    actions = sample['metadata']['tirx_trace']
    model_commands = [a['arguments']['command'] for a in actions if a['name'] == 'run_command']
    commands = [p.read_text() for p in sorted((directory / 'commands').glob('*.sh'))]
    assert not model_commands or commands[-len(model_commands):] == model_commands
    findings = []
    for index, turn_event in enumerate(sample['metadata']['tirx_events'], 1):
        from examples.tirx_agent.core import parse_action
        # A turn's further calls (parallel_tool_calls) count like its first.
        for event in [turn_event, *turn_event.get('parallel_calls', [])]:
            try:
                if 'action' in event:
                    name, args = event['action']['name'], event['action']['arguments']
                else:
                    name, args = parse_action(event['assistant_text'])
            except ValueError:
                continue
            if name == 'run_command':
                command = args['command']
                matches = re.finditer(r'python(?:3)?\s+/opt/harness_check.py\s+(synccheck|racecheck|dump|numsim)\b', command)
                for match in matches:
                    findings.append({'turn': index, 'tool': match.group(1), 'command': command,
                                     'observation': event.get('observation')})
    best = sample['metadata'].get('tirx_best')
    if result.get('success'):
        source = (directory / 'kernel.py').read_bytes()
        sha = hashlib.sha256(source).hexdigest()
        assert best and sha == best['sha256'] == result['report']['sha256']
        eligible = [c for c in sample['metadata']['tirx_candidates'] if c['report']['correct'] and c['report']['eligible']]
        assert best['sha256'] == min(eligible, key=lambda c: c['report']['latency_ms'])['sha256']
        assert result['report']['service_request_id'] != best['report']['service_request_id']
    summary = {'verified': True, 'success': result['success'],
               'native_continuations_checked': native_continuations_checked,
               'termination': sample['metadata'].get('tirx_termination'),
               'turns': len(sample['metadata']['tirx_events']), 'generation_chunks': len(records),
               'length_continuations_checked': length_continuations_checked, 'sampled_tokens': count,
               'masked_context_tokens': len(masks) - count,
               'knowledge_commands': [c for c in model_commands if '/opt/tirx-docs/' in c
                                      or '/site-packages/tirx_kernels/' in c or '/site-packages/tvm/' in c],
               'model_checker_invocations': findings,
               'evaluated_candidates': [{'id': c['id'], 'sha256': c['sha256'], 'correct': c['report']['correct'],
                   'failure_kind': c['report'].get('failure_kind')} for c in sample['metadata']['tirx_candidates']],
               'qualification': 'Command records show observable use; understanding and successful error repair require reading the trace.'}
    (directory / 'audit.json').write_text(json.dumps(summary, indent=2))
    return {k: v for k, v in summary.items() if k not in {'knowledge_commands', 'model_checker_invocations'}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory')
    print(json.dumps(audit(parser.parse_args().directory), indent=2))
