"""Stage accounting for capability diagnosis; it does not change outcome rewards."""
import json

from .start_grade import MARKER


def summarize(sample):
    metadata = sample.metadata
    stages = {}
    tool_counts = {}
    checker_counts = {'synccheck': 0, 'racecheck': 0, 'dump': 0, 'numsim': 0}
    for digest, draft in metadata.get('tirx_drafts', {}).items():
        stages.setdefault('source_written', {'sha256': digest,
            **{k: v for k, v in draft.items() if k != 'source'}, 'evidence': 'controller artifact snapshot'})
    # Every tool call: a turn's further calls (parallel_tool_calls) count like its first.
    calls = [call for event in metadata.get('tirx_events', [])
             for call in (event, *({**c, 'costs': event.get('costs', {})} for c in event.get('parallel_calls', [])))]
    for event in calls:
        action = event.get('action', {})
        name = action.get('name')
        tool_counts[name] = tool_counts.get(name, 0) + 1
        command = action.get('arguments', {}).get('command', '')
        if any(word in command for word in ('tirx-docs', 'tirx_kernels', 'site-packages')):
            stages.setdefault('reference_lookup', {**event['costs'], 'command': command,
                                                   'evidence': 'issued lookup; does not establish comprehension'})
        if 'harness_check.py' in command:
            for mode in checker_counts:
                if mode in command:
                    checker_counts[mode] += 1
        observation = event.get('observation', {})
        observation = observation.get('tool_result', observation)
        # Native tools' full reports remain separately archived. These are
        # model-side diagnostics, distinct from the independent evaluator below.
        output = observation.get('output', '')
        decoder = json.JSONDecoder()
        for offset, char in enumerate(output):
            if char != '{':
                continue
            try:
                report, _ = decoder.raw_decode(output[offset:])
            except ValueError:
                continue
            if not isinstance(report, dict) or 'source_sha256' not in report:
                continue
            mode, result = report.get('tool'), report.get('report', {})
            if mode == 'dump' and result.get('ok') is True:
                stages.setdefault('model_compile_diagnostic', {**event['costs'],
                    'sha256': report['source_sha256'], 'evidence': 'model tool report; corroborate against evaluator'})
            if mode in ('synccheck', 'racecheck') and result.get('verdict') == 'clean':
                stages.setdefault('model_' + mode + '_clean', {**event['costs'], 'sha256': report['source_sha256']})
            if mode == 'numsim' and result.get('ok') is True:
                stages.setdefault('model_numsim_pass', {**event['costs'], 'sha256': report['source_sha256']})
    for candidate in metadata.get('tirx_candidates', []):
        report = candidate['report']
        evidence = {'sha256': candidate['sha256'], **candidate.get('costs', {}),
                    'candidate_id': candidate['id'], 'evidence': 'independent evaluator'}
        if report.get(MARKER):  # the unchanged start kernel: this episode ran nothing for it
            evidence['evidence'] = "independent evaluator's grade from before the episode"
        stages.setdefault('evaluation_requested', evidence)
        if report.get('service_request_id') and not report.get(MARKER):
            stages.setdefault('gpu_worker_reached', evidence)
        if report.get('correct') or report.get('failure_kind') in ('instruction_contract', 'correctness'):
            stages.setdefault('compiled', evidence)
        if report.get('correct') or report.get('failure_kind') == 'correctness':
            stages.setdefault('gpu_numerical_evaluation', evidence)
        if report.get('correct'):
            stages.setdefault('correct', evidence)
    diagnostic = stages.get('model_compile_diagnostic')
    compiled = stages.get('compiled')
    if diagnostic and compiled and diagnostic['sha256'] == compiled['sha256']:
        stages['compiled'] = {**diagnostic, 'candidate_id': compiled['candidate_id'],
                              'evidence': 'earlier PTX dump; identical source independently compiled by GPU judge'}
    return {'stages': stages, 'native_tool_calls': tool_counts,
            'issued_harness_commands': checker_counts, 'token_costs': metadata.get('tirx_token_costs'),
            'generation_chunks': len(metadata.get('tirx_generations', [])),
            'length_continuations': sum(g['finish_reason'] == 'length' for g in metadata.get('tirx_generations', [])),
            'termination': metadata.get('tirx_termination'), 'reward': sample.reward}
