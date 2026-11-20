"""Join immutable tool milestones to provider-reported usage and seal summaries."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


def timestamp(value):
    return datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()


def jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def embedded_reports(text):
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char != '{':
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except ValueError:
            continue
        if isinstance(obj,dict) and 'source_sha256' in obj and 'tool' in obj:
            yield obj


def analyze(root):
    ledger = json.loads((root/'api/ledger.json').read_text())
    rows = []
    runs = root/'runs' if (root/'runs').exists() else root
    for run in sorted(p.parent for p in runs.glob('*/run-config.json')):
        if not (run/'launcher-result.json').exists():
            continue
        config = json.loads((run/'run-config.json').read_text())
        events = jsonl(run/'bridge/bridge-events.jsonl')
        started = timestamp(config['started_at'])
        totals = dict(input_tokens=0,output_tokens=0,reasoning_tokens=0,cached_input_tokens=0)
        usage = []
        if config['model'] == 'deepseek-flash':
            for entry in ledger:
                if entry['run'] != run.name or not entry.get('usage'):
                    continue
                u = entry['usage']
                totals['input_tokens'] += u['input_tokens']
                totals['output_tokens'] += u['output_tokens']
                totals['reasoning_tokens'] += u.get('output_tokens_details',{}).get('reasoning_tokens',0)
                totals['cached_input_tokens'] += u.get('input_tokens_details',{}).get('cached_tokens',0)
                usage.append({'timestamp':entry['finished_at'],'response_id':entry['response_id'],
                              'cumulative':dict(totals),'input_this_request':u['input_tokens']})
        else:
            seen = set()
            for event in jsonl(run/'raw-session.jsonl'):
                if event['type'] != 'token_usage_record':
                    continue
                p = event['payload']
                assert p['response_id'] not in seen
                seen.add(p['response_id'])
                u = p['usage']
                totals['input_tokens'] += u.get('input_tokens',0)
                totals['output_tokens'] += u.get('output_tokens',0)
                totals['reasoning_tokens'] += u.get('reasoning_output_tokens',0)
                totals['cached_input_tokens'] += u.get('cached_input_tokens',0)
                usage.append({'timestamp':event['timestamp'],'response_id':p['response_id'],
                              'cumulative':dict(totals),'input_this_request':u.get('input_tokens',0)})

        def cost(event):
            before = [u for u in usage if timestamp(u['timestamp']) <= timestamp(event['timestamp'])]
            u = before[-1] if before else None
            return {'elapsed_seconds':round(timestamp(event['timestamp'])-started,3),
                    'generated_tokens':u['cumulative']['output_tokens'] if u else None,
                    'reasoning_tokens_subset':u['cumulative']['reasoning_tokens'] if u else None,
                    'processed_input_tokens':u['cumulative']['input_tokens'] if u else None,
                    'usage_response_id':u['response_id'] if u else None}

        stages = {}
        calls = []
        reports = []
        attempted = set()
        truncations = 0
        for event in events:
            if event['kind'] == 'source_written':
                path = run/'bridge/drafts'/(event['sha256']+'.py')
                assert hashlib.sha256(path.read_bytes()).hexdigest() == event['sha256']
                stages.setdefault('source_written', {'call':event['index'],'sha256':event['sha256'],**cost(event)})
            elif event['kind'] == 'tool_start':
                calls.append({'call':event['index'],'name':event['name'],'arguments':event['arguments'],**cost(event)})
                command = event['arguments'].get('command','')
                for mode in ('dump','synccheck','racecheck','numsim'):
                    if 'harness_check.py '+mode in command:
                        attempted.add(mode)
            elif event['kind'] == 'delivered':
                if 'Tool observation truncated' in json.dumps(event['result']):
                    truncations += 1
            elif event['kind'] == 'tool_end':
                obs = event['observation']
                for report in embedded_reports(obs.get('output','')):
                    mode = report['tool']
                    value = report.get('report',{})
                    reports.append({'call':event['index'],'tool':mode,'sha256':report['source_sha256'],
                                    'report':value,'error':report.get('error'),**cost(event)})
                    stage = None
                    if mode == 'dump' and value.get('ok') and value.get('has_tcgen05_mma'):
                        stage = 'compiled'
                    elif mode in ('synccheck','racecheck') and value.get('verdict') == 'clean':
                        stage = mode+'_clean'
                    elif mode == 'numsim' and value.get('ok'):
                        stage = 'numsim_pass'
                    if stage:
                        stages.setdefault(stage, {'call':event['index'],'sha256':report['source_sha256'],**cost(event)})
                if event['name'] in ('evaluate','submit'):
                    reports.append({'call':event['index'],'tool':event['name'],'report':obs.get('report'),**cost(event)})
            elif event['kind'] == 'correct':
                stages.setdefault('correct', {'call':event['index'],'sha256':event['sha256'],**cost(event)})
        recheck_path = run/'bridge/recheck.json'
        recheck = json.loads(recheck_path.read_text()) if recheck_path.exists() else {}
        success = bool(recheck.get('correct') and recheck.get('eligible'))
        if success:
            first = json.loads((run/'bridge/first-correct.json').read_text())
            digest = hashlib.sha256((run/'bridge/kernel.py').read_bytes()).hexdigest()
            assert first['sha256'] == recheck['sha256'] == digest
            assert first['service_request_id'] != recheck['service_request_id']
            assert len(first['correctness_cases']) == len(recheck['correctness_cases']) == 9
            assert all(first['cpu_checks'][mode]['report']['verdict']=='clean' for mode in ('synccheck','racecheck'))
        result = json.loads((run/'launcher-result.json').read_text())
        row = {'run':run.name,'model':config['model'],'controller':config['controller'],'success':success,
               'stages':stages,'usage':totals,'api_requests':len(usage),
               'max_request_input_tokens':max((u['input_this_request'] for u in usage),default=None),
               'task_tool_calls':max((c['call'] for c in calls),default=0),
               'checker_tools_attempted':sorted(attempted),'truncated_observations':truncations,
               'launcher':result,'num_drafts':len(list((run/'bridge/drafts').glob('*.py'))),
               'peak_all_input_uncached_cost_upper_usd':sum(e['charged_upper_usd'] for e in ledger if e['run']==run.name)
                    if config['model']=='deepseek-flash' else None}
        (run/'analysis.json').write_text(json.dumps(dict(row,calls=calls,reports=reports,usage_timeline=usage),indent=2))
        rows.append(row)
    summary = {'runs':rows,'api_cost_upper_usd':sum(e['charged_upper_usd'] for e in ledger),
               'all_api_requests':len(ledger),'unknown_cost_requests':[e['index'] for e in ledger if not e.get('usage')]}
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    analyze(parser.parse_args().root)
