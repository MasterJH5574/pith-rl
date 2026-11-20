"""Audit provider accounting, preserved Responses state, and secret-free traces."""
import argparse
import json
from pathlib import Path
from deepseek_proxy import load_key, usage_cost


def audit(root):
    ledger = json.loads((root/'api/ledger.json').read_text())
    grouped = {}
    statuses = {}
    context_max = {}
    unknown_cost = []
    for entry in ledger:
        if entry['state'] == 'unknown_cost_reserved':
            assert not entry.get('usage') and entry.get('error')
            assert entry['charged_upper_usd'] > 0
            unknown_cost.append(entry['index'])
            continue
        assert entry['state'] == 'usage_recorded', entry
        prefix = root/'api'/f"{entry['index']:04d}-{entry['run']}"
        request = json.loads(prefix.with_suffix('.request.json').read_text())
        response = json.loads(prefix.with_suffix('.response.json').read_text())
        assert response['usage'] == entry['usage']
        assert request['model'] == response['model'] == 'deepseek-flash'
        assert request['max_output_tokens'] <= 32768
        assert abs(entry['charged_upper_usd']-usage_cost(response['usage'])) < 1e-12
        u = response['usage']
        assert 0 <= u['input_tokens_details']['cached_tokens'] <= u['input_tokens']
        assert 0 <= u['output_tokens_details']['reasoning_tokens'] <= u['output_tokens']
        statuses[response['status']] = statuses.get(response['status'],0)+1
        context_max[entry['run']] = max(context_max.get(entry['run'],0),u['input_tokens']+u['output_tokens'])
        grouped.setdefault(entry['run'],[]).append((request,response))
    preserved = {}
    for name, pairs in grouped.items():
        if not name.startswith('deepseek-direct-'):
            continue
        count = 0
        for (previous_request, previous_response), (request, _) in zip(pairs,pairs[1:]):
            old = previous_request['input']
            assert request['input'][:len(old)] == old
            output = previous_response['output']
            assert request['input'][len(old):len(old)+len(output)] == output
            extra = request['input'][len(old)+len(output):]
            calls = [o['call_id'] for o in output if o['type']=='function_call']
            assert [o['call_id'] for o in extra] == calls
            assert all(o['type']=='function_call_output' for o in extra)
            count += sum(o['type']=='reasoning' for o in output)
        preserved[name] = {'transitions_checked':len(pairs)-1,'reasoning_items_preserved':count}
    # Never print matching text or the key. Scan all retained bytes before export.
    secret = load_key().encode()
    count = 0
    for path in root.rglob('*'):
        if path.is_file():
            assert secret not in path.read_bytes(), 'Credential found in retained file: '+str(path)
            count += 1
    cost_upper = sum(e['charged_upper_usd'] for e in ledger)
    plan_path = root/'study-plan.json'
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    cap = plan.get('api_cap_usd',plan.get('study_api_cap_usd',10))
    assert cost_upper <= cap
    result = {'api_requests_verified':len(ledger),'response_statuses':statuses,
              'unknown_cost_reserved_requests':unknown_cost,
              'provider_input_plus_output_max':context_max,'direct_history_preservation':preserved,
              'files_scanned_for_credential':count,'credential_matches':0,
              'usd_cap':cap,'peak_all_input_uncached_cost_upper_usd':cost_upper}
    (root/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    audit(parser.parse_args().root)
