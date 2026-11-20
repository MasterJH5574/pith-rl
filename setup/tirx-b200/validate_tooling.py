"""Manual experiment preflight: editing, native formats, grammar and continuations.

Requires the recorded inference environment and cached tokenizers; intentionally
not a repository CI job. No model weights, GPU, or shell commands are executed.
"""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import xgrammar as xgr
from transformers import AutoTokenizer
from examples.tirx_agent.core import parse_action
from examples.tirx_agent.inference import TOOLS
from examples.tirx_agent.tool_grammar import ArgumentGrammar

spec = importlib.util.spec_from_file_location('workspace_patch', Path(__file__).with_name('apply_patch.py'))
patch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patch)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    patch.apply_patch('*** Begin Patch\n*** Add File: a.py\n+x = 1\n+x = 1\n*** End Patch',root)
    original=(root/'a.py').read_bytes()
    for bad in [
        '*** Begin Patch\n*** Update File: a.py\n@@\n-x = 1\n+x = 2\n*** End Patch',
        '*** Begin Patch\n*** Add File: other.py\n+ok\n*** Update File: a.py\n@@\n-missing\n+replacement\n*** End Patch',
        '*** Begin Patch\n*** Add File: ../escape.py\n+bad\n*** End Patch',
    ]:
        try: patch.apply_patch(bad,root)
        except ValueError: pass
        else: raise AssertionError('Invalid edit accepted')
        assert (root/'a.py').read_bytes()==original and not (root/'other.py').exists()
    patch.apply_patch('*** Begin Patch\n*** Update File: a.py\n@@\n x = 1\n-x = 1\n+x = 2\n*** End Patch',root)
    assert (root/'a.py').read_text()=='x = 1\nx = 2\n'

gpt = '/raid/catalyst/models/models--openai--gpt-oss-120b/snapshots/b5c939de8f754692c1647ca79fbf85e8c1e70f8a'
tokenizer = AutoTokenizer.from_pretrained(gpt, local_files_only=True)
grammar = ArgumentGrammar(tokenizer, 201088, TOOLS)
command = "cat > /workspace/probe.py <<'PY'\ns = 'quotes: \\\" \\\\'\nprint(s)\nPY\n"
good = '<|channel|>analysis<|message|>Inspect and edit. ] not JSON here.<|end|><|start|>assistant to=functions.run_command<|channel|>commentary<|message|>'+json.dumps({'command':command})+'<|call|>'
bad = good.replace('}<|call|>', ']}<|call|>')
assert parse_action(good)==('run_command',{'command':command})
assert xgr.GrammarMatcher(grammar.compiled).accept_string(good)
assert not xgr.GrammarMatcher(grammar.compiled).accept_string(bad)
ids=tokenizer.encode(good,add_special_tokens=False)
# Replay token masks across a simulated length continuation and compare to a
# fresh matcher consuming the full prefix. Sampled-token probabilities include
# grammar masking and are normalized only over allowed tokens.
processor=grammar.processor(2)
prefix=[1,2]
split=len(ids)//2
for n,tid in enumerate(ids):
    scores=torch.zeros((1,201088))
    masked=processor(torch.tensor([prefix]),scores)
    assert torch.isfinite(masked[0,tid]), (n,tokenizer.decode([tid]))
    logp=masked.log_softmax(-1)[0,tid]
    assert torch.isfinite(logp)
    expected=-torch.tensor(float(torch.isfinite(masked).sum())).log()
    assert torch.allclose(logp,expected)
    prefix.append(tid)
    if n==split:
        resumed=processor(torch.tensor([prefix]),torch.zeros((1,201088)))
        fresh=grammar.processor(2)(torch.tensor([prefix]),torch.zeros((1,201088)))
        assert torch.equal(resumed,fresh)
blocked=False
matcher=xgr.GrammarMatcher(grammar.compiled)
for tid in tokenizer.encode(bad,add_special_tokens=False):
    if not matcher.accept_token(tid): blocked=True; break
assert blocked
for record in sorted(Path('/tmp/ruihangl-b200/exploration/runs/reuse-adaptation50-fixed/inference').glob('generation-*.json')):
    raw=json.loads(record.read_text())['raw_text']
    # Only complete single-chunk actions are eligible for this replay check.
    try: parse_action(raw)
    except (ValueError, TypeError): continue
    assert xgr.GrammarMatcher(grammar.compiled).accept_string(raw), record.name
for name,revision in [('Qwen3-Coder-30B-A3B-Instruct','b2cff646eb4bb1d68355c01b18ae02e7cf42d120'),('Qwen3-Coder-Next','a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb')]:
    t=AutoTokenizer.from_pretrained(f'/raid/catalyst/models/models--Qwen--{name}/snapshots/{revision}',local_files_only=True)
    rendered=t.apply_chat_template([{'role':'user','content':'probe'},{'role':'assistant','tool_calls':[{'type':'function','function':{'name':'run_command','arguments':{'command':command}}}]}],tools=TOOLS,tokenize=False)
    assistant=rendered.rsplit('<|im_start|>assistant',1)[1]
    call=assistant[assistant.index('<tool_call>'):assistant.index('</tool_call>')+len('</tool_call>')]
    assert parse_action(call)==('run_command',{'command':command})
    decoded=t.decode(t.encode(call+'<|im_end|>',add_special_tokens=False),skip_special_tokens=True)
    assert parse_action(decoded)==('run_command',{'command':command})
print(json.dumps({'passed':True,'grammar_sha256':grammar.sha256,'checks':['patch ambiguity and all-or-nothing validation','workspace boundary','multiline native tool round trips','valid reasoning outside grammar','malformed closing bracket blocked','token-level masks and finite normalized logps','matcher preserved across generation chunks']}))
