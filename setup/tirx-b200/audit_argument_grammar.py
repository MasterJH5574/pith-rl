"""Replay recorded sampled IDs through the exact archived argument grammar."""
import argparse
import hashlib
import json
from pathlib import Path
from transformers import AutoConfig, AutoTokenizer
import xgrammar as xgr

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('run',type=Path)
options=parser.parse_args()
directory=options.run/'inference'
settings=json.loads((directory/'settings.json').read_text())
structure=json.loads((directory/'argument-grammar.json').read_text())
digest=hashlib.sha256(json.dumps(structure,sort_keys=True).encode()).hexdigest()
assert digest==settings['argument_constraints']['sha256']
tokenizer=AutoTokenizer.from_pretrained(settings['model'],local_files_only=True)
config=AutoConfig.from_pretrained(settings['model'],local_files_only=True)
info=xgr.TokenizerInfo.from_huggingface(tokenizer,vocab_size=config.vocab_size)
compiled=xgr.GrammarCompiler(info).compile_structural_tag(json.dumps(structure))
matcher=None
tokens=0
turns=0
continuations=0
for path in sorted(directory.glob('generation-*.json')):
    record=json.loads(path.read_text())
    assert record['argument_grammar_sha256']==digest
    if matcher is None:
        matcher=xgr.GrammarMatcher(compiled)
        turns+=1
    else:continuations+=1
    for _,token,_ in record['output']['meta_info']['output_token_logprobs']:
        assert matcher.accept_token(token),(path.name,tokens,token)
        tokens+=1
    if record['output']['meta_info']['finish_reason']['type']!='length':matcher=None
report={'verified':True,'grammar_sha256':digest,'sampled_tokens_accepted':tokens,
        'model_turns':turns,'length_continuations':continuations,
        'scope':'Direct replay of original sampled IDs; no text retokenization or correction. Does not recompute model logits.'}
(options.run/'grammar-audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
