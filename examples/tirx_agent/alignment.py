"""Verify each logical attention context against the original local inference records."""
import json
import math

def verify_alignment(sample, directory):
    sample._validate_response_metadata_lengths()
    closed = sample.metadata.get('tirx_closed_segments', [])
    segments = [*closed, {'kind':'execution','tokens':sample.tokens,
                    'loss_mask':sample.loss_mask,'rollout_log_probs':sample.rollout_log_probs,
                    'response_length':sample.response_length}]
    records = [json.loads(p.read_text()) for p in sorted((directory / 'inference').glob('generation-*.json'))]
    n = generated = observations = 0
    for segment in segments:
        tokens,mask,lp=segment['tokens'],segment['loss_mask'],segment['rollout_log_probs']
        length=segment['response_length']; prompt=len(tokens)-length
        assert len(lp)==len(mask)==length and prompt>=0
        assert all(x in (0,1) for x in mask)
        assert all(p==0 for p,m in zip(lp,mask) if m==0)
        cursor=0
        while cursor<length:
            if not mask[cursor]:
                cursor+=1;observations+=1;continue
            rec=records[n];n+=1
            pairs=rec['output']['meta_info']['output_token_logprobs']
            assert rec['input_ids']==tokens[:prompt+cursor], 'Inference input mismatch'
            assert len(pairs)==rec['output']['meta_info']['completion_tokens'] and pairs
            for old,tid,_ in pairs:
                assert tokens[prompt+cursor]==tid and mask[cursor]==1 and lp[cursor]==old and math.isfinite(old)
                cursor+=1;generated+=1
    assert n==len(records),'Unaccounted inference calls'
    assert generated==sample.metadata.get('tirx_token_costs',{}).get('generated_tokens',generated)
    return {'verified':True,'inference_turns':n,'generated_tokens':generated,'observation_tokens':observations,
            'prompt_tokens':len(segments[0]['tokens'])-segments[0]['response_length'],
            'response_tokens':generated+observations,'multi_turn':n>=2 and observations>0,
            'logical_segments':len(segments),'inference_only':bool(closed)}
