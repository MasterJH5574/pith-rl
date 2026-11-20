"""Independent attention oracle, semantic negatives, and four-buffer ABI tests."""
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
import ml_dtypes
import torch
from unittest.mock import patch

BASE=Path(__file__).resolve().parents[2]/'setup/tirx-b200'
def module(name):
    spec=importlib.util.spec_from_file_location(name,BASE/(name+'.py'))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result
ref=module('attention_reference')
contract=module('exploration_contract')
factory=module('factory_contract')

class AttentionTests(unittest.TestCase):
    def test_independent_oracles_agree_across_cases(self):
        i=torch.arange(ref.SIZE)[:,None];j=torch.arange(ref.SIZE)[None,:]
        mask=(j<=i)&(j>=i-ref.WINDOW+1)
        for name,*raw in ref.cases(123):
            inputs=[a.astype(ml_dtypes.bfloat16) for a in raw]
            q,k,v=[torch.from_numpy(a.astype('float32')) for a in inputs]
            actual=(torch.softmax((q@k.T/8).masked_fill(~mask,-float('inf')),dim=-1)@v).bfloat16().float().numpy()
            with self.subTest(case=name):self.assertTrue(ref.assess(actual,ref.reference(*inputs))['ok'])

    def test_window_boundaries_and_wrong_masks(self):
        q=np.zeros((128,64),dtype='float32')
        v=np.broadcast_to(np.arange(128,dtype='float32')[:,None],(128,64)).copy()
        expected=ref.reference(q,q,v)
        self.assertEqual(expected[0,0],0)
        self.assertEqual(expected[16,0],8)
        self.assertEqual(expected[17,0],9)
        self.assertEqual(expected[-1,0],119)
        full_causal=np.broadcast_to((np.arange(128)/2)[:,None],(128,64))
        self.assertFalse(ref.assess(full_causal,expected)['ok'])
        wrong_window=np.broadcast_to(np.maximum(0,np.arange(128)-7.5)[:,None],(128,64))
        self.assertFalse(ref.assess(wrong_window,expected)['ok'])
        self.assertFalse(ref.assess(np.full((128,64),63.5),expected)['ok'])

    def test_missing_and_nonfinite_outputs_fail(self):
        expected=np.zeros((128,64),dtype='float32')
        for value in (float('nan'),float('inf')):
            actual=expected.copy();actual[100,5]=value
            self.assertFalse(ref.assess(actual,expected)['ok'])

    def test_attention_contract_accepts_four_buffers_and_rejects_input_write(self):
        source='''from tvm_tirx.script import tirx as T
@T.function
def attention(Q:T.Tensor((128,64),"bfloat16"),K:T.Tensor((128,64),"bfloat16"),V:T.Tensor((128,64),"bfloat16"),O:T.Tensor((128,64),"bfloat16")):
    O[0,0]=T.bfloat16(0)
'''
        with patch.dict(sys.modules,{'exploration_contract':contract}):
            factory.validate(source,entry='attention',parameters=('Q','K','V','O'))
            with self.assertRaises(ValueError):factory.validate(source)
            with self.assertRaises(ValueError):
                factory.validate(source.replace('O[0,0]=','Q[0,0]='),entry='attention',parameters=('Q','K','V','O'))

if __name__=='__main__':unittest.main()
