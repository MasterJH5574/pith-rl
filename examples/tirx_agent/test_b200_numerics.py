"""Adversarial numerical oracle check independent of compiler/source rejection."""
import unittest
import numpy as np
import ml_dtypes

class NumericalTests(unittest.TestCase):
 def test_cancellation_rejects_bf16_accumulation(self):
  # Exactly representable BF16 inputs: a long sum between two cancelling large terms.
  a=np.ones((128,128),dtype=ml_dtypes.bfloat16)
  b=np.empty((128,128),dtype=ml_dtypes.bfloat16)
  b[:,0]=256;b[:,-1]=-256;b[:,1:-1]=np.linspace(-0.5,0.5,128,dtype=np.float32)[:,None]
  af,bf=a.astype(np.float32),b.astype(np.float32)
  expected=af@bf.T
  accumulator=np.zeros((128,128),dtype=ml_dtypes.bfloat16)
  for k in range(128):
   accumulator=(accumulator.astype(np.float32)+af[:,k,None]*bf[None,:,k]).astype(ml_dtypes.bfloat16)
  rounded=expected.astype(ml_dtypes.bfloat16).astype(np.float32)
  bits=np.abs(rounded).astype(ml_dtypes.bfloat16).view(np.uint16)
  spacing=(bits+np.uint16(1)).view(ml_dtypes.bfloat16).astype(np.float32)-np.abs(rounded)
  gamma=128*2**-24/(1-128*2**-24)
  tolerance=spacing/2+2*gamma*(np.abs(af)@np.abs(bf).T)+1e-7
  self.assertTrue(np.all(np.abs(rounded-expected)<=tolerance))
  self.assertGreater(np.count_nonzero(np.abs(accumulator.astype(np.float32)-expected)>tolerance),0)

if __name__=='__main__':unittest.main()
