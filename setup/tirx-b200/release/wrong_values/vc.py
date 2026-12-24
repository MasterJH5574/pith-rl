"""What the wrong kernels in vc_*.py share: values, not programs. Each kern(inputs, mistake) returns the buffers a kernel with that one mistake would write."""
import importlib, os, sys, warnings  # noqa: F401
warnings.filterwarnings('ignore')
import numpy as np  # noqa: E402
from oracle_common import BF16, to_bf16  # noqa: E402,F401
np.seterr(all='ignore')


def trunc_bf16(x):
    b = np.asarray(x, 'float32').view('uint32') & np.uint32(0xFFFF0000)
    return b.view('float32').astype(BF16)
