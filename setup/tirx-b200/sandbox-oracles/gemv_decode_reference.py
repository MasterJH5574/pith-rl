from gemm_mlp_reference import assess, reference
from oracle_common import bf16_nan
from gemm_mlp_reference import _case
import numpy as np
M, N, K = (16, 16384, 4096)
BUFFERS = (('A', (M, K), 'bfloat16', 'input'), ('B', (N, K), 'bfloat16', 'input'), ('C', (M, N), 'bfloat16', 'output'))

def initial_outputs(inputs, expected):
    return {'C': bf16_nan((M, N))}

def numsim_case():
    seed = 0
    rng = np.random.default_rng(seed)
    rng.bit_generator.state = {'bit_generator': 'PCG64', 'state': {'state': 65621488180773112983461705708979800576, 'inc': 87136372517582989555478159403783844777}, 'has_uint32': 0, 'uinteger': 0}
    i = 1
    scale = 1.0
    return ('random_1', _case(rng.normal(size=(16, 4096)) * scale, rng.normal(size=(16384, 4096)) * scale))
