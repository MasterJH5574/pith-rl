import numpy as np

def parameter_names(oracle):
    return tuple((name for name, *_ in oracle.BUFFERS))

def initial_state(oracle, inputs, expected):
    state = {**inputs, **oracle.initial_outputs(inputs, expected)}
    for name, shape, dtype, role in oracle.BUFFERS:
        array = state.get(name)
        if array is None or tuple(array.shape) != tuple(shape) or str(array.dtype) != dtype:
            raise RuntimeError(f'Trusted case is missing or malformed for buffer {name}')
    if set(state) != set(parameter_names(oracle)):
        raise RuntimeError('Trusted case has buffers outside BUFFERS')
    return {name: np.ascontiguousarray(state[name]) for name in parameter_names(oracle)}
