"""Diagnostic only: capture fixed batches to exclude host dispatch gaps."""
TIMER_ID = 'cuda-graph-batch-diagnostic-v2'

def samples_ms(function, args, *, number, repeat=5):
    import torch
    import tvm_ffi
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), tvm_ffi.use_torch_stream(stream):
        for _ in range(5):
            function(*args)
        stream.synchronize()
        output = torch.from_dlpack(args[-1])
        expected = output.clone()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(number):
                function(*args)
        # Verify actual captured execution reproduces the eager output.
        output.fill_(float('nan'))
        graph.replay()
        stream.synchronize()
        if not torch.equal(output, expected):
            raise RuntimeError('Captured execution disagrees with eager output')
        for _ in range(5):
            graph.replay()
        stream.synchronize()
        samples = []
        for _ in range(repeat):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            samples.append(begin.elapsed_time(end) / number)
    return samples
