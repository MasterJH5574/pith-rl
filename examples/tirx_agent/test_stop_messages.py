"""What the model's own checks say about a check that stopped, and about compile and trace errors whose own text names
neither the kernel line nor the fact behind them. Sources: the blockwise FP8 median-start episodes (run 5486805.252)."""
from .test_harness_messages import HarnessTool

class CompileCauseTests(HarnessTool):
    def cause(self, source, message):
        with self.tool() as tool:
            text = tool.explain(source, 'k', (), 'compile_error', RuntimeError(message), path='/w/kernel.py')
            return text.removesuffix(message)

    def test_an_unknown_data_type(self):
        message = 'Unrecognized PTX data type e8m0\n\nError in codegen: cuda'
        source = 'import x\ntxl.cuda.encode(  # out of memory\n    f(d), a_dtype="float8_e4m3fn",\n    sfa_dtype="e8m0", sfb_dtype="e8m0")\n'
        text = self.cause(source, message)
        self.assertTrue(text.startswith('line 2: `txl.cuda.encode(`: sfa_dtype, sfb_dtype: "e8m0" is not a data type name of the '
                                        'compiler. The names it accepts: float4_e2m1fn or e2m1, '), text)
        self.assertIn('float8_e8m0fnu or ue8m0', text)
        self.assertTrue(self.cause('SF = "e8m0"\nencode(SF)\n', message).startswith('line 1: `SF = "e8m0"`: "e8m0" is not'))
        self.assertTrue(self.cause('encode(SF)\n', message).startswith('"e8m0" is not'))

    def test_a_tensor_map_passed_by_value(self):
        message = ('NVRTC compilation failed:\ntvm_kernels.cu(438): error: no suitable conversion function from "const '
                   'CUtensorMap" to "const void *" exists')
        source = ('a_map = txl.stack_alloca("tensormap", 1)\nencode(a_map)\ntxl.ptx[LOAD](\n    dst, a_map, x)\n'
                  'txl.ptx[LOAD](dst, txl.address_of(a_map), x)\ntxl.ptx[LOAD](dst, a_map, x)\n')
        self.assertEqual(self.cause(source, message), (
            'line 3: `txl.ptx[LOAD](`: operand 2, `a_map`, is the tensor map itself (a CUtensorMap made by stack_alloca), and '
            'the instruction takes the address of a tensor map (a const void *), which is txl.address_of(a_map). The same at '
            'line 6.\n'))
        self.assertEqual(self.cause('helper()\n', message), '')
