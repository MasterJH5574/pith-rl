"""What the model's own checks say about a check that stopped, and about compile and trace errors whose own text names
neither the kernel line nor the fact behind them. Sources: the blockwise FP8 median-start episodes (run 5486805.252)."""
from pathlib import Path
import sys
import tempfile
import types

from unittest import mock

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


class TraceCauseTests(HarnessTool):
    def raised(self, source, names, exc=None):
        """explain_trace's text for the error that running `source` as the kernel file raises."""
        with self.tool() as tool, tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.py'
            path.write_text(source)
            try:
                exec(compile(source, str(path), 'exec'), names)
            except Exception as error:
                return tool.explain_trace(source, error, str(path))

    def test_the_address_space_of_a_form(self):
        def fail(name, space):
            raise ValueError(f"{name}: operand 'addr' is a {space} address but got a shared-scope pointer")
        slot = types.SimpleNamespace
        entry = lambda space, choices, fixed='': slot(  # noqa: E731
            name='x', mnemonic='mbarrier.arrive.expect_tx', operands=[slot(name='addr', space=fixed)],
            slots=[slot(name='space', choices=choices)] if choices else [])
        table = types.ModuleType('table')
        table.TABLE = {'optional': entry('', ('shared', 'shared::cta')), 'named': entry('', ('global',)),
                       'fixed': entry('', (), 'global'), 'silent': entry('', ())}
        with mock.patch.dict(sys.modules, {'tvm_tirx': types.ModuleType('a'), 'tvm_tirx.backend': types.ModuleType('b'),
                                           'tvm_tirx.backend.cuda': types.ModuleType('c'),
                                           'tvm_tirx.backend.cuda.ptx': types.ModuleType('d'),
                                           'tvm_tirx.backend.cuda.ptx.table': table}):
            for name, space, rule in (
                    ('optional', 'generic', "an address-space modifier in the instruction gives the address space of 'addr'; without "
                     'one, as here, it is a generic address. The instruction takes the address-space modifiers .shared, '
                     '.shared::cta.'),
                    ('named', 'global', "the address space of 'addr' is the modifier .global of the instruction. "
                     'The instruction takes the address-space modifier .global.'),
                    ('fixed', 'global', "'addr' of this instruction is always a global address."), ('silent', 'generic', None)):
                text = self.raised(f'fail("{name}", "{space}")\n', {'fail': fail})
                self.assertTrue(text.startswith(f'line 1: `fail("{name}", "{space}")`: {name}: operand'), text)
                self.assertEqual(text.partition('\nRule: ')[2] or None, rule)

    def test_a_staged_tile_without_a_stage(self):
        smem = types.ModuleType('smem_under_test')
        exec('class KTile:\n    shape = (2, 128, 64)\n'
             'class KTileView:\n    def ptr_to(self, row, col): pass\n    def encode(self, major="k", mma_k=None): pass\n'
             '    @property\n    def rows(self): pass\n', smem.__dict__)
        with mock.patch.dict(sys.modules, {'smem_under_test': smem}):
            text = self.raised('desc = f(a_sm.ptr_to([0, 0, 0]))\n', {'a_sm': smem.KTile(), 'f': print})
            self.assertEqual(text, (
                "line 1: `desc = f(a_sm.ptr_to([0, 0, 0]))`: 'KTile' object has no attribute 'ptr_to'\n`a_sm` is a KTile, what "
                'pool.alloc returns for a shape of three dimensions, here (2, 128, 64), with a swizzle. It names no address '
                "itself: `a_sm[stage]` is a KTileView, one stage of it, with the methods ptr_to(row, col), encode(major='k', "
                'mma_k=None) and the attributes rows.'))
            other = self.raised('a_sm.nothing\n', {'a_sm': smem.KTile()})
            self.assertNotIn('KTileView', other)
