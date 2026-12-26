"""CPU oracles of the attention registry tasks: cases, tolerance, Torch agreement and wrong kernels.

The stand-in kernels are float32 NumPy flash attention (key tiles, a running maximum and sum, exp2
of log2e-scaled scores, BF16 weights before the P.V product), run through task_worker.check_cases
like the judge's measure step runs the real candidate. Switches select one deviation each.
"""
import os
import shutil
import unittest
from unittest import mock

import ml_dtypes
import numpy as np

from .test_task_oracles import OracleContract, mutate, worker

BF16 = ml_dtypes.bfloat16
F32 = np.float32
LOG2E = 1.4426950408889634


def round_weights(p, mode):
    if mode == 'bf16':
        return p.astype(BF16).astype(F32)
    if mode == 'bf16_truncate':
        return (p.view('uint32') & np.uint32(0xFFFF0000)).view(F32)
    if mode == 'fp16':
        return p.astype(np.float16).astype(F32)
    return p


def flash_numpy(q, k, v, lo, hi, scale, *, tile=128, rows_per_block=128, weights='bf16', sum_rounded=False,
                bf16_scores=False, bf16_scaled_q=False, max_init_zero=False, max_ignored=False, exp_error=0.0, rng=None,
                max_leak=None):
    """Float32 online-softmax attention of rows q [R, D] over k, v [T, D]; row r attends [lo[r], hi[r]).

    max_leak(rows [n, 1], keys [1, t]) -> bool: keys outside the range that still enter the running
    maximum (never the sum or the output)."""
    q, k, v = (np.asarray(x, dtype=F32) for x in (q, k, v))
    lo, hi = np.asarray(lo), np.asarray(hi)
    factor = F32(scale * LOG2E)
    if bf16_scaled_q:
        q = (q * F32(scale)).astype(BF16).astype(F32)
        factor = F32(LOG2E)
    out = np.empty((q.shape[0], v.shape[1]), dtype=F32)
    for start in range(0, q.shape[0], rows_per_block):
        rows = slice(start, min(start + rows_per_block, q.shape[0]))
        count = rows.stop - rows.start
        m = np.full(count, 0.0 if max_init_zero else -np.inf, dtype=F32)
        total = np.zeros(count, dtype=F32)
        acc = np.zeros((count, v.shape[1]), dtype=F32)
        first = int(lo[rows].min()) // tile * tile
        for t0 in range(first, int(hi[rows].max()), tile):
            keys = np.arange(t0, min(t0 + tile, k.shape[0]))
            s = (q[rows] @ k[keys].T) * factor
            if bf16_scores:
                s = s.astype(BF16).astype(F32)
            allowed = (keys[None, :] >= lo[rows, None]) & (keys[None, :] < hi[rows, None])
            leaked = allowed | (max_leak(np.arange(rows.start, rows.stop)[:, None], keys[None, :])
                                if max_leak else False)
            m_new = np.maximum(m, np.where(leaked, s, -np.inf).max(axis=1).astype(F32))
            if max_ignored:
                m_new = np.zeros_like(m)
            s = np.where(allowed, s, -np.inf).astype(F32)
            safe = np.where(np.isfinite(m_new), m_new, 0).astype(F32)
            with np.errstate(invalid='ignore', over='ignore'):
                alpha = np.where(np.isfinite(m_new), np.exp2(m - safe), 1).astype(F32)
                p = np.exp2(s - safe[:, None]).astype(F32)
            if exp_error:
                p = (p * (1 + exp_error * rng.choice([-1.0, 1.0], size=p.shape))).astype(F32)
            rounded = round_weights(p, weights)
            total = total * alpha + (rounded if sum_rounded else p).sum(axis=1, dtype=F32)
            acc = acc * alpha[:, None] + rounded @ v[keys]
            m = m_new
        with np.errstate(invalid='ignore', divide='ignore'):
            out[rows] = acc / total[:, None]
    return out


class AttentionContract(OracleContract):
    """Shared checks of the attention tasks; subclasses define kernel(**options)."""
    ACCEPTED = {'bf16_weights': {}, 'fp32_weights': {'weights': 'fp32'},
                'truncated_bf16_weights': {'weights': 'bf16_truncate'},
                'sum_of_rounded_weights': {'sum_rounded': True}, 'key_tiles_of_64': {'tile': 64},
                'approximate_exp2': {'exp_error': 2.0**-12}}
    REJECTED = {'bf16_scores': ({'bf16_scores': True}, None),
                'bf16_scaled_q': ({'bf16_scaled_q': True}, None),
                'running_max_from_zero': ({'max_init_zero': True}, ['negative_scores']),
                'exponents_without_the_max': ({'max_ignored': True}, ['negative_scores']),
                'scale_one_eighth': ({'scale': 1 / 8}, None),
                'unscaled': ({'scale': 1.0}, None)}
    tolerance_use = {}

    def test_float32_flash_kernels_are_accepted(self):
        for name, options in self.ACCEPTED.items():
            with self.subTest(kernel=name):
                rng = np.random.default_rng(0)
                reports, failure, _ = self.kernel_result(self.kernel(rng=rng, **options))
                self.assertIsNone(failure)
                self.assertEqual(len(reports), len(self.task.oracle['cases']))
                type(self).tolerance_use[name] = max(r['max_error_to_bound'] for r in reports)

    def test_wrong_kernels_are_rejected(self):
        for name, (options, cases) in self.REJECTED.items():
            with self.subTest(kernel=name):
                # Constants copied from the visible case pass there.
                self.assert_rejected(self.kernel(**options), cases=cases, numsim='public_case' not in name)

    def test_untouched_memory_must_be_preserved(self):
        output = self.oracle.BUFFERS[-1][0]

        def last_row_missing(before, after):
            after[output] = after[output].copy()
            after[output].reshape(after[output].shape[0], -1)[-1] = before[output].reshape(
                before[output].shape[0], -1)[-1]
            return after

        def input_written(before, after):
            name = self.oracle.INPUTS[-1]
            after[name] = after[name].copy()
            after[name].reshape(-1)[0] = np.array(123.0, dtype=after[name].dtype)
            return after
        for name, change in (('last_row_missing', last_row_missing), ('input_written', input_written)):
            with self.subTest(kernel=name):
                self.assert_rejected(mutate(self.oracle, change), cases=self.task.oracle['cases'])


class PrefillContract(AttentionContract):
    """Prefill tasks: Q, O [S, HQ, D], K, V [S, HKV, D], row i attends max(0, i - W + 1) .. i."""
    REJECTED = {**AttentionContract.REJECTED,
                'first_key_skipped': ({'start_offset': 1}, ['oldest_key_dominates']),
                'next_key_visible': ({'lookahead': 1}, ['newest_key_dominates']),
                'kv_head_modulo': ({'head_map': 'modulo'}, ['random', 'head_scales']),
                # Keys up to 6 ahead enter the running maximum only (not the sum).
                'future_keys_in_max': ({'max_leak': lambda r, j: (j > r) & (j <= r + 6)}, ['future_key_spikes']),
                # Kernel b9a2ec79fea0: in the diagonal 64-key tile, keys at tile offsets 0, 2, 4, 6 enter
                # the running maximum whatever the row.
                'tile_offsets_in_max': ({'max_leak': lambda r, j: (j > r) & (j // 64 == r // 64) & (j % 64 < 8)
                                         & (j % 2 == 0)}, ['future_key_spikes'])}

    def kernel(self, *, window=None, start_offset=0, lookahead=0, head_map='group', scale=None, **options):
        o = self.oracle
        w = window or o.W

        def run(state):
            q, k, v = (state[n].astype(F32) for n in ('Q', 'K', 'V'))
            rows = np.arange(o.S)
            lo = np.minimum(rows, np.maximum(0, rows - w + 1) + start_offset)
            hi = np.minimum(o.S, rows + 1 + lookahead)
            out = np.empty((o.S, o.HQ, o.D), dtype=F32)
            for h in range(o.HQ):
                g = h // o.GROUP if head_map == 'group' else h % o.HKV
                out[:, h] = flash_numpy(q[:, h], k[:, g], v[:, g], lo, hi, o.SCALE if scale is None else scale,
                                        **options)
            return {**state, 'O': out.astype(BF16)}
        return run

    def test_reference_semantics_on_known_cases(self):
        o = self.oracle
        cases = dict(o.cases(0))
        uniform = cases['uniform_window_mean']
        expected = o.reference(uniform)['O']
        v = uniform['V'].astype('float64')
        for i in sorted({i for i in (0, 1, 100, 255, 256, 700, 1023, 5000) if i < o.S} | {o.S - 1}):
            window = v[max(0, i - o.W + 1):i + 1].mean(axis=0)
            for h in range(o.HQ):
                self.assertTrue(np.allclose(expected[i, h], window[h // o.GROUP], rtol=1e-12, atol=1e-12))
        # The ramp restarts every PERIOD positions; rows whose window (and, for the oldest key, the
        # position just before it) stays inside one period follow the ramp.
        rows = np.arange(o.S)
        first = np.maximum(0, rows - o.W + 1)
        phase = rows % o.PERIOD
        for name, keys, inside in (('oldest_key_dominates', first, (rows < o.W) | (phase >= o.W)),
                                   ('newest_key_dominates', rows, (rows < o.W) | (phase >= o.W - 1))):
            case = cases[name]
            expected = o.reference(case)['O']
            v = case['V'].astype('float64')
            self.assertGreater(inside.mean(), 0.45)
            for h in range(o.HQ):
                with self.subTest(case=name, head=h):
                    self.assertLess(np.abs(expected[inside, h] - v[keys[inside], h // o.GROUP]).max(), 0.05)

    def test_key_spikes_lead_every_attended_key(self):
        """Each probe row scores a key it must not attend (1-6 ahead, or 1-6 left of the window) more
        than 200 log2 units above every key it attends; every row edge mod 64 is probed."""
        o = self.oracle
        cases = dict(o.cases(0))
        base = o.D // 4
        for name in ('future_key_spikes', 'outside_window_key_spikes'):
            if name not in cases:
                self.assertEqual(o.W, o.S)
                continue
            q, k = (cases[name][n].astype('float64') for n in ('Q', 'K'))
            self.assertLessEqual(np.abs(k).max() / 64, 4 if o.W == o.S else 1)
            future = name == 'future_key_spikes'
            leads, probed = [], set()
            for h in range(o.HQ):
                g = h // o.GROUP
                for i in np.nonzero(np.abs(q[:, h, base:]).max(axis=1) > 0)[0]:
                    lo = max(0, i - o.W + 1)
                    near = np.arange(i + 1, min(o.S, i + 7)) if future else np.arange(max(0, lo - 6), lo)
                    s = np.concatenate([k[lo:i + 1, g], k[near, g]]) @ q[i, h] * o.SCALE * LOG2E
                    leads.append(s[i + 1 - lo:].max() - s[:i + 1 - lo].max())
                    probed.add(int(i))
            with self.subTest(case=name):
                self.assertGreater(min(leads), 200)
                reach = (lambda i: i + 6 < o.S) if future else (lambda i: i >= o.W + 5)
                edges = {i for i in range(o.S) if (i % 64 < 6 or i % 64 >= 58) and reach(i)}
                self.assertEqual(edges - probed, set())


class GqaWindowAttentionTests(PrefillContract, unittest.TestCase):
    TASK = 'gqa_window_attention'
    ACTIVE = True
    REJECTED = {**PrefillContract.REJECTED,
                'window_one_longer': ({'window': 257}, ['oldest_key_dominates']),
                'window_one_shorter': ({'window': 255}, ['oldest_key_dominates']),
                # Keys up to 6 left of the window enter the running maximum only.
                'left_keys_in_max': ({'max_leak': lambda r, j: (j < r - 255) & (j >= r - 261)},
                                     ['outside_window_key_spikes']),
                'full_causal': ({'window': 8192}, ['oldest_key_dominates', 'random_peaked'])}


class GqaWindowAttentionD256Tests(GqaWindowAttentionTests):
    SHAPE = 's8192_hq4_hkv1_d256_w512'
    CALIBRATED = True
    # One key/value head leaves no head mapping to get wrong, and 1/sqrt(256) is exact in BF16.
    REJECTED = {**{k: v for k, v in PrefillContract.REJECTED.items() if k not in ('kv_head_modulo', 'bf16_scaled_q')},
                'window_one_longer': ({'window': 513}, ['oldest_key_dominates']),
                'window_one_shorter': ({'window': 511}, ['oldest_key_dominates']),
                'window_of_256': ({'window': 256}, ['oldest_key_dominates', 'random']),
                'left_keys_in_max': ({'max_leak': lambda r, j: (j < r - 511) & (j >= r - 517)},
                                     ['outside_window_key_spikes']),
                'scale_of_d128': ({'scale': 128 ** -0.5}, None),
                'full_causal': ({'window': 8192}, ['oldest_key_dominates', 'random_peaked'])}


class GqaCausalPrefillTests(PrefillContract, unittest.TestCase):
    TASK = 'gqa_causal_prefill'
    ACTIVE = True
    REJECTED = {**PrefillContract.REJECTED,
                'sliding_window_512': ({'window': 512}, ['oldest_key_dominates', 'random_peaked'])}


class GqaPrefillD256Tests(PrefillContract, unittest.TestCase):
    TASK = 'gqa_prefill_d256'
    ACTIVE = True
    # 1/sqrt(256) is a power of two: Q * scale is exact in BF16, so that rounding is not a mistake here.
    REJECTED = {**{k: v for k, v in PrefillContract.REJECTED.items() if k != 'bf16_scaled_q'},
                'scale_of_d128': ({'scale': 128 ** -0.5}, None)}


class PagedGqaDecodeTests(AttentionContract, unittest.TestCase):
    TASK = 'paged_gqa_decode'
    ACTIVE = True
    REJECTED = {**{k: v for k, v in AttentionContract.REJECTED.items() if k != 'bf16_scaled_q'},
                'last_key_dropped': ({'end_offset': -1}, ['newest_key_dominates']),
                'first_key_dropped': ({'start_offset': 1}, ['page_edge_peaks']),
                # Drops the newest key only on sequences longer than 1024 positions.
                'last_key_dropped_past_1024': ({'end_offset': -1, 'offset_above': 1024}, ['newest_key_dominates']),
                'last_page_slot_ignored': ({'slots': -1}, ['length_extremes']),
                'whole_last_page': ({'whole_pages': True}, ['random', 'length_extremes']),
                'pages_assumed_contiguous': ({'contiguous_pages': True}, ['random']),
                'kv_head_modulo': ({'head_map': 'modulo'}, ['random', 'head_scales'])}

    def kernel(self, *, start_offset=0, end_offset=0, offset_above=0, slots=None, whole_pages=False, contiguous_pages=False,
               head_map='group', scale=None, **options):
        o = self.oracle

        def run(state):
            q = state['Q'].astype(F32)
            out = np.empty((o.B, o.HQ, o.D), dtype=F32)
            for b in range(o.B):
                n = int(state['KV_LEN'][b])
                count = -(-n // o.PAGE)
                pages = state['PAGE_TABLE'][b, :count]
                if contiguous_pages:
                    pages = (pages[0] + np.arange(count)) % o.P
                k = state['K_CACHE'][pages].reshape(-1, o.HKV, o.D).astype(F32)
                v = state['V_CACHE'][pages].reshape(-1, o.HKV, o.D).astype(F32)
                end = count * o.PAGE if whole_pages else n + (end_offset if n > offset_above else 0)
                if slots is not None:
                    end = min(end, (o.MAXP + slots) * o.PAGE)
                for h in range(o.HQ):
                    g = h // o.GROUP if head_map == 'group' else h % o.HKV
                    out[b, h] = flash_numpy(q[b, h:h + 1], k[:, g], v[:, g], [start_offset], [end],
                                            o.SCALE if scale is None else scale, **options)[0]
            return {**state, 'O': out.astype(BF16)}
        return run

    def cache_values(self, inputs):
        """The key and value of every row of the cache."""
        return inputs

    def garbage(self, inputs):
        """The magnitude of what fills the keys no sequence owns."""
        return self.oracle.GARBAGE

    def ramp_position(self, k):
        """The position that keys [n, D] of newest_key_dominates hold."""
        return 32 * k[:, 0] + k[:, 1]

    def test_a_read_past_the_last_row_of_the_page_table_leaves_the_buffer(self):
        # As in mla_decode (5498018.522 episode 13): with a short sequence last, such a read stayed inside the buffer.
        o = self.oracle
        for name, inputs in (o.numsim_case(), *((n, i) for n, i in o.cases(0)
                                                if n in ('length_extremes', 'uniform_mean', 'page_edge_peaks'))):
            with self.subTest(case=name):
                self.assertEqual(inputs['KV_LEN'][-1], o.MAX_LEN)

    def test_reference_semantics_on_known_cases(self):
        o = self.oracle
        cases = dict(o.cases(0))
        uniform = cases['uniform_mean']
        expected = o.reference(uniform)['O']
        values = self.cache_values(uniform)
        for b in range(o.B):
            n = int(uniform['KV_LEN'][b])
            v = o.gather(values['V_CACHE'], uniform['PAGE_TABLE'][b], n).astype('float64').mean(axis=0)
            for h in range(o.HQ):
                self.assertTrue(np.allclose(expected[b, h], v[h // o.GROUP], rtol=1e-12, atol=1e-12))
        for name, inputs in cases.items():
            with self.subTest(case=name):
                used = o.check_layout(inputs['PAGE_TABLE'], inputs['KV_LEN'])
                keys = self.cache_values(inputs)['K_CACHE']
                tail = []
                for b in range(o.B):
                    n = int(inputs['KV_LEN'][b])
                    last = inputs['PAGE_TABLE'][b, (n - 1) // o.PAGE]
                    tail.append(keys[last, n % o.PAGE:].astype('float64') if n % o.PAGE else np.zeros(0))
                self.assertTrue(all((np.abs(t) == self.garbage(inputs)).all() for t in tail))
                self.assertEqual(int(used.sum()), sum(-(-int(n) // o.PAGE) for n in inputs['KV_LEN']))

    def test_newest_key_dominates_every_length(self):
        """The ramp ends at the newest position of every sequence; up to 1024 positions it is the plain
        4-per-position ramp from position 0."""
        o = self.oracle
        inputs = dict(o.cases(0))['newest_key_dominates']
        expected, values = o.reference(inputs)['O'], self.cache_values(inputs)
        lengths = [int(n) for n in inputs['KV_LEN']]
        self.assertTrue(any(n > 1024 for n in lengths))
        for b, n in enumerate(lengths):
            k = o.gather(values['K_CACHE'], inputs['PAGE_TABLE'][b], n).astype('float64')
            v = o.gather(values['V_CACHE'], inputs['PAGE_TABLE'][b], n).astype('float64')
            j = self.ramp_position(k[:, 0])
            self.assertEqual(j[-1], min(n - 1, 1023))
            if n <= 1024:
                self.assertTrue((j == np.arange(n)).all())
            for h in range(o.HQ):
                with self.subTest(sequence=b, length=n, head=h):
                    self.assertLess(np.abs(expected[b, h] - v[-1, h // o.GROUP]).max(), 0.25)

    def test_timed_case_has_the_same_lengths_for_every_seed(self):
        """The workers time the last case: every request must time the same lengths, while its values and
        page order still come from the seed."""
        o = self.oracle
        timed = []
        for seed in (0, 1):
            for name, inputs in o.cases(seed):
                pass
            self.assertEqual(name, 'negative_scores')
            self.assertEqual(inputs['KV_LEN'].tolist(), list(o.TIMED_LENGTHS))
            o.check_layout(inputs['PAGE_TABLE'], inputs['KV_LEN'])
            timed.append(inputs)
        for name in ('Q', 'PAGE_TABLE'):
            self.assertFalse(np.array_equal(timed[0][name], timed[1][name]), name)
        self.assertEqual(sorted(o.TIMED_LENGTHS), np.floor(self.timed_quantiles()).astype(int).tolist())

    def timed_quantiles(self):
        """The mid-quantiles of the random draw, at its token total."""
        o = self.oracle
        excess = o.TOKENS - 64 * o.B - o.MIN_LEN * o.B
        return o.MIN_LEN + (np.arange(o.B) + 0.5) / o.B * 2 * excess / o.B

    def test_layout_contract_is_enforced(self):
        o = self.oracle
        name, good = next(iter(o.cases(0)))
        broken = {
            'too_short': lambda x: x['KV_LEN'].__setitem__(0, o.MIN_LEN - 1),
            'too_long': lambda x: x['KV_LEN'].__setitem__(0, o.MAX_LEN + 1),
            'repeated_page': lambda x: x['PAGE_TABLE'].__setitem__((1, 0), x['PAGE_TABLE'][0, 0]),
            'page_out_of_range': lambda x: x['PAGE_TABLE'].__setitem__((0, 0), o.P),
            'unused_slot_set': lambda x: x['PAGE_TABLE'].__setitem__((0, o.MAXP - 1), 0)
            if x['KV_LEN'][0] <= (o.MAXP - 1) * o.PAGE else x['KV_LEN'].__setitem__(0, o.MIN_LEN - 1),
        }
        for label, change in broken.items():
            inputs = {k: v.copy() for k, v in good.items()}
            change(inputs)
            with self.subTest(contract=label), self.assertRaises(ValueError):
                o.reference(inputs)


class GqaVarlenPrefillTests(AttentionContract, unittest.TestCase):
    TASK = 'gqa_varlen_prefill'
    ACTIVE = True
    REJECTED = {**AttentionContract.REJECTED,
                'offsets_ignored': ({'starts': 'zero'}, ['random', 'oldest_key_dominates', 'previous_sequence_spikes']),
                'offsets_of_the_public_case': ({'starts': 'public'}, ['random_large', 'uniform_mean', 'negative_scores']),
                # Rows from the key tile's edge on, whatever sequence they belong to.
                'start_rounded_down_to_a_tile': ({'starts': 'tile_edge'},
                                                 ['random_peaked', 'uniform_mean', 'previous_sequence_spikes']),
                'one_start_per_128_rows': ({'starts': 'first_row'}, ['random', 'uniform_mean']),
                'search_ends_at_an_empty_sequence': ({'starts': 'until_empty'}, ['empty_sequences']),
                'first_key_skipped': ({'start_offset': 1}, ['oldest_key_dominates']),
                'next_key_visible': ({'lookahead': 1}, ['newest_key_dominates']),
                'not_causal': ({'causal': False}, ['random', 'newest_key_dominates']),
                'kv_head_modulo': ({'head_map': 'modulo'}, ['random', 'head_scales']),
                # Keys that enter the running maximum only (not the sum).
                'future_keys_in_max': ({'leak': 'future'}, ['future_key_spikes']),
                'previous_sequence_in_max': ({'leak': 'previous'}, ['previous_sequence_spikes'])}

    def kernel(self, *, starts='offsets', start_offset=0, lookahead=0, causal=True, head_map='group', leak=None,
               scale=None, **options):
        o = self.oracle
        rows = np.arange(o.TT)

        def first_keys(cu):
            true = o.sequence_starts(cu)
            if starts == 'public':
                return o.sequence_starts(o.numsim_case()[1]['CU_SEQLENS'])
            if starts == 'until_empty':
                empty = np.nonzero(np.diff(cu) == 0)[0]
                return np.minimum(true, cu[empty[0]]) if len(empty) else true
            return {'offsets': true, 'zero': 0 * true, 'tile_edge': true // 128 * 128,
                    'first_row': true[rows // 128 * 128]}[starts]

        def run(state):
            q, k, v = (state[n].astype(F32) for n in ('Q', 'K', 'V'))
            cu = state['CU_SEQLENS'].astype('int64')
            start = first_keys(cu)
            last = np.minimum(o.TT, rows + 1 + lookahead) if causal else np.repeat(cu[1:], np.diff(cu))
            leaks = {None: None, 'future': lambda r, j: (j > r) & (j <= r + 6),
                     'previous': lambda r, j: (j < start[r]) & (j >= start[r] - 6)}
            out = np.empty((o.TT, o.HQ, o.D), dtype=F32)
            for h in range(o.HQ):
                g = h // o.GROUP if head_map == 'group' else h % o.HKV
                out[:, h] = flash_numpy(q[:, h], k[:, g], v[:, g], np.minimum(rows, start + start_offset), last,
                                        o.SCALE if scale is None else scale, max_leak=leaks[leak], **options)
            return {**state, 'O': out.astype(BF16)}
        return run

    def test_reference_semantics_on_known_cases(self):
        o = self.oracle
        cases = dict(o.cases(0))
        uniform = cases['uniform_mean']
        expected = o.reference(uniform)['O']
        v = uniform['V'].astype('float64')
        for first, last in zip(uniform['CU_SEQLENS'][:-1], uniform['CU_SEQLENS'][1:]):
            for i in {first, (first + last) // 2, last - 1}:
                mean = v[first:i + 1].mean(axis=0)
                self.assertTrue(np.allclose(expected[i], np.repeat(mean, o.GROUP, axis=0), rtol=1e-12, atol=1e-12))
        rows = np.arange(o.TT)
        for name in ('oldest_key_dominates', 'newest_key_dominates'):
            case = cases[name]
            keys = o.sequence_starts(case['CU_SEQLENS']) if name.startswith('oldest') else rows
            v = case['V'].astype('float64')[keys].repeat(o.GROUP, axis=1)
            with self.subTest(case=name):
                self.assertLess(np.abs(o.reference(case)['O'] - v).max(), 0.05)

    def test_previous_sequence_spikes_lead_every_attended_key(self):
        """Each of the six rows before a sequence scores more than 200 log2 units above every key a row of the
        sequence attends."""
        o = self.oracle
        case = dict(o.cases(0))['previous_sequence_spikes']
        q, k = (case[n].astype('float64') for n in ('Q', 'K'))
        cu = case['CU_SEQLENS']
        for first, last in zip(cu[1:-1], cu[2:]):
            near = np.arange(max(0, first - 6), first)
            for h in range(0, o.HQ, 5):
                s = q[first:last, h] @ k[:last, h // o.GROUP].T * o.SCALE * LOG2E
                attended = np.where(np.tri(last - first, dtype=bool), s[:, first:], -np.inf).max(axis=1)
                self.assertGreater((s[:, near].min(axis=1) - attended).min(), 200)

    def test_timed_case_has_the_same_lengths_for_every_seed(self):
        o = self.oracle
        timed = [list(o.cases(seed))[-1] for seed in (0, 1)]
        for name, inputs in timed:
            self.assertEqual((name, np.diff(inputs['CU_SEQLENS']).tolist()), ('negative_scores', list(o.TIMED_LENGTHS)))
        self.assertFalse(np.array_equal(timed[0][1]['Q'], timed[1][1]['Q']))

    def test_lengths_cover_the_contract(self):
        """Over the cases: empty sequences at both ends and in a row, single rows, one sequence with almost every row."""
        o = self.oracle
        lengths = {name: np.diff(inputs['CU_SEQLENS']).tolist() for name, inputs in o.cases(0)}
        self.assertTrue(all(sum(n) == o.TT for n in lengths.values()))
        self.assertEqual(lengths['empty_sequences'], [0, 1, 0, 0, 2046, 1, 0])
        self.assertEqual(sorted(lengths['random']), sorted(o.TIMED_LENGTHS))
        self.assertNotEqual(lengths['random'], list(o.TIMED_LENGTHS))

    def test_offsets_contract_is_enforced(self):
        o = self.oracle
        _, good = o.numsim_case()
        for label, index, value in (('first_not_zero', 0, 1), ('last_not_all_rows', o.NS, o.TT - 1),
                                    ('decreasing', 3, 0)):
            inputs = {**good, 'CU_SEQLENS': good['CU_SEQLENS'].copy()}
            inputs['CU_SEQLENS'][index] = value
            with self.subTest(contract=label), self.assertRaises(ValueError):
                o.reference(inputs)


class MlaDecodeTests(AttentionContract, unittest.TestCase):
    TASK = 'mla_decode'
    ACTIVE = True
    REJECTED = {**AttentionContract.REJECTED,
                'positional_part_ignored': ({'positional': 'ignored'}, ['random', 'positional_key_dominates']),
                # KPE read as if its pages were in order, or one row late.
                'positional_pages_in_order': ({'positional': 'contiguous'}, ['random', 'positional_key_dominates']),
                'positional_rows_one_late': ({'positional': 'late'}, ['random', 'positional_key_dominates']),
                'last_positional_channel_dropped': ({'positional': 'short'}, ['positional_key_dominates']),
                'scale_of_128': ({'scale': 128 ** -0.5}, ['random']),
                'scale_of_576': ({'scale': 576 ** -0.5}, ['random']),
                'last_key_dropped': ({'end_offset': -1}, ['newest_key_dominates', 'positional_key_dominates']),
                'first_key_dropped': ({'start_offset': 1}, ['positional_key_dominates']),
                # Drops the newest key only on sequences longer than 1024 positions.
                'last_key_dropped_past_1024': ({'end_offset': -1, 'offset_above': 1024}, ['newest_key_dominates']),
                'last_page_slot_ignored': ({'slots': -1}, ['length_extremes']),
                'whole_last_page': ({'whole_pages': True}, ['random', 'length_extremes']),
                'pages_assumed_contiguous': ({'contiguous_pages': True}, ['random'])}

    def kernel(self, *, positional='kpe', start_offset=0, end_offset=0, offset_above=0, slots=None, whole_pages=False,
               contiguous_pages=False, scale=None, **options):
        o = self.oracle

        def run(state):
            q = np.concatenate([state['Q_NOPE'], state['Q_PE']], axis=-1).astype(F32)
            out = np.empty((o.B, o.H, o.DC), dtype=F32)
            for b in range(o.B):
                n = int(state['KV_LEN'][b])
                count = -(-n // o.PAGE)
                pages = state['PAGE_TABLE'][b, :count]
                in_order = (pages[0] + np.arange(count)) % o.P
                v = state['CKV'][in_order if contiguous_pages else pages].reshape(-1, o.DC).astype(F32)
                pe = state['KPE'][in_order if contiguous_pages or positional == 'contiguous' else pages].reshape(
                    -1, o.DP).astype(F32)
                if positional == 'ignored':
                    pe = 0 * pe
                elif positional == 'late':
                    pe = np.roll(pe, 1, axis=0)
                elif positional == 'short':
                    pe[:, -1] = 0
                end = count * o.PAGE if whole_pages else n + (end_offset if n > offset_above else 0)
                if slots is not None:
                    end = min(end, (o.MAXP + slots) * o.PAGE)
                out[b] = flash_numpy(q[b], np.concatenate([v, pe], axis=-1), v, np.full(o.H, start_offset),
                                     np.full(o.H, end), o.SCALE if scale is None else scale, **options)
            return {**state, 'O': out.astype(BF16)}
        return run

    def test_a_read_past_the_last_row_of_the_page_table_leaves_the_buffer(self):
        # 5498018.522 episode 13 read PAGE_TABLE[b, it] with 32 keys per step: past the row of a sequence of over 32 pages. With
        # a short sequence last, every such read stayed inside the buffer, and the CPU checks passed.
        o = self.oracle
        for name, inputs in (o.numsim_case(), *((n, i) for n, i in o.cases(0) if n in ('length_extremes', 'uniform_mean'))):
            with self.subTest(case=name):
                self.assertEqual(inputs['KV_LEN'][-1], o.MAX_LEN)

    def test_reference_semantics_on_known_cases(self):
        o = self.oracle
        cases = dict(o.cases(0))
        uniform, ramp, marks = (cases[n] for n in ('uniform_mean', 'newest_key_dominates', 'positional_key_dominates'))
        for name, inputs in (('uniform_mean', uniform), ('newest_key_dominates', ramp),
                             ('positional_key_dominates', marks)):
            expected = o.reference(inputs)['O']
            for b in range(o.B):
                n, table = int(inputs['KV_LEN'][b]), inputs['PAGE_TABLE'][b]
                v = o.gather(inputs['CKV'], table, n).astype('float64')
                with self.subTest(case=name, sequence=b):
                    if name == 'uniform_mean':
                        self.assertTrue(np.allclose(expected[b], v.mean(axis=0), rtol=1e-12, atol=1e-12))
                    elif name == 'newest_key_dominates':
                        # Weight e^-4.6 = 1% on the key before the newest; channels 0 and 1 hold the ramp.
                        self.assertLess(np.abs(expected[b, :, 2:] - v[-1, 2:]).max(), 0.15)
                    else:
                        # Heads c and c + 64 return the position that positional channel c marks.
                        at = o.gather(inputs['KPE'], table, n).astype('float64').argmax(axis=0)
                        self.assertEqual((at[0], at[5]), (0, n - 1))
                        self.assertLess(np.abs(expected[b] - v[np.tile(at, 2)]).max(), 0.01)

    def test_garbage_fills_what_no_sequence_owns(self):
        o = self.oracle
        for name, inputs in o.cases(0):
            used = o.check_layout(inputs['PAGE_TABLE'], inputs['KV_LEN'])
            free = np.setdiff1d(np.arange(o.P), inputs['PAGE_TABLE'][used])
            with self.subTest(case=name):
                for cache in ('CKV', 'KPE'):
                    self.assertTrue((np.abs(inputs[cache][free].astype('float64')) == o.GARBAGE).all())
                    for b, n in enumerate(inputs['KV_LEN'].tolist()):
                        tail = inputs[cache][inputs['PAGE_TABLE'][b, (n - 1) // o.PAGE]][(n - 1) % o.PAGE + 1:]
                        self.assertTrue((np.abs(tail.astype('float64')) == o.GARBAGE).all())

    def test_timed_case_has_the_same_lengths_for_every_seed(self):
        o = self.oracle
        timed = [list(o.cases(seed))[-1] for seed in (0, 1)]
        for name, inputs in timed:
            self.assertEqual((name, inputs['KV_LEN'].tolist()), ('negative_scores', list(o.TIMED_LENGTHS)))
        for name in ('Q_NOPE', 'PAGE_TABLE'):
            self.assertFalse(np.array_equal(timed[0][1][name], timed[1][1][name]), name)

    def test_layout_contract_is_enforced(self):
        o = self.oracle
        _, good = o.numsim_case()
        for label, buffer, index, value in (
                ('too_short', 'KV_LEN', 0, 255), ('too_long', 'KV_LEN', 0, 4097),
                ('repeated_page', 'PAGE_TABLE', (1, 0), good['PAGE_TABLE'][0, 0]),
                ('page_out_of_range', 'PAGE_TABLE', (0, 0), o.P),
                ('used_slot_empty', 'PAGE_TABLE', (0, 0), -1)):
            inputs = {**good, buffer: good[buffer].copy()}
            inputs[buffer][index] = value
            with self.subTest(contract=label), self.assertRaises(ValueError):
                o.reference(inputs)


class PagedGqaDecodeB64Tests(PagedGqaDecodeTests):
    SHAPE = 'b64_hq32_hkv8_d128_p16'
    CALIBRATED = True
    # 1/sqrt(128) is no power of two, so a BF16 Q * scale is rounded and refused, as in the prefill tasks.
    REJECTED = {**PagedGqaDecodeTests.REJECTED, 'bf16_scaled_q': ({'bf16_scaled_q': True}, None),
                'scale_of_d256': ({'scale': 1 / 16}, None)}

    def timed_quantiles(self):
        o = self.oracle
        extra = o.MIN_LEN * (o.MAX_LEN / o.MIN_LEN) ** ((np.arange(o.B) + 0.5) / o.B) - o.MIN_LEN
        return o.MIN_LEN + extra * min(1.0, (o.TOKENS - o.PAGE * o.B - o.MIN_LEN * o.B) / extra.sum())


class PagedGqaDecodeFp8KvTests(PagedGqaDecodeTests):
    """paged_gqa_decode's kernels on a cache they decode first, and the mistakes the decoding adds."""
    TASK = 'paged_gqa_decode_fp8kv'
    ACTIVE = False
    ACCEPTED = {**PagedGqaDecodeTests.ACCEPTED, 'values_scaled_in_bf16': {'bf16_scaled': 'V'}}
    REJECTED = {**PagedGqaDecodeTests.REJECTED,
                'scales_ignored': ({'k_scale': 'one', 'v_scale': 'one'}, ['random', 'far_apart_scales']),
                'key_scale_ignored': ({'k_scale': 'one'}, ['random', 'random_peaked', 'far_apart_scales']),
                'value_scale_ignored': ({'v_scale': 'one'}, ['random', 'uniform_mean', 'far_apart_scales']),
                'scales_exchanged': ({'k_scale': 'V', 'v_scale': 'K'}, ['random_peaked', 'far_apart_scales']),
                'key_scale_for_both': ({'v_scale': 'K'}, ['uniform_mean', 'random_peaked', 'far_apart_scales']),
                'value_scale_for_both': ({'k_scale': 'V'}, ['random_peaked', 'far_apart_scales']),
                'scales_divide': ({'k_scale': '1/K', 'v_scale': '1/V'}, ['random', 'far_apart_scales']),
                'value_scale_applied_twice': ({'v_scale': 'VV'}, ['random', 'far_apart_scales']),
                'keys_scaled_in_bf16': ({'bf16_scaled': 'K'}, ['random_large']),
                'queries_scaled_in_bf16': ({'bf16_scaled': 'Q'}, ['random_peaked', 'random_large']),
                'subnormal_codes_are_zero': ({'codes': 'flushed'}, ['e4m3_subnormal_codes']),
                'subnormal_codes_as_normal': ({'codes': 'normal'}, ['e4m3_subnormal_codes']),
                'signs_dropped': ({'codes': 'unsigned'}, ['random', 'negative_scores']),
                'codes_as_e5m2': ({'codes': 'e5m2'}, ['random']),
                'codes_as_int8': ({'codes': 'int8'}, ['random']),
                'neighbours_exchanged': ({'codes': 'swapped'}, ['random', 'random_peaked'])}

    class Decoded:
        """The cache a kernel sees: pages are decoded as they are read."""

        def __init__(self, codes, table, scale, swapped=False, dtype=F32):
            self.codes, self.table, self.scale, self.swapped, self.dtype = codes, table, scale, swapped, dtype

        def __getitem__(self, at):
            values = self.table[self.codes[at]] * self.scale
            if self.swapped:
                values = values.reshape(*values.shape[:-1], -1, 2)[..., ::-1].reshape(values.shape)
            return values.astype(self.dtype)

    def table(self, codes):
        """The value of each of the 256 codes."""
        table, code = np.nan_to_num(self.oracle.E4M3), np.arange(256)
        if codes == 'flushed':
            return np.where(code & 0x78, table, 0)
        if codes == 'normal':
            return np.where(code & 0x78, table, (1 + (code & 7) / 8) * 2.0**-7 * np.where(code & 0x80, -1, 1))
        if codes == 'e5m2':
            return np.nan_to_num(code.astype('uint8').view(ml_dtypes.float8_e5m2).astype('float64'), posinf=0, neginf=0)
        return {'unsigned': np.abs(table), 'int8': code.astype('uint8').view('int8').astype('float64')}.get(codes, table)

    def kernel(self, *, k_scale='K', v_scale='V', codes='e4m3', bf16_scaled='', **options):
        attention = super().kernel(**options)

        def run(state):
            k, v = float(state['K_SCALE'][0]), float(state['V_SCALE'][0])
            scales = {'one': 1.0, 'K': k, 'V': v, '1/K': 1 / k, '1/V': 1 / v, 'VV': v * v}
            decoded = {name + '_CACHE': self.Decoded(state[name + '_CACHE'], self.table(codes), scales[scale],
                                                     codes == 'swapped', BF16 if name in bf16_scaled else F32)
                       for name, scale in (('K', k_scale), ('V', v_scale))}
            if bf16_scaled == 'Q':  # the key scale goes to the queries
                decoded['K_CACHE'].scale = 1.0
                decoded['Q'] = (state['Q'].astype(F32) * F32(scales[k_scale])).astype(BF16)
            with np.errstate(over='ignore', invalid='ignore'):
                return {**state, 'O': attention({**state, **decoded})['O']}
        return run

    def cache_values(self, inputs):
        o = self.oracle
        return {name + '_CACHE': self.Decoded(inputs[name + '_CACHE'], o.E4M3, float(inputs[name + '_SCALE'][0]),
                                              dtype='float64') for name in 'KV'}

    def garbage(self, inputs):
        return 448 * float(inputs['K_SCALE'][0])

    def ramp_position(self, k):
        return (128 * k[:, 0] + 8 * k[:, 1] + k[:, 2]) / 1.25

    def test_cases_cover_the_codes_and_scales(self):
        o = self.oracle
        seen, scales = set(), {}
        for name, inputs in o.cases(0):
            scales[name] = float(inputs['K_SCALE'][0]), float(inputs['V_SCALE'][0])
            for cache in ('K_CACHE', 'V_CACHE'):
                codes = np.unique(inputs[cache])
                self.assertFalse(((codes & 0x7F) == 0x7F).any(), name)
                seen.update(codes.tolist())
        self.assertEqual(len(seen), 254)
        self.assertLess(scales['far_apart_scales'][0], 2.0**-29)
        self.assertGreater(scales['far_apart_scales'][1], 2.0**29)

    def test_codes_and_scales_contract_is_enforced(self):
        o = self.oracle
        _, good = o.numsim_case()
        page = good['PAGE_TABLE'][0, 0]
        for label, buffer, index, value in (
                ('nan_code', 'K_CACHE', (page, 0, 0, 0), 0x7F), ('negative_nan_code', 'V_CACHE', (page, 0, 0, 0), 0xFF),
                ('zero_scale', 'K_SCALE', 0, 0.0), ('negative_scale', 'V_SCALE', 0, -1.0),
                ('scale_too_large', 'V_SCALE', 0, 2.0**31)):
            inputs = {**good, buffer: good[buffer].copy()}
            inputs[buffer][index] = value
            with self.subTest(contract=label), self.assertRaises(ValueError):
                o.reference(inputs)


class BlockSparseAttentionTests(AttentionContract, unittest.TestCase):
    TASK = 'block_sparse_attention'
    ACTIVE = True
    TIMED = {'listed': 749, 'lengths': (7, 13)}  # blocks in all, and in the shortest and the longest timed list
    # Mistakes in reading the lists. Each fails the NumSim case too, which is the only one a kernel's author can run.
    REJECTED = {**AttentionContract.REJECTED,
                'next_block': ({'lists': 'next_block'}, ['random', 'uniform_mean', 'negative_scores']),
                'list_of_the_next_query_block': ({'lists': 'next_list'}, ['random', 'uniform_mean', 'negative_scores']),
                'first_block_skipped': ({'lists': 'without_first'}, ['list_edge_peaks', 'uniform_mean']),
                'last_block_skipped': ({'lists': 'without_last'}, ['list_edge_peaks', 'uniform_mean']),
                'odd_last_block_skipped': ({'lists': 'pairs'}, ['list_edge_peaks', 'uniform_mean']),
                'odd_last_block_twice': ({'lists': 'pairs_repeated'}, ['list_extremes', 'uniform_mean']),
                'blocks_assumed_contiguous': ({'lists': 'contiguous'}, ['random', 'uniform_mean', 'negative_scores']),
                'length_ignored': ({'lists': 'twelve'}, ['random', 'uniform_mean', 'negative_scores']),
                'long_lists_cut': ({'lists': 'at_most_64'}, ['list_extremes']),
                'lists_of_the_public_case': ({'lists': 'public'}, ['random', 'uniform_mean', 'negative_scores']),
                'every_block': ({'lists': 'dense'}, ['random', 'unlisted_spikes', 'negative_scores']),
                'key_blocks_of_128': ({'lists': 'wide'}, ['random', 'uniform_mean', 'negative_scores']),
                'values_of_the_next_block': ({'values': 'next_block'}, ['random', 'uniform_mean']),
                # The tokens that the last key block lacks, read as zeros: score 0 and value 0.
                'missing_tokens_attended': ({'missing': 'zeros'}, ['negative_scores', 'uniform_mean']),
                'last_key_block_skipped': ({'missing': 'block'}, ['list_extremes']),
                # The empty half of a 128-key step of an odd list.
                'padding_attended': ({'lists': 'pairs_padded'}, ['negative_scores', 'uniform_mean']),
                'next_head': ({'heads': 'next'}, ['random', 'head_scales', 'uniform_mean']),
                'keys_of_head_0': ({'heads': 'first'}, ['random', 'head_scales', 'uniform_mean']),
                'empty_list_divides_by_zero': ({'empty': np.nan}, ['list_extremes']),
                'empty_list_not_written': ({'empty': None}, ['list_extremes']),
                # Tokens beside the listed blocks that enter the running maximum only (not the sum).
                'neighbours_in_max': ({'leak': True}, ['unlisted_spikes'])}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.prepared = {}

    def assert_rejected(self, run, cases=None, seed=0, numsim=True):
        """OracleContract's, on seed 0's cases and references, made once."""
        if not self.prepared:
            for name, inputs in self.oracle.cases(0):
                expected = self.oracle.reference(inputs)
                self.prepared[name] = worker.initial_state(self.oracle, inputs, expected), expected
        if numsim:
            self.assertFalse(self.numsim_check(run)['ok'], 'the NumSim case passes a kernel that grading rejects')
        failed = {}
        for name in cases or self.prepared:
            state, expected = self.prepared[name]
            failed[name] = not self.oracle.assess(state, run({k: v.copy() for k, v in state.items()}), expected)['ok']
            if cases is None and failed[name]:
                return
        self.assertTrue(cases and all(failed.values()), failed)

    def kernel(self, *, lists='right', values='right', missing='masked', heads='right', empty=0.0, leak=False,
               scale=None, **options):
        o = self.oracle

        def read(offsets, indices, m):
            """The blocks a kernel takes for query block m; -1 is a tile of zeros."""
            a, b = int(offsets[m]), int(offsets[m + 1])
            right = indices[a:b].tolist()
            n = len(right)
            if lists == 'next_list':
                m = (m + 1) % o.QN
                return indices[offsets[m]:offsets[m + 1]].tolist()
            return {'right': right, 'next_block': [min(x + 1, o.KN - 1) for x in right],
                    'without_first': right[1:], 'without_last': right[:-1], 'pairs': right[:n // 2 * 2],
                    'pairs_repeated': right + right[-1:] * (n % 2), 'pairs_padded': right + [-1] * (n % 2),
                    'contiguous': [x for x in range(right[0], right[0] + n) if x < o.KN] if n else [],
                    'twelve': [x for x in indices[a:a + 12].tolist() if x >= 0], 'at_most_64': right[:64],
                    'dense': range(o.KN),
                    'wide': [y for x in right for y in (2 * x, 2 * x + 1) if y < o.KN]}[lists]

        def run(state):
            offsets, indices = state['BLOCK_OFFSETS'], state['BLOCK_INDICES']
            if lists == 'public':
                public = o.numsim_case()[1]
                offsets, indices = public['BLOCK_OFFSETS'], public['BLOCK_INDICES']
            reader = 'right' if lists == 'public' else lists
            # Three more blocks of zeros: the missing tokens, and a tile of padding (block -1).
            q, k, v = (np.concatenate([state[n].astype(F32), np.zeros((o.KN * o.KB - o.T + 2 * o.KB, o.H, o.D), F32)])
                       for n in ('Q', 'K', 'V'))
            out = state['O'].astype(F32)
            for m in range(o.QN):
                blocks = np.array(read(offsets, indices, m) if reader != 'right'
                                  else indices[offsets[m]:offsets[m + 1]], dtype='int64')
                rows = slice(m * o.QB, min((m + 1) * o.QB, o.T))
                if missing == 'block':
                    blocks = blocks[blocks != o.KN - 1]
                keys = (np.where(blocks < 0, o.KN, blocks)[:, None] * o.KB + np.arange(o.KB)).reshape(-1)
                if missing != 'zeros':
                    keys = keys[(keys < o.T) | (keys >= o.KN * o.KB)]
                if not len(keys):
                    if empty is not None:
                        out[rows] = empty
                    continue
                source = (keys + o.KB) % o.T if values == 'next_block' else keys
                lo = np.zeros(rows.stop - rows.start, dtype='int64')
                hi, max_leak = lo + len(keys), None
                if leak:
                    # The two tokens on each side of a block, at the end of the keys.
                    near = np.setdiff1d(np.concatenate([keys - 1, keys + 1]), keys)
                    keys = np.concatenate([keys, near[(near >= 0) & (near < o.T)]])
                    source, max_leak = keys, lambda r, j: np.ones((len(r), j.shape[1]), dtype=bool)
                for h in range(o.H):
                    g = {'right': h, 'next': (h + 1) % o.H, 'first': 0}[heads]
                    out[rows, h] = flash_numpy(q[rows, h], k[keys, g], v[source, g], lo, hi,
                                               o.SCALE if scale is None else scale, max_leak=max_leak, **options)
            return {**state, 'O': out.astype(BF16)}
        return run

    def test_the_timed_pytorch_form_agrees_on_every_case(self):
        import torch
        o = self.oracle
        for name, inputs in o.cases(0):
            expected = o.reference(inputs)
            state = worker.initial_state(o, inputs, expected)
            tensors = [worker.to_torch(state[buffer], 'cpu') for buffer, *_ in o.BUFFERS[:-1]]
            for form in (o._by_query_block, o._by_flex_attention):
                with self.subTest(case=name, form=form.__name__), torch.no_grad():
                    if form is o._by_flex_attention and not shutil.which(os.environ.get('CXX', 'g++')):
                        self.skipTest('torch.compile needs a C++ compiler on the CPU, and none is found')
                    out = {**state, 'O': worker.from_torch(form(*tensors), 'bfloat16')}
                    self.assertTrue(o.assess(state, out, expected)['ok'])

    def test_only_a_request_that_times_pytorch_compiles_and_not_at_its_first_call(self):
        import torch
        o, buffers = self.oracle, [mock.MagicMock(is_cuda=True), *range(5)]
        for asked, compiles in ((None, [False] * 3), ('1', [False, True, True])):
            with self.subTest(times_pytorch=asked), mock.patch.object(o, '_by_query_block') as plain, \
                    mock.patch.object(torch, 'compile') as compiler, mock.patch.object(o, '_calls', []), \
                    mock.patch.object(o, '_compiled', []), mock.patch.dict(os.environ):
                os.environ.pop(worker.TIME_BASELINE_ENV, None)
                if asked:
                    os.environ[worker.TIME_BASELINE_ENV] = asked
                buffers[1] = buffers[2] = buffers[0]
                outputs = [o.torch_reference(*buffers)['O'] for _ in compiles]
                self.assertEqual([out is not plain.return_value for out in outputs], compiles)
                self.assertEqual(compiler.call_count, any(compiles))

    def test_reference_matches_a_plain_sum(self):
        """The formula written out for single rows: both ends of query blocks, the last one, and an empty list."""
        o = self.oracle
        case = dict(o.cases(0))['list_extremes']
        found = o.reference(case)['O']
        q, k, v = (case[n].astype('float64') for n in ('Q', 'K', 'V'))
        for i in (0, 127, 128, 255, 256, 3 * 128 + 5, 6 * 128, 7 * 128 + 127, 8 * 128, o.T - 1):
            m, h = i // 128, i % o.H
            blocks = case['BLOCK_INDICES'][case['BLOCK_OFFSETS'][m]:case['BLOCK_OFFSETS'][m + 1]].tolist()
            keys = [j for j in range(o.T) if j // 64 in blocks]
            with self.subTest(row=i, blocks=len(blocks)):
                if not blocks:
                    self.assertFalse(found[i].any())
                    continue
                s = np.array([q[i, h] @ k[j, h] / np.sqrt(128) for j in keys])
                p = np.exp(s - s.max())
                np.testing.assert_allclose(found[i, h], sum(w * v[j, h] for w, j in zip(p / p.sum(), keys)), rtol=1e-10)

    def test_cases_hold_what_they_are_made_for(self):
        o = self.oracle
        cases = dict(o.cases(0))
        lists = {name: o.block_lists(i['BLOCK_OFFSETS'], i['BLOCK_INDICES']) for name, i in cases.items()}
        lists['mixed'] = o.block_lists(*(o.numsim_case()[1][n] for n in ('BLOCK_OFFSETS', 'BLOCK_INDICES')))
        for name in ('list_extremes', 'mixed'):
            lengths = [len(x) for x in lists[name]]
            with self.subTest(case=name):
                self.assertEqual((lengths[0], lengths[4:6], lengths[3], lengths[-1]),
                                 (0, [0, 0], o.KN, 0 if name == 'list_extremes' else o.KN))
                self.assertLessEqual({0, 1, 2, 3, 4, 5, 6, 7}, set(lengths))
        self.assertEqual(sum(map(len, lists['random_peaked'])), o.CAP)  # BLOCK_INDICES is full
        # One listed token holds nearly all the weight, and it lies at an edge of the first, middle or last block.
        case = cases['list_edge_peaks']
        q, k = (case[n].astype('float64') for n in ('Q', 'K'))
        for m, blocks in enumerate(lists['list_edge_peaks']):
            keys = o.tokens(blocks)
            s = q[m * o.QB, 1] @ k[keys, 1].T * o.SCALE
            self.assertGreater(np.sort(s)[-1] - np.sort(s)[-2], 10)
            self.assertIn(keys[s.argmax()] % o.KB, (0, o.KB - 1, (o.T - 1) % o.KB))
        # Tokens beside a list score more than 200 log2 units above all of its own. With more than 64 query blocks, two
        # share a dimension and the later one takes a token that both want, so a few query blocks lose theirs.
        case = cases['unlisted_spikes']
        q, k = (case[n].astype('float64') for n in ('Q', 'K'))
        above = []
        for m, blocks in enumerate(lists['unlisted_spikes']):
            keys = o.tokens(blocks)
            near = np.setdiff1d(np.concatenate([keys - 1, keys + 1]), keys)
            near = near[(near >= 0) & (near < o.T)]
            s = q[m * o.QB, 1] @ k[:, 1].T * o.SCALE * LOG2E
            above.append(np.median(s[near]) - s[keys].max() > 200)
        self.assertGreaterEqual(np.mean(above), 1 if o.QN <= 64 else 0.95)

    def test_timed_case_has_the_same_lists_for_every_seed(self):
        o = self.oracle
        timed = [list(o.cases(seed))[-1] for seed in (0, 1)]
        self.assertEqual([name for name, _ in timed], ['negative_scores'] * 2)
        for buffer in ('BLOCK_OFFSETS', 'BLOCK_INDICES'):
            np.testing.assert_array_equal(timed[0][1][buffer], timed[1][1][buffer])
        self.assertFalse(np.array_equal(timed[0][1]['Q'], timed[1][1]['Q']))
        lengths = np.diff(timed[0][1]['BLOCK_OFFSETS'])
        self.assertEqual({'listed': lengths.sum(), 'lengths': (lengths.min(), lengths.max())}, self.TIMED)

    def test_zeros_are_valid_lists(self):
        """All-zero offsets are empty lists, and O is 0: the inputs of a check that runs on zeros."""
        o = self.oracle
        inputs = {name: np.zeros(shape, dtype=BF16 if dtype == 'bfloat16' else dtype)
                  for name, shape, dtype, role in o.BUFFERS if role == 'input'}
        inputs['BLOCK_INDICES'][:] = -1
        self.assertFalse(o.reference(inputs)['O'].any())

    def test_list_contract_is_enforced(self):
        o = self.oracle
        _, good = o.numsim_case()
        end = int(good['BLOCK_OFFSETS'][-1])
        full = int(good['BLOCK_OFFSETS'][3])
        for label, buffer, index, value in (
                ('first_offset_not_zero', 'BLOCK_OFFSETS', 0, 1), ('decreasing', 'BLOCK_OFFSETS', 5, 0),
                ('more_than_the_capacity', 'BLOCK_OFFSETS', o.QN, o.CAP + 1),
                ('repeated_block', 'BLOCK_INDICES', full + 1, 0), ('descending', 'BLOCK_INDICES', full, 5),
                ('block_out_of_range', 'BLOCK_INDICES', full + o.KN - 1, o.KN),
                ('listed_block_missing', 'BLOCK_INDICES', full, -1), ('padding_not_marked', 'BLOCK_INDICES', end, 0)):
            inputs = {**good, buffer: good[buffer].copy()}
            inputs[buffer][index] = value
            with self.subTest(contract=label), self.assertRaises(ValueError):
                o.reference(inputs)


class BlockSparseAttentionH4Tests(BlockSparseAttentionTests):
    """Lists of very different lengths: 8 of 64 blocks, 24 of 16 to 32 and 96 of 1 to 4."""
    SHAPE = 't16380_h4_d128'
    CALIBRATED = True
    TIMED = {'listed': 1317, 'lengths': (1, 64)}
    # The last key block lacks only 4 tokens here: too few to move the mean of a long list.
    REJECTED = {**BlockSparseAttentionTests.REJECTED,
                'missing_tokens_attended': ({'missing': 'zeros'}, ['negative_scores', 'list_extremes'])}


if __name__ == '__main__':
    unittest.main()
