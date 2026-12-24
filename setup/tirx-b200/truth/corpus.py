"""Small kernels with one planted, documented defect each, and the facts a message about them must agree with.

Each entry of CORPUS is a kernel and its facts:
  checks    {command: outcome} of the model's own checks (harness_check.py), outcome one of checks.OUTCOMES: what the
            check can truly say of the kernel, confirmed in the image (a checker that stops at a defect has no verdict)
  kind      the failure kind the kernel deserves: what a reader should call the defect
  sites     {role: text}: the statements the defect is about, each a text that is on exactly one line of the kernel
  barriers  {byte in shared memory: text}: the statement that initializes the mbarrier there
  cause     the defect in one sentence, for the cold reader's judge (cold_reader.py)
  says      regular expressions: facts that the message must hold, each once somewhere in it
  file      the kernel's file name, else kernel.py
  task      TIRX_TASK of the run, else TASK; an entry that is not the task's own is checked with --entry
Loops are not listed: checks.py reads them from the kernel's syntax tree. Defects, lines and barriers were written from
the kernels, not from the messages: a text that disagrees is a finding, not a reason to change them.
"""

TASK = 'mxfp8_quantize'

HEAD = '''import tirx_kernels.tirx_lite as txl


@txl.kernel()
def k(X: txl.Tensor((256,), "float32"), Y: txl.Tensor((256,), "float32")):
    txl.device_entry(launch=txl.cuda.LaunchConfig(grid=1, block=64))
    t = txl.thread_id()
    v = txl.local_scalar("float32")
'''
POOL = '''    pool = txl.smem_pool()
'''
CLEAN = dict(dump='passed', synccheck='passed', racecheck='passed', probe='passed')


def caught_by(check, outcome='failed'):
    """The outcomes when only `check` sees the defect."""
    names = ('dump', 'synccheck', 'racecheck')
    return {**{name: outcome if name == check else 'passed' for name in names}, 'probe': outcome}


# Both checks stop at the defect without a verdict: the checker does not count it as proof.
UNFINISHED = {'dump': 'passed', 'synccheck': 'no verdict', 'racecheck': 'no verdict', 'probe': 'no verdict'}

BARS = POOL + '''    buf = pool.alloc([64], "float32")
    bars = pool.alloc([6], "uint64", align=8)
'''
WAIT = '''    txl.ptx["cp.async.ca.shared.global"](buf.ptr_to([t]), X.ptr_to([t]), txl.uint32(4), txl.uint32(4))
    txl.ptx["cp.async.mbarrier.arrive.noinc.shared.b64"](bar.ptr_to([0]))
    txl.cuda.mbarrier_wait(bar.ptr_to([0]), 0)
    txl.ptx.ld.shared.f32(v, buf.ptr_to([63 - t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
'''


def one_bar(count):
    return POOL + f'''    buf = pool.alloc([64], "float32")
    bar = pool.alloc([1], "uint64", align=8)
    with txl.if_(t == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32({count}))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()
'''


CORPUS = {
    'correct': dict(
        source=HEAD + one_bar(64) + WAIT, checks=CLEAN, kind=None, cause='The kernel is correct.'),
    # The checker's own fault: its simulator does not build for a pool that allocates nothing.
    'correct_empty_pool': dict(
        source=HEAD + POOL + '''    txl.ptx.ld.global_.f32(v, X.ptr_to([t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks=UNFINISHED, kind=None, cause='The kernel is correct.'),
    'race_no_barrier': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([64], "float32")
    txl.ptx.ld.global_.f32(v, X.ptr_to([t]))
    txl.ptx.st.shared.f32(buf.ptr_to([t]), v)
    txl.ptx.ld.shared.f32(v, buf.ptr_to([63 - t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks=caught_by('racecheck'), kind='data_race',
        sites={'write': 'st.shared.f32', 'read': 'ld.shared.f32'},
        cause='A thread reads a shared-memory element that another thread stores, with no barrier between them.'),
    # Message branch 2 got this wrong: "in no loop" for an access inside a Python for.
    'race_python_loop': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([128], "float32")
    for half in range(2):
        txl.ptx.ld.global_.f32(v, X.ptr_to([64 * half + t]))
        txl.ptx.st.shared.f32(buf.ptr_to([64 * half + t]), v)
    with txl.serial(2) as i:
        txl.ptx.ld.shared.f32(v, buf.ptr_to([64 * i + 63 - t]))
        txl.ptx.st.global_.f32(Y.ptr_to([64 * i + t]), v)
''', checks=caught_by('racecheck'), kind='data_race',
        sites={'write': 'st.shared.f32', 'read': 'ld.shared.f32'},
        cause='The stores in the Python loop and the loads in the txl loop have no barrier between them.'),
    'race_both_loops': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([64], "float32")
    for half in range(2):
        with txl.serial(2) as i:
            txl.ptx.ld.shared.f32(v, buf.ptr_to([63 - t]))
            txl.ptx.st.global_.f32(Y.ptr_to([128 * half + 64 * i + t]), v)
            txl.cuda.cta_sync()
            txl.ptx.st.shared.f32(buf.ptr_to([t]), v)
''', checks=caught_by('racecheck'), kind='data_race',
        sites={'write': 'st.shared.f32', 'read': 'ld.shared.f32'},
        cause='The store that ends one pass and the load that starts the next have no barrier between them.'),
    'race_in_helper': dict(
        source='''import tirx_kernels.tirx_lite as txl


def put(buf, t, v):
    txl.ptx.st.shared.f32(buf.ptr_to([t]), v)


''' + HEAD.split('\n\n\n', 1)[1] + POOL + '''    buf = pool.alloc([64], "float32")
    txl.ptx.ld.global_.f32(v, X.ptr_to([t]))
    put(buf, t, v)
    txl.ptx.ld.shared.f32(v, buf.ptr_to([63 - t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks=caught_by('racecheck'), kind='data_race',
        sites={'write': 'st.shared.f32', 'read': 'ld.shared.f32'}, says=[r'called from kernel\.py:16\b'],
        cause='The store in the helper and the load after its call have no barrier between them.'),
    # Two calls reach one statement: a text that names the statement once hides one of the two accesses.
    'race_between_two_calls': dict(
        source='''import tirx_kernels.tirx_lite as txl


def put(buf, t, v):
    txl.ptx.st.shared.f32(buf.ptr_to([t]), v)


''' + HEAD.split('\n\n\n', 1)[1] + POOL + '''    buf = pool.alloc([64], "float32")
    txl.ptx.ld.global_.f32(v, X.ptr_to([t]))
    put(buf, t, v)
    put(buf, 63 - t, v)
    txl.cuda.cta_sync()
    txl.ptx.ld.shared.f32(v, buf.ptr_to([t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks=caught_by('racecheck'), kind='data_race',
        sites={'write': 'st.shared.f32', 'first call': '    put(buf, t, v)', 'second call': 'put(buf, 63 - t, v)'},
        cause='The two calls of the helper write the same element from two threads, with no barrier between them.'),
    'race_copy_not_waited': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([64], "float32")
    txl.ptx["cp.async.ca.shared.global"](buf.ptr_to([t]), X.ptr_to([t]), txl.uint32(4), txl.uint32(4))
    txl.ptx.cp.async_.commit_group()
    txl.cuda.cta_sync()
    txl.ptx.ld.shared.f32(v, buf.ptr_to([63 - t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks=caught_by('racecheck'), kind='data_race',
        sites={'write': 'cp.async.ca.shared.global', 'read': 'ld.shared.f32'}, says=[r'complet'],
        cause='The load does not wait until the cp.async copies have completed; the barrier orders only their issue.'),
    'copy_not_committed': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([64], "float32")
    txl.ptx["cp.async.ca.shared.global"](buf.ptr_to([t]), X.ptr_to([t]), txl.uint32(4), txl.uint32(4))
    txl.cuda.cta_sync()
''', checks=UNFINISHED, kind='uncommitted_copy', sites={'copy': 'cp.async.ca.shared.global'}, says=[r'uncommitted'],
        cause='The cp.async copies are never committed or waited for before the kernel ends.'),
    # The same kernel as race_no_barrier in a file with another name: the texts name the file that was checked.
    'race_in_kernel2': dict(
        file='kernel2.py', source=HEAD + POOL + '''    buf = pool.alloc([64], "float32")
    txl.ptx.ld.global_.f32(v, X.ptr_to([t]))
    txl.ptx.st.shared.f32(buf.ptr_to([t]), v)
    txl.ptx.ld.shared.f32(v, buf.ptr_to([63 - t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks=caught_by('racecheck'), kind='data_race',
        sites={'write': 'st.shared.f32', 'read': 'ld.shared.f32'},
        cause='A thread reads a shared-memory element that another thread stores, with no barrier between them.'),
    'race_same_statement': dict(
        source=HEAD + '''    txl.ptx.ld.global_.f32(v, X.ptr_to([t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t // 32]), v)
''', checks=caught_by('racecheck'), kind='data_race', sites={'write': 'st.global_.f32'},
        cause='32 threads write the same element of Y with one statement.'),
    'deadlock_count_too_high': dict(
        source=HEAD + one_bar(65) + WAIT, checks=UNFINISHED,
        kind='deadlock', sites={'wait': 'mbarrier_wait'}, barriers={256: 'mbarrier.init'}, says=[r'64 of 65 arrivals'],
        cause='The mbarrier is initialized for 65 arrivals and only 64 threads arrive, so every thread waits forever.'),
    'barrier_count_too_low': dict(
        source=HEAD + one_bar(32) + WAIT, checks=UNFINISHED,
        kind='too_many_arrivals', sites={'arrive': 'mbarrier.arrive'}, barriers={256: 'mbarrier.init'},
        says=[r'expected 32|uint32\(32\)'], cause='64 threads arrive on an mbarrier that is initialized for 32 arrivals.'),
    # Message branch 4 got this wrong: both statements named for each of the six barriers.
    'deadlock_two_init_loops': dict(
        source=HEAD + BARS + '''    with txl.if_(t == 0), txl.then_():
        with txl.serial(2) as i:
            txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([i]), txl.uint32(64))
        with txl.serial(2, 6) as j:
            txl.ptx.mbarrier.init.shared.b64(bars.ptr_to([j]), txl.uint32(1))
        txl.ptx.fence.mbarrier_init.release.cluster()
    txl.cuda.cta_sync()
    txl.cuda.mbarrier_wait(bars.ptr_to([3]), 0)
    txl.ptx.st.shared.f32(buf.ptr_to([t]), v)
''', checks=UNFINISHED, kind='deadlock',
        sites={'wait': 'mbarrier_wait'}, barriers={256 + 24: 'bars.ptr_to([j])'}, says=[r'0 of 1 arrivals'],
        cause='Nothing ever arrives on element 3 of bars, so every thread waits forever.'),
    'barrier_initialized_twice': dict(
        source=HEAD + one_bar(64) + '''    with txl.if_(t == 0), txl.then_():
        txl.ptx.mbarrier.init.shared.b64(bar.ptr_to([0]), txl.uint32(8 * 8))
    txl.cuda.cta_sync()
''' + WAIT, checks={**caught_by('synccheck'), 'racecheck': 'failed'}, kind='mbarrier_reinit_without_inval',
        sites={'init': 'txl.uint32(8 * 8)'}, barriers={256: 'txl.uint32(64)'},
        cause='The mbarrier is initialized a second time without mbarrier.inval.'),
    'barrier_in_a_branch': dict(
        source=HEAD + '''    with txl.if_(t < 32), txl.then_():
        txl.cuda.cta_sync()
    txl.ptx.ld.global_.f32(v, X.ptr_to([t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks=UNFINISHED, kind='deadlock',
        sites={'wait': 'cta_sync'}, says=[r'32 of 64'],
        cause='Only half of the threads reach the barrier, so they wait forever.'),
    'out_of_bounds_global': dict(
        source=HEAD + '''    txl.ptx.ld.global_.f32(v, X.ptr_to([t + 256]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks={**caught_by('synccheck'), 'racecheck': 'failed'}, kind='oob', sites={'read': 'ld.global_.f32'},
        cause='The load reads X past its 256 elements.'),
    'allocated_after_commit': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([64], "float32")
    pool.commit()
    late = pool.alloc([64], "float32")
    txl.ptx.st.shared.f32(late.ptr_to([t]), v)
''', checks={**caught_by('synccheck'), 'racecheck': 'failed'}, kind='oob', sites={'write': 'st.shared.f32'},
        says=[r'late = pool\.alloc'], cause='late is allocated after pool.commit(), so it lies outside the shared memory.'),
    'misaligned_store': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([256], "float32", align=16)
    txl.ptx.st.shared.v4.f32(buf.ptr_to([(4 * t + 1) % 252]), v, v, v, v)
''', checks={**caught_by('synccheck'), 'racecheck': 'failed'}, kind='misaligned', sites={'write': 'st.shared.v4'},
        says=[r'16-byte align'], cause='A 16-byte vector store goes to an address that is only 4-byte aligned.'),
    'uninitialized_read': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([64], "float32")
    txl.ptx.ld.shared.f32(v, buf.ptr_to([t]))
    txl.ptx.st.global_.f32(Y.ptr_to([t]), v)
''', checks=CLEAN, kind='uninitialized_read', sites={'read': 'ld.shared.f32'},
        cause='The load reads shared memory that nothing has written.'),
    'unknown_name': dict(
        source=HEAD + '''    txl.cuda.cta_synch()
''', checks=dict.fromkeys(CLEAN, 'failed'), kind='trace_error', sites={'error': 'cta_synch'}, says=[r'cta_synch\b'],
        cause='txl.cuda has no cta_synch.'),
    'unknown_instruction': dict(
        source=HEAD + '''    txl.ptx.ld.global_.v3.f32(v, v, v, X.ptr_to([t]))
''', checks=dict.fromkeys(CLEAN, 'failed'), kind='trace_error', sites={'error': 'ld.global_.v3'},
        cause='PTX has no ld.global.v3: a vector load has 2 or 4 elements.'),
    # The rule and its remedy stand behind a long introduction: a cut text loses them.
    'item_assignment': dict(
        source=HEAD + POOL + '''    buf = pool.alloc([64], "float32")
    buf[t] = v
''', checks=dict.fromkeys(CLEAN, 'failed'), kind='trace_error', sites={'error': 'buf[t] = v'},
        says=[r'txl\.assign for \w+ \w+|txl\.assign\('], cause='A buffer element is assigned with Python item assignment.'),
    'syntax_error': dict(
        source=HEAD + '''    txl.cuda.cta_sync(
''', checks=dict.fromkeys(CLEAN, 'failed'), kind='source_contract', sites={'error': 'cta_sync('},
        cause='The parenthesis of cta_sync( is never closed.'),
    'refused_import': dict(
        source='import subprocess\n' + HEAD + '    txl.cuda.cta_sync()\n', checks=dict.fromkeys(CLEAN, 'failed'),
        kind='source_contract', sites={'error': 'import subprocess'}, says=[r'subprocess'],
        cause='The source rules do not allow importing subprocess.'),
    # After the kernel of setup/tirx-b200/test_rc0.py and its unsupported form (test_checker_diagnostics.py), at the task's size.
    'wrong_output': dict(
        source='''from tvm_tirx.script import tirx as T
@T.function
def gemm(A: T.Tensor((128,128), "bfloat16"), B: T.Tensor((128,128), "bfloat16"), C: T.Tensor((128,128), "bfloat16")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=128, block=128))
    b, t = T.cuda.block_idx("x"), T.cuda.thread_idx("x")
    C[b,t] = A[b,t]
''', task='gemm', checks={**CLEAN, 'numsim': 'failed', 'probe': 'failed'}, kind='numerical_mismatch',
        cause='The kernel copies A to C and does not multiply.'),
    'unsupported_vector_loop': dict(
        source='''from tvm_tirx.script import tirx as T
@T.function
def gemm(A: T.Tensor((128,128), "bfloat16"), B: T.Tensor((128,128), "bfloat16"), C: T.Tensor((128,128), "bfloat16")):
    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=32))
    t = T.cuda.thread_idx("x")
    s = T.alloc_shared((64,), "bfloat16")
    for j in T.vectorized(2):
        s[t*2+j] = s[t*2+j+1]
''', task='gemm', checks={'synccheck': 'no verdict', 'racecheck': 'no verdict'}, kind='checker_unsupported',
        cause='The checker does not support a vectorized loop that reads and writes one buffer.'),
}
