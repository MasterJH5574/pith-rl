"""CPU source-boundary tests; real GPU tests live in smoke_b200."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from .performance_reward import COMPILER, DEVICE

BASE=Path(__file__).resolve().parents[2]/'setup/tirx-b200'
REFERENCE=(BASE/'native_reference.py').read_text()
spec=importlib.util.spec_from_file_location('exploration_contract',BASE/'exploration_contract.py')
exploration=importlib.util.module_from_spec(spec);spec.loader.exec_module(exploration)

def setUpModule():
 # kcoral_slot() takes its request slots under the required TIRX_RL_RUNTIME.
 import tempfile
 global SLOTS, ENVIRONMENT
 SLOTS=tempfile.TemporaryDirectory()
 ENVIRONMENT=patch.dict('os.environ',{'TIRX_RL_RUNTIME':SLOTS.name});ENVIRONMENT.start()

def tearDownModule():
 ENVIRONMENT.stop();SLOTS.cleanup()

ARTIFACTS={'prepare.json':b'{"identity": {}}','candidate.so':b'candidate'}

def ready_build(files,artifacts=ARTIFACTS):
 """What our build returns when the worker's prepare step exported its libraries."""
 import hashlib
 return {'exit_code':0,'timed_out':False,'truncated':False,'stdout':'{"prepared": true}\n','stderr':'',
         'artifacts':dict(artifacts),'artifact_sha256':{k:hashlib.sha256(v).hexdigest() for k,v in artifacts.items()},
         'source_hashes':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()},
         'worker_cpu_seconds':{'user':5.0,'system':0.5},'wall_seconds':7.0,'large_compile':False}

DIGESTS=ready_build({})['artifact_sha256']

def judge_hashes(evaluator,source):
 """The source hashes the judge reports: our trusted files, the candidate and the measure launcher."""
 import hashlib
 return {**evaluator.hashes,'kernel.py':hashlib.sha256(source.encode()).hexdigest(),
         'measure_launcher.py':hashlib.sha256(evaluator.launcher.encode()).hexdigest(),
         'staged_measure.py':hashlib.sha256(evaluator.staged.encode()).hexdigest()}

def make_evaluator(directory,**kwargs):
 from .kcoral_evaluator import KcoralEvaluator
 return KcoralEvaluator(Path(directory)/'gpu',execution_runtime={'backend':'docker'},image='test-image',**kwargs)

def evaluate(evaluator,source,stem,large_compile=False,build=ready_build,record_proof=True):
 """One evaluation with our sandboxed build replaced by build(files)."""
 import asyncio
 async def fake(runtime,image,task,files,entry,*,large_compile=False,log_dir=None):
  return build(files)
 with patch('examples.tirx_agent.kcoral_evaluator.build_judge_artifacts',side_effect=fake) as builder:
  try:
   return asyncio.run(evaluator._evaluate(source,stem,large_compile,record_proof))
  finally:
   evaluate.builds=builder.call_count

class B200SourceTests(unittest.TestCase):
 def test_public_factory_import_and_copy_are_not_submissions(self):
  import sys
  spec=importlib.util.spec_from_file_location('factory_contract',BASE/'factory_contract.py')
  factory=importlib.util.module_from_spec(spec);spec.loader.exec_module(factory)
  self.assertFalse(hasattr(factory,'factory_shape'))
  wrapper="from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel\ngemm = make_kernel('bf16',128,128,128)\n"
  alias="import tirx_kernels.gemm.fp16_bf16_gemm as public\ngemm = public.make_kernel('bf16',128,128,128)\n"
  copy=(BASE/'zoo_reference.py').read_text()+"\ngemm=make_kernel('bf16',128,128,128)\n"
  with patch.dict(sys.modules,{'exploration_contract':exploration}):
   for source in (wrapper,wrapper+'__all__ = ["gemm"]\n',alias,copy):
    with self.subTest(source=source[:60]),self.assertRaises(ValueError):factory.validate(source)
   # The GEMM control is a native kernel under the same contract.
   factory.validate((BASE/'rl/controls/gemm.py').read_text())

 def test_native_factory_accepts_host_encoding_but_rejects_host_escape(self):
  import sys
  spec=importlib.util.spec_from_file_location('factory_contract',BASE/'factory_contract.py')
  factory=importlib.util.module_from_spec(spec);spec.loader.exec_module(factory)
  source="""import tirx_kernels.tirx_lite as txl
def make_kernel():
    def host_prelude(params):
        descriptor = txl.stack_alloca('tensormap', 1)
        txl.call_packed('runtime.cuTensorMapEncodeTiled', descriptor, 'bfloat16', 2, params['A'].data)
        return descriptor
    def device(A, B, C, *, host):
        txl.ptx.tcgen05.wait__ld.sync.aligned()
    device.__annotations__ = {'A': txl.gptr[txl.bf16, (128,128)]}
    return txl.kernel(warps=4, host_prelude=host_prelude)(device)
gemm = make_kernel()
"""
  with patch.dict(sys.modules, {'exploration_contract': exploration}):
   factory.validate(source)
   factory.validate(source+"__all__ = ['gemm', 'make_kernel']\n")
   factory.validate(REFERENCE+"\n__all__ = ['gemm']\n")
   for attack in [source.replace('runtime.cuTensorMapEncodeTiled','evil'),
                  source+"\nopen('/tmp/out','w')\n",
                  source.replace('device.__annotations__', 'txl.__annotations__'),
                  source.replace('return descriptor', "return __import__('os')"),
                  source.replace('return descriptor', 'return txl.compile(descriptor)'),
                  source.replace('return descriptor', 'return txl.call_packed')]:
    with self.subTest(attack=attack),self.assertRaises(ValueError):factory.validate(attack)

 def test_idle_guard_allows_driver_overhead_but_rejects_jobs(self):
  spec=importlib.util.spec_from_file_location('idle_guard',BASE/'check_idle.py')
  idle=importlib.util.module_from_spec(spec);spec.loader.exec_module(idle)
  with patch.object(idle.subprocess,'check_output',side_effect=['GPU-test, NVIDIA B200, 4, 0\n','']):
   self.assertEqual(idle.check('GPU-test')['memory_used_mib'],4)
  for memory,utilization,processes in [(17,0,''),(4,1,''),(4,0,'GPU-test, 1234\n')]:
   with self.subTest(memory=memory,utilization=utilization,processes=processes):
    with patch.object(idle.subprocess,'check_output',side_effect=[f'GPU-test, NVIDIA B200, {memory}, {utilization}\n',processes]):
     with self.assertRaises(RuntimeError):idle.check('GPU-test')
 def test_exploration_does_not_prescribe_starter_structure(self):
  exploration.validate(REFERENCE.replace('ko','stage').replace('tid','thread'))
  # Missing synchronization is a harness finding, not a hardcoded AST schedule.
  exploration.validate(REFERENCE.replace('        T.cuda.mbarrier_wait(bar.ptr_to([0]), ko % 2)\n',''))
  exploration.validate('''import tirx_kernels.tirx_lite as txl
@txl.kernel(warps=4, arch="sm_100a", grid=1)
def gemm(A: txl.gptr(txl.bf16), B: txl.gptr(txl.bf16), C: txl.gptr(txl.bf16)):
    a_desc, a_off = tile.encode(major="k", mma_k=16)
    _offset = a_off(0)
''')
 def test_exploration_rejects_host_operations(self):
  attacks=[REFERENCE.replace('    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))','    import os\n    T.device_entry()'),
           REFERENCE.replace('    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))',"    open('/opt/trusted/gemm_worker.py', 'w')"),
           REFERENCE.replace('    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))',"    T.call_extern('int32', 'system', 'id')")]
  for source in attacks:
   with self.assertRaises(ValueError): exploration.validate(source)
 def test_reused_dsl_helpers_keep_the_same_authoring_boundary(self):
  source='''import tirx_kernels.tirx_lite as txl
def elected():
    return txl.cuda.elect_sync() != txl.uint32(0)
@txl.kernel(warps=4, arch="sm_100a", grid=1)
def gemm(A: txl.gptr(txl.bf16), B: txl.gptr(txl.bf16), C: txl.gptr(txl.bf16)):
    def wait_for_load():
        txl.ptx.tcgen05.wait__ld.sync.aligned()
    registers = [txl.uint32(i) for i in range(4)]
    with txl.If(elected()), txl.Then():
        wait_for_load()
'''
  exploration.validate(source)
  attacks=[source.replace('return txl.cuda.elect_sync() != txl.uint32(0)', "return open('/opt/trusted/gemm_worker.py').read()"),
           source.replace('        wait_for_load()', '        A[0] = txl.bfloat16(0)'),
           source.replace('def elected():', 'def gemm():')]
  for attack in attacks:
   with self.subTest(source=attack),self.assertRaises(ValueError): exploration.validate(attack)
  # A decorated helper, a parameter or loop variable named like an import: ordinary Python, no route.
  for accepted in (source.replace('def elected():', '@txl.kernel\ndef elected():'),
                   source.replace('def elected():', 'def elected(txl=txl):'), source.replace('for i in range(4)', 'for T in range(4)')):
   exploration.validate(accepted)
 def test_qwen_xml_tool_calls(self):
  from .core import parse_action
  command="cat <<'PY' > /workspace/kernel.py\nx = 1 < 2\nPY"
  text='<tool_call>\n<function=run_command>\n<parameter=command>\n'+command+'\n</parameter>\n</function>\n</tool_call>'
  self.assertEqual(parse_action(text),('run_command',{'command':command}))
  self.assertEqual(parse_action('<tool_call><function=evaluate></function></tool_call>'),('evaluate',{}))
  with self.assertRaises(ValueError): parse_action(text+text)
class CheckerFeedbackTests(unittest.IsolatedAsyncioTestCase):
 def test_a_shape_without_a_calibration_times_the_baseline_its_legacy_score_needs(self):
  import ast, inspect, tempfile
  from . import explore_b200
  from .core import compute_reward
  with self.assertRaises(KeyError): compute_reward({'correct':True,'latency_ms':1.})
  self.assertEqual(compute_reward({'correct':True,'latency_ms':1.,'baseline_ms':2.}),2.)
  calls=[n for n in ast.walk(ast.parse(inspect.getsource(explore_b200))) if isinstance(n,ast.Call)
         and getattr(n.func,'id',None)=='CheckedEvaluator']
  self.assertEqual([{k.arg:getattr(k.value,'value',None) for k in c.keywords}['time_baseline'] for c in calls],[True])
  with tempfile.TemporaryDirectory() as root:
   for options,expected in (({'time_baseline':True},True),({},False)):
    self.assertEqual(explore_b200.CheckedEvaluator(Path(root)/str(expected),'test-image','http://unused',size=1024,
                                                   **options).gpu.time_baseline,expected)
 async def test_blocked_cpu_check_preserves_cause_without_claiming_numerical_failure(self):
  import hashlib, json, subprocess, tempfile
  from unittest.mock import AsyncMock
  from .explore_b200 import CheckedEvaluator
  source = "candidate source"
  digest = hashlib.sha256(source.encode()).hexdigest()
  for kind, verdict in [('checker_unsupported','incomplete'), ('checker_findings','error')]:
   with self.subTest(kind=kind), tempfile.TemporaryDirectory() as root:
    evaluator = CheckedEvaluator(Path(root),'test-image','http://unused')
    evaluator.gpu = AsyncMock(return_value={'correct':True,'eligible':True,'latency_ms':1.0})
    checks = {name: {'source_sha256':digest, 'tool':name,
              'stage':name, 'failure_kind':kind, 'error':'specific feedback',
              'report':{'verdict':verdict}} for name in ('synccheck','racecheck')}
    completed = subprocess.CompletedProcess([],0,json.dumps(checks),'')
    with patch('examples.tirx_agent.checked_evaluator.subprocess.run',return_value=completed):
     report = await evaluator(source,{})
    self.assertEqual(report['failure_kind'],kind)
    self.assertIsNone(report['numerically_correct'])
    self.assertEqual(report['cpu_checks']['synccheck']['error'],'specific feedback')
    self.assertNotIn('next_step', report)
    # An unsupported check goes on to the GPU tests; their pass leaves it ungraded. A finding does not.
    self.assertEqual(evaluator.gpu.await_count, int(kind == 'checker_unsupported'))
    self.assertEqual('gpu_unchecked_pass' in report, kind == 'checker_unsupported')
    self.assertFalse(report['correct'])

 async def test_large_compile_requires_evidence_from_clean_cpu_checks_including_cache(self):
  import hashlib, json, subprocess, tempfile
  from unittest.mock import AsyncMock, call
  from .checked_evaluator import CheckedEvaluator
  for loops in (0,2):
   with self.subTest(loops=loops), tempfile.TemporaryDirectory() as root:
    e=CheckedEvaluator(Path(root),'test-image','http://unused')
    e.gpu=AsyncMock(side_effect=[{},{}])
    src='kernel'; sha=hashlib.sha256(src.encode()).hexdigest()
    checks={n:{'source_sha256':sha,'tool':n,'report':{'verdict':'clean',
                'analysis_normalization':{'verified_refolded_loops':loops}}} for n in ('synccheck','racecheck')}
    metadata={'large_compile':True}
    with patch('examples.tirx_agent.checked_evaluator.subprocess.run',
               return_value=subprocess.CompletedProcess([],0,json.dumps(checks),'')) as cpu:
     await e(src,metadata)
     await e(src,metadata)
    cpu.assert_called_once()
    expected=call(src,metadata,large_compile=True) if loops else call(src,metadata)
    self.assertEqual(e.gpu.await_args_list,[expected,expected])

 async def test_cpu_timeout_never_reaches_gpu(self):
  import subprocess, tempfile
  from unittest.mock import AsyncMock
  from .explore_b200 import CheckedEvaluator
  with tempfile.TemporaryDirectory() as root:
   evaluator = CheckedEvaluator(Path(root),'test-image','http://unused')
   evaluator.gpu = AsyncMock(return_value={'correct':True,'eligible':True,'latency_ms':1.0})
   with patch('examples.tirx_agent.checked_evaluator.subprocess.run',side_effect=subprocess.TimeoutExpired('docker',620)) as cpu:
    report = await evaluator('source',{})
   # A timeout at the budget runs the same bytes once more with the escalated resources; a second
   # timeout there is the overrun, and nothing runs them again.
   self.assertEqual(cpu.call_count,2)
   argv=[c.args[0] for c in cpu.call_args_list]
   self.assertIn('--cpus=4',argv[0]); self.assertIn('timeout -k 2 600 python',argv[0][-1])
   self.assertIn('--cpus=8',argv[1]); self.assertIn('timeout -k 2 1800 python',argv[1][-1])
   self.assertEqual(cpu.call_args_list[1].kwargs['timeout'],1820)
   self.assertEqual(report['failure_kind'],'cpu_check_budget_exceeded')
   self.assertEqual(report['budget_seconds'],1800)
   self.assertEqual([t['attempt'] for t in report['cpu_check_timeouts']],['preflight-001','preflight-001-escalated'])
   self.assertEqual(report['cpu_gate_escalated']['first_attempt']['cpu_gate_time']['limit_seconds'],600)
   self.assertTrue((Path(root)/'preflight-001.json').exists())
   self.assertTrue((Path(root)/'preflight-001-escalated.stderr').exists())
   self.assertIsNone(report['numerically_correct'])
   self.assertFalse((Path(root)/'preflight-001-retry1.stderr').exists())
   # The overrun goes on to the GPU tests; their pass leaves the candidate ungraded.
   evaluator.gpu.assert_awaited_once()
   self.assertFalse(report['correct'])
   self.assertTrue(report['gpu_unchecked_pass']['correct'])
   # The overrun is the checker's cost, not a verdict on the kernel: not graded, like one timeout.
   from .performance_reward import failure_credit
   self.assertIsNone(failure_credit(report))
   self.assertEqual(failure_credit({'failure_kind':'cpu_check_timeout'}),None)
   self.assertNotIn('next_step', report)
   # The same bytes again: the recorded overrun, without another run.
   with patch('examples.tirx_agent.checked_evaluator.subprocess.run') as cpu:
    again = await evaluator('source',{})
   cpu.assert_not_called()
   self.assertEqual((again['failure_kind'], again['cpu_checks_reused_from']), ('cpu_check_budget_exceeded', 'preflight-001'))
   self.assertTrue((Path(root)/'preflight-002.json').exists())

 async def test_a_wrong_result_after_a_cpu_gate_out_of_memory_fails_the_candidate(self):
  import subprocess, tempfile
  from unittest.mock import AsyncMock
  from .checked_evaluator import CheckedEvaluator
  from .performance_reward import failure_credit
  oom=subprocess.CompletedProcess(['docker'],1,stdout='',stderr='Traceback (most recent call last):\nMemoryError\n')
  with tempfile.TemporaryDirectory() as root:
   e=CheckedEvaluator(Path(root),'test-image','http://unused')
   e.gpu=AsyncMock(return_value={'correct':False,'eligible':False,'numerically_correct':False,'failure_kind':'correctness'})
   with patch('examples.tirx_agent.checked_evaluator.subprocess.run',side_effect=[oom]) as cpu:
    report=await e('source',{})
   self.assertEqual(cpu.call_count,1)
   # The candidate goes on to the GPU tests: a wrong result there fails it.
   e.gpu.assert_awaited_once()
   self.assertEqual(report['failure_kind'],'correctness')
   self.assertEqual(report['cpu_gate_unfinished']['failure_kind'],'cpu_check_memory_exceeded')
   self.assertEqual(failure_credit(report),-1.)

 async def test_single_cpu_timeout_escalates_and_grades(self):
  import hashlib, json, subprocess, tempfile
  from unittest.mock import AsyncMock
  from .checked_evaluator import CheckedEvaluator
  with tempfile.TemporaryDirectory() as root:
   e=CheckedEvaluator(Path(root),'test-image','http://unused')
   e.gpu=AsyncMock(return_value={'correct':True})
   src='kernel'; sha=hashlib.sha256(src.encode()).hexdigest()
   checks={n:{'source_sha256':sha,'tool':n,'report':{'verdict':'clean'}} for n in ('synccheck','racecheck')}
   with patch('examples.tirx_agent.checked_evaluator.subprocess.run',
              side_effect=[subprocess.TimeoutExpired('docker',620),
                           subprocess.CompletedProcess([],0,json.dumps(checks),'')]) as cpu:
    report = await e(src,{})
   # The escalated run's clean verdict is the candidate's: it reaches the GPU as any clean gate does.
   self.assertEqual(cpu.call_count,2)
   self.assertTrue(report['correct'])
   e.gpu.assert_awaited_once()
   self.assertNotIn('cpu_check_timeouts',report)
   escalated=report['cpu_gate_escalated']
   self.assertEqual((escalated['cpus'],escalated['limit_seconds'],escalated['attempt'],escalated['first_attempt']['attempt']),
                    (8,1800,'preflight-001-escalated','preflight-001'))
   self.assertEqual(report['cpu_gate_time']['limit_seconds'],1800)
   self.assertEqual(json.loads((Path(root)/'preflight-001.json').read_text())['cpu_gate_escalated'],escalated)

class GpuFaultFeedbackTests(unittest.TestCase):
 def test_worker_version_drift_is_rejected_even_if_health_is_current(self):
  import hashlib, json, tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator, EvaluationInfrastructureError
  with tempfile.TemporaryDirectory() as root:
   evaluator=make_evaluator(root)
   src='candidate'; digest=hashlib.sha256(src.encode()).hexdigest()
   report={'sha256':digest,'task_id':evaluator.task_id,'correct':True,'eligible':True,
           'numerically_correct':True,'failure_kind':None,'latency_ms':0.1,'candidate_samples_ms':[0.1],
           'compiler_version':'0.1.0rc3','reference_sha256':evaluator.hashes[evaluator.reference_name]}
   client=MagicMock();client.__enter__.return_value=client
   client.health.return_value={'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},
       'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
   envelope={'exit_code':0,'stdout':json.dumps(report),'stderr':'',
             'source_hashes':judge_hashes(evaluator,src),
             'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
   Result=make_dataclass('Result',['status','results','request_id'])
   client.execute.return_value=Result('COMPLETED',{'evaluation':envelope},'test')
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    with self.assertRaisesRegex(EvaluationInfrastructureError,'Worker compiler changed'):
     evaluate(evaluator,src,Path(root)/'evaluation')

 def test_cpu_budget_exhaustion_remains_ungraded_on_recorded_worker_response(self):
  import hashlib,tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator
  from .performance_reward import failure_credit
  with tempfile.TemporaryDirectory() as root:
   evaluator=make_evaluator(root)
   src='candidate'; digest=hashlib.sha256(src.encode()).hexdigest()
   client=MagicMock(); client.__enter__.return_value=client
   client.health.return_value={'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
   envelope={'exit_code':152,'stdout':'','stderr':'','source_hashes':judge_hashes(evaluator,src),'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
   result=make_dataclass('Result',['status','results','request_id'])
   client.execute.return_value=result('COMPLETED',{'evaluation':envelope},'test')
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    r=evaluate(evaluator,src,Path(root)/'evaluation',True)
   self.assertEqual(r['failure_kind'],'gpu_worker_cpu_limit')
   self.assertIsNone(r['numerically_correct'])
   self.assertIsNone(failure_credit(r))

 def test_worker_kills_repeat_identical_request_with_evidence(self):
  import hashlib, tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator, EvaluationInfrastructureError
  from .performance_reward import failure_credit
  Result=make_dataclass('Result',['status','results','request_id'])
  def run(codes):
   root=tempfile.mkdtemp();evaluator=make_evaluator(root);src='candidate'
   hashes=judge_hashes(evaluator,src)
   client=MagicMock();client.__enter__.return_value=client
   client.health.return_value={'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
   client.execute.side_effect=[Result('COMPLETED',{'evaluation':{'exit_code':c,'stdout':'','stderr':'boom','source_hashes':hashes,
       'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}},f'r{i}') for i,c in enumerate(codes)]
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    try:
     return client,root,evaluate(evaluator,src,Path(root)/'evaluation')
    except EvaluationInfrastructureError as error:
     return client,root,error
  client,root,r=run([137,152,137])
  self.assertEqual(client.execute.call_count,3)
  self.assertEqual(r['failure_kind'],'gpu_worker_killed');self.assertIsNone(failure_credit(r))
  self.assertEqual([k['exit_code'] for k in r['worker_kill_retries']],[137,152])
  self.assertTrue((Path(root)/'evaluation-retry2.service.json').exists())
  client,root,r=run([137,134])
  self.assertIsInstance(r,EvaluationInfrastructureError)
  self.assertEqual(client.execute.call_count,2)

 def test_worker_kill_reports_user_and_system_cpu(self):
  import hashlib, tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator
  Result=make_dataclass('Result',['status','results','request_id'])
  for cpu, pressure in [({'user':6.2,'system':84.6},True), ({'user':91.0,'system':0.4},False), (None,False)]:
   with tempfile.TemporaryDirectory() as root:
    evaluator=make_evaluator(root);src='candidate'
    hashes=judge_hashes(evaluator,src)
    envelope={'exit_code':152,'stdout':'','stderr':'','source_hashes':hashes,
              'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
    if cpu: envelope['worker_cpu_seconds']=cpu
    client=MagicMock();client.__enter__.return_value=client
    client.health.return_value={'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
    client.execute.return_value=Result('COMPLETED',{'evaluation':envelope},'r')
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     r=evaluate(evaluator,src,Path(root)/'evaluation')
    self.assertEqual(r['worker_cpu_seconds'],cpu)
    self.assertIs(r['host_pressure_suspected'],pressure)
    self.assertEqual([k['host_pressure_suspected'] for k in r['worker_kill_retries']],[pressure]*2)
    self.assertIsNone(r['numerically_correct'])

 def test_remote_executor_reports_sandbox_cpu_split(self):
  source=(Path(__file__).resolve().parents[2]/'setup/tirx-b200/remote_executor.py').read_text()
  self.assertIn("resource.getrusage(resource.RUSAGE_CHILDREN)", source)
  self.assertIn("'worker_cpu_seconds':cpu", source)

 def test_known_memory_fault_is_feedback_but_unknown_abort_still_raises(self):
  import hashlib, tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator, EvaluationInfrastructureError
  Result = make_dataclass('Result', ['status','results','request_id'])
  for error, tamper in [('cudaErrorMisalignedAddress (716)',False),
                         ('cudaErrorIllegalAddress (700)',False),
                         ('unexpected worker failure',False),
                         ('cudaErrorMisalignedAddress (716)',True)]:
   with self.subTest(error=error,tamper=tamper), tempfile.TemporaryDirectory() as root:
    evaluator = make_evaluator(root)
    source = 'candidate'
    envelope = {'exit_code':134,'stdout':'','stderr':error,
                'source_hashes':judge_hashes(evaluator,source),
                'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
    if tamper: envelope['source_hashes']['kernel.py']='wrong'
    client = MagicMock()
    client.__enter__.return_value = client
    client.health.return_value = {'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
    client.execute.return_value = Result('COMPLETED',{'evaluation':envelope},'request')
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     if tamper or error=='unexpected worker failure':
      with self.assertRaises(EvaluationInfrastructureError): evaluate(evaluator,source,Path(root)/'evaluation')
     else:
      report=evaluate(evaluator,source,Path(root)/'evaluation')
      self.assertEqual(report['failure_kind'],'gpu_runtime_error')
      self.assertFalse(report['correct'])
      self.assertIsNone(report['numerically_correct'])

 def test_execution_errors_are_the_kernels_the_gpus_or_run_again(self):
  # An exception while the worker runs the candidate: a CUDA error the kernel causes is graded,
  # a GPU or driver failure and an error of the evaluator's own code are not, and any other CUDA
  # error is run once more: the same error again is the kernel's, anything else is not graded.
  import hashlib, json, tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .performance_reward import failure_credit
  Result = make_dataclass('Result', ['status','results','request_id'])
  for errors, kind in [(['CUDA: an illegal memory access was encountered'], 'gpu_execution_error'),
                       (['CUDA: uncorrectable ECC error encountered'], 'gpu_environment_error'),
                       (["KeyError: 'Y'"], 'gpu_evaluator_error'),
                       (['CUDA error 999 at 0x7f00', 'CUDA error 999 at 0x7f80'], 'gpu_execution_error'),
                       (['CUDA error 999 at 0x7f00', None], 'gpu_execution_unconfirmed')]:
   with self.subTest(errors=errors), tempfile.TemporaryDirectory() as root:
    evaluator = make_evaluator(root); source = 'candidate'
    digest = hashlib.sha256(source.encode()).hexdigest()
    def envelope(error):
     report = {'sha256':digest,'task_id':evaluator.task_id,'reference_sha256':evaluator.hashes[evaluator.reference_name],
               'compiler_version':COMPILER,'numerically_correct':False,'correct':False,'eligible':False}
     report.update({'failure_kind':'execution','error':error} if error else
                   {'failure_kind':'correctness','case':'random_1.0','error':'{}'})
     return Result('COMPLETED',{'evaluation':{'exit_code':0,'stdout':json.dumps(report),'stderr':'',
                   'source_hashes':judge_hashes(evaluator,source),'device_uuid':evaluator.expected_device_uuid,
                   'isolation':'test','artifact_sha256':DIGESTS}},'r')
    client = MagicMock(); client.__enter__.return_value = client
    client.health.return_value = {'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'instance_id':'test'}
    client.execute.side_effect = [envelope(error) for error in errors]
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     report = evaluate(evaluator,source,Path(root)/'evaluation')
    self.assertEqual((report['failure_kind'], report['stage']), (kind, 'gpu_execution'))
    self.assertEqual(client.execute.call_count, len(errors))
    self.assertEqual(failure_credit(report), -1. if kind == 'gpu_execution_error' else None)


 BOX = 'Check failed: box_dim[0] * tensor_dtype_bytes <= 128 (256 vs. 128) : CU_TENSOR_MAP_SWIZZLE_128B implies the bounding box inner dimension will be <= 128.'

 def test_a_refused_tensor_map_is_the_kernels_only_while_it_runs(self):
  # BOX and its phase as recorded (gpu counterfactual 5448571, four kernels). The same text from another
  # phase, or with no phase, and any other host error while the kernel runs stay ungraded.
  import hashlib, json, tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .core import tool_result
  from .performance_reward import failure_credit
  Result = make_dataclass('Result', ['status','results','request_id'])
  run = 'candidate_run case 1'
  for error, phase, setting in [
      (self.BOX, run, 'boxDim'), (self.BOX, 'candidate_run case 12', 'boxDim'),
      (self.BOX, None, None), (self.BOX, 'trusted_setup', None), (self.BOX, 'trusted_check case 1', None),
      (self.BOX, 'candidate_timing', None),
      ("KeyError: 'Y'", run, None), ('Check failed: value > 0 (0 vs. 0) : size must be non-zero', run, None),
      ('k: Expect arg[0] to be pointer', run, None)]:
   with self.subTest(error=error, phase=phase), tempfile.TemporaryDirectory() as root:
    evaluator = make_evaluator(root); source = 'candidate'
    report = {'sha256':hashlib.sha256(source.encode()).hexdigest(),'task_id':evaluator.task_id,
              'reference_sha256':evaluator.hashes[evaluator.reference_name],'compiler_version':COMPILER,
              'numerically_correct':False,'correct':False,'eligible':False,'failure_kind':'execution','error':error}
    envelope = {'exit_code':0,'stdout':json.dumps(report),'stderr':'','source_hashes':judge_hashes(evaluator,source),
                'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
    if phase: envelope['phase'] = phase
    client = MagicMock(); client.__enter__.return_value = client
    client.health.return_value = {'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'instance_id':'test'}
    client.execute.return_value = Result('COMPLETED',{'evaluation':envelope},'r')
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     report = evaluate(evaluator,source,Path(root)/'evaluation')
    self.assertEqual(client.execute.call_count, 1)
    self.assertEqual(report.get('refused_tensor_map'), setting)
    if setting is None:
     self.assertEqual((report['failure_kind'], report['error'], failure_credit(report)), ('gpu_evaluator_error', error, None))
     continue
    self.assertEqual((report['failure_kind'], report['worker_error'], failure_credit(report)), ('gpu_execution_error', error, -1.))
    self.assertEqual(json.loads((Path(root)/'evaluation.json').read_text())['error'], report['error'])
    shown = tool_result({**report, 'evaluated_by': 'gpu'}, 1, None)
    self.assertEqual((shown['status'], shown['stage'], shown['message']), ('failed', 'gpu_run',
                     f"cuTensorMapEncodeTiled refused the kernel's tensor map for its boxDim: {error}"))

 def test_tensor_map_refusals_are_whole_known_texts(self):
  from .kcoral_evaluator import refused_tensor_map
  run = 'candidate_run case 1'
  for text, setting in [
      ('value > 0 (0 vs. 0) : boxDim[1] must be non-zero', 'boxDim'),
      ('value > 0 (0 vs. 0) : globalDim[0] must be non-zero', 'globalDim'),
      ('static_cast<uint64_t>(value) <= uint64_t{1} << 32 (8589934592 vs. 4294967296) : globalDim[0] must be less than or equal to 2^32', 'globalDim'),
      ('global_strides[i] % 16 == 0 (8 vs. 0) : global strides must be multiple of 16', 'globalStrides'),
      ('value <= 8 (16 vs. 8) : elementStrides[0] must be less than or equal to 8', 'elementStrides'),
      ('(is_valid_swizzle) is false: Unsupported swizzle enum value: 9', 'swizzle'),
      ('box_dim[0] * tensor_dtype_bytes <= 32 (64 vs. 32) : CU_TENSOR_MAP_SWIZZLE_32B implies the bounding box inner dimension will be <= 32.', 'boxDim'),
      ('(reinterpret_cast<uint64_t>(tensor_ptr) & 0b1111) == 0 (8 vs. 0) : ', 'globalAddress'),
      # Not proof: the descriptor's address and the argument list, which the compiler may have chosen; a changed text.
      ('(reinterpret_cast<uint64_t>(tensor_map) & 0b111111) == 0 (8 vs. 0) : ', None),
      ('args.size() >= 4 (2 vs. 4) : init_cuTensorMap expects at least 4 arguments', None),
      ('box_dim[0] * tensor_dtype_bytes <= 128 (256 vs. 128) : the box is too wide', None)]:
   with self.subTest(text=text):
    self.assertEqual(refused_tensor_map('Check failed: ' + text, run), setting)
    self.assertIsNone(refused_tensor_map(f'Check failed: {text}\nRuntimeError: other', run))
    self.assertIsNone(refused_tensor_map(f'Trusted check raised Check failed: {text}', run))

 def test_a_timed_out_measurement_is_the_candidates_outcome_not_an_outage(self):
  # A measurement that runs past the request's limit (a hung kernel) is the candidate's ungraded
  # outcome; any other engine error still stops the run.
  import tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .kcoral_evaluator import EvaluationInfrastructureError
  for error, timed_out in [({'kind':'engine','message':"TimeoutExpired: Command '['/usr/bin/bwrap']' timed out"},True),
                           ({'kind':'engine','message':'worker crashed'},False),
                           ({'kind':'transport','message':'TimeoutExpired'},False)]:
   with self.subTest(error=error), tempfile.TemporaryDirectory() as root:
    evaluator = make_evaluator(root)
    client = MagicMock()
    client.__enter__.return_value = client
    client.health.return_value = {'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
    Failed = make_dataclass('Failed', ['status','results','request_id','error'])
    client.execute.return_value = Failed('FAILED',{},'request',error)
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     if timed_out:
      report=evaluate(evaluator,'candidate',Path(root)/'evaluation')
      self.assertEqual((report['failure_kind'],report['correct'],report['numerically_correct']),('gpu_timeout',False,None))
      self.assertEqual(client.execute.call_count,1)
     else:
      with self.assertRaises(EvaluationInfrastructureError): evaluate(evaluator,'candidate',Path(root)/'evaluation')

 def test_a_teardown_failure_is_retried_and_then_stays_the_candidates_ungraded_outcome(self):
  # 2026-12-09 v12c recheck (5231244.846 episode 8): the same bytes had passed three times, then kcoral
  # failed the completed request because its worker left processes behind. 2026-12-12 v12i
  # (5399099.830 episode 11): the same failure, after 81 min in the slot queue, stopped the run
  # because generate's retry window had closed. The identical request is repeated with its own
  # evidence; one that keeps failing is ungraded inside the episode, and nothing of the discarded
  # outcome is read.
  import json, tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .performance_reward import failure_credit
  from .core import tool_result
  error={'kind':'runtime','message':'program left background processes running; they were terminated',
         'instruction_index':7,'instruction_id':None,'instruction_op':'return','traceback':''}
  Failed = make_dataclass('Failed', ['status','results','request_id','error'])
  Result = make_dataclass('Result', ['status','results','request_id'])
  for passes_on in (None, 1, 2):
   with self.subTest(passes_on=passes_on), tempfile.TemporaryDirectory() as root:
    evaluator = make_evaluator(root); source = 'candidate'
    report = {'sha256':judge_hashes(evaluator,source)['kernel.py'],'task_id':evaluator.task_id,
              'reference_sha256':evaluator.hashes[evaluator.reference_name],'compiler_version':COMPILER,
              'numerically_correct':True,'correct':True,'eligible':True,'failure_kind':None,'latency_ms':0.1,'candidate_samples_ms':[0.1],'baseline_ms':1.0}
    envelope = {'exit_code':0,'stdout':json.dumps(report),'stderr':'','source_hashes':judge_hashes(evaluator,source),
                'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
    # kcoral keeps the discarded envelope in a FAILED result; it must not be read as a verdict.
    responses = [Failed('FAILED',{'evaluation':envelope},f'r{i}',error) for i in range(3)]
    if passes_on is not None:
     responses[passes_on] = Result('COMPLETED',{'evaluation':envelope},f'r{passes_on}')
    client = MagicMock(); client.__enter__.return_value = client
    client.health.return_value = {'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
    client.execute.side_effect = responses
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     r = evaluate(evaluator,source,Path(root)/'evaluation')
    teardowns = 3 if passes_on is None else passes_on
    self.assertEqual(client.execute.call_count, 3 if passes_on is None else passes_on + 1)
    self.assertEqual([t['service_request_id'] for t in r.get('worker_teardown_retries',[])],
                     [f'r{i}' for i in range(min(teardowns, 2))])
    for attempt in range(1, client.execute.call_count):
     self.assertTrue((Path(root)/f'evaluation-retry{attempt}.service.json').exists())
    if passes_on is None:
     self.assertEqual((r['failure_kind'],r['stage'],r['correct'],r['eligible'],r['numerically_correct']),
                      ('gpu_worker_teardown','gpu_worker',False,False,None))
     self.assertNotIn('latency_ms', r)
     self.assertEqual(r['judge_error'], error)
     self.assertIsNone(failure_credit(r))
     shown = tool_result(r, 'c1', None)
     self.assertIn('not_graded', json.dumps(shown))
    else:
     self.assertTrue(r['correct']); self.assertEqual(r['latency_ms'], 0.1)

class ProvenBytesTests(unittest.TestCase):
 """A judge-side limit never takes the verdict of bytes this episode already measured correct."""
 def client(self,evaluator,source,responses):
  import json
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .performance_reward import COMPILER
  Result=make_dataclass('Result',['status','results','request_id'])
  Failed=make_dataclass('Failed',['status','results','request_id','error'])
  report={'sha256':judge_hashes(evaluator,source)['kernel.py'],'task_id':evaluator.task_id,
          'reference_sha256':evaluator.hashes[evaluator.reference_name],'compiler_version':COMPILER,
          'numerically_correct':True,'correct':True,'eligible':True,'failure_kind':None,'latency_ms':0.1,'candidate_samples_ms':[0.1],'baseline_ms':1.0}
  def response(i,item):
   if item in ('timeout','timeout-no-phase'):
    phase='trusted_timing' if item=='timeout' else 'none'
    return Failed('FAILED',{},f'r{i}',{'kind':'engine','message':"TimeoutExpired: Command 'measure: last phase "
                  f"{phase}; sandbox cpu user 20.0 s system 70.0 s' timed out after 150 seconds"})
   envelope={'exit_code':0,'stdout':json.dumps(report),'stderr':'','source_hashes':judge_hashes(evaluator,source),
             'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS,
             'marks':{'go':100.0,'measure':[100.0,100.0+item]}}
   return Result('COMPLETED',{'evaluation':envelope},f'r{i}')
  client=MagicMock();client.__enter__.return_value=client
  client.health.return_value={'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'instance_id':'test'}
  client.execute.side_effect=[response(i,item) for i,item in enumerate(responses)]
  return client

 def test_proven_bytes_get_a_longer_budget_and_are_repeated_until_a_verdict(self):
  import json,tempfile
  from .kcoral_evaluator import PROVEN_K
  with tempfile.TemporaryDirectory() as root:
   evaluator=make_evaluator(root);source='candidate'
   client=self.client(evaluator,source,[50.0,'timeout','timeout',40.0])
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    first=evaluate(evaluator,source,Path(root)/'evaluation-001')
    self.assertNotIn('proven_budget',first)
    self.assertEqual(evaluator.proven[first['sha256']]['slowest_seconds'],50.0)
    again=evaluate(evaluator,source,Path(root)/'evaluation-002')
   self.assertTrue(again['correct'])
   self.assertEqual(again['proven_budget'],{'measure_seconds':240,'k':PROVEN_K,'slowest_seconds':50.0,
                                            'measured_in':'evaluation-001'})
   retries=again['proven_timeout_retries']
   self.assertEqual([r['attempt'] for r in retries],['evaluation-002','evaluation-002-retry1'])
   self.assertTrue(retries[0]['timeout_detail'].startswith('measure: last phase trusted_timing'))
   self.assertEqual(evaluator.proven_retry_seconds,480)
   timeouts=[call.kwargs['timeout_seconds'] for call in client.execute.call_args_list]
   self.assertEqual(timeouts,[600,600,600,600])  # 240 + 250 stays under the usual 600
   def manifest(name):
    found=[]
    def walk(x):
     if isinstance(x,dict):
      if 'artifact_sha256' in x: found.append(x)
      for v in x.values(): walk(v)
     elif isinstance(x,list):
      for v in x: walk(v)
    walk(json.loads((Path(root)/f'{name}.request.json').read_text()))
    return found[0]
   for name in ('evaluation-002','evaluation-002-retry1','evaluation-002-retry2'):
    self.assertEqual(manifest(name)['measure_seconds'],240)
   self.assertNotIn('measure_seconds',manifest('evaluation-001'))
   self.assertIn('proven_budget',json.loads((Path(root)/'evaluation-002.json').read_text()))

 def test_a_pass_without_record_proof_leaves_the_bytes_unproven(self):
  # checked_evaluator._evaluate_unfinished: a candidate the CPU checks could not finish on is measured
  # without proving its bytes, so its next evaluation takes the usual path (usual budget, no proven
  # repeats; a hang in the kernel is kernel_timeout).
  import json,tempfile
  with tempfile.TemporaryDirectory() as root:
   evaluator=make_evaluator(root);source='candidate'
   client=self.client(evaluator,source,[50.0,40.0])
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    first=evaluate(evaluator,source,Path(root)/'evaluation-001',record_proof=False)
    self.assertTrue(first['correct'])
    self.assertEqual(evaluator.proven,{})
    again=evaluate(evaluator,source,Path(root)/'evaluation-002')
   self.assertNotIn('proven_budget',again)
   self.assertEqual(evaluator.proven[again['sha256']]['slowest_seconds'],40.0)
   found=[]
   def walk(x):
    if isinstance(x,dict):
     if 'artifact_sha256' in x: found.append(x)
     for v in x.values(): walk(v)
    elif isinstance(x,list):
     for v in x: walk(v)
   walk(json.loads((Path(root)/'evaluation-002.request.json').read_text()))
   self.assertNotIn('measure_seconds',found[0])

 def test_the_episode_allowance_bounds_the_retries(self):
  import tempfile
  from .kcoral_evaluator import PROVEN_RETRY_SECONDS
  from .performance_reward import failure_credit
  with tempfile.TemporaryDirectory() as root:
   evaluator=make_evaluator(root);source='candidate'
   client=self.client(evaluator,source,[100.0]+['timeout']*8)
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    evaluate(evaluator,source,Path(root)/'evaluation-001')
    again=evaluate(evaluator,source,Path(root)/'evaluation-002')
   # 300 s budget: six retries use the 1800 s allowance; the seventh attempt's timeout stands.
   self.assertEqual(client.execute.call_count,1+7)
   self.assertEqual((again['failure_kind'],again['numerically_correct'],failure_credit(again)),('gpu_timeout',None,None))
   self.assertEqual(len(again['proven_timeout_retries']),6)
   self.assertEqual(again['proven_retries_exhausted'],{'used_seconds':PROVEN_RETRY_SECONDS,'limit_seconds':PROVEN_RETRY_SECONDS})

 def test_unproven_bytes_keep_the_usual_budget_and_no_timeout_retry(self):
  import tempfile
  with tempfile.TemporaryDirectory() as root:
   evaluator=make_evaluator(root)
   # A timeout in no known phase is not repeated (own_phase_timeout repeats one in our own phases).
   client=self.client(evaluator,'candidate',['timeout-no-phase'])
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    report=evaluate(evaluator,'candidate',Path(root)/'evaluation-001')
   self.assertEqual((report['failure_kind'],client.execute.call_count),('gpu_timeout',1))
   self.assertNotIn('proven_budget',report)

 def test_budget_and_timeout_bounds(self):
  from .kcoral_evaluator import proven_budget,request_timeout
  self.assertEqual([proven_budget(s,False) for s in (10,50,91,300)],[240,240,273,600])
  self.assertEqual(proven_budget(400,True),875)
  self.assertEqual([request_timeout(False),request_timeout(False,273),request_timeout(False,600),request_timeout(True,875)],
                   [600,600,850,895])

 def test_the_executor_only_raises_a_measure_budget(self):
  import types
  executor=types.ModuleType('remote_executor')
  exec((BASE/'remote_executor.py').read_text(),executor.__dict__)
  self.assertEqual(executor._measure_seconds({},False),240)
  self.assertEqual((executor._raised_cpu({},240),executor._raised_cpu({'measure_seconds':240},240)),({},{'seconds':240}))
  self.assertEqual(executor._measure_seconds({'measure_seconds':273},False),273)
  self.assertEqual(executor._measure_seconds({'measure_seconds':875},True),875)
  for bad in (120,876,250.0,True,'300'):
   with self.subTest(bad=bad),self.assertRaises(ValueError):
    executor._measure_seconds({'measure_seconds':bad},False)

if __name__=='__main__': unittest.main()

class KcoralAvailabilityTests(unittest.TestCase):
 def test_only_teardown_failures_of_a_completed_program_are_resubmitted(self):
  from .kcoral_evaluator import judge_teardown_failed
  ok=[{'kind':'runtime','message':'program left background processes running; they were terminated'},
      {'kind':'runtime','message':'worker exited with code -11 during teardown'}]
  for error in ok: self.assertTrue(judge_teardown_failed(error))
  for error in ({'kind':'engine','message':'program left background processes running'},
                {'kind':'runtime','message':'ZeroDivisionError: division by zero'},
                {'kind':'runtime','message':'worker exited with code 1 during teardown; extra'},None):
   self.assertFalse(judge_teardown_failed(error))

 def test_judge_retries_stop_at_the_window(self):
  from .kcoral_evaluator import JUDGE_BUSY,JUDGE_DISCONNECTED,EvaluationInfrastructureError,judge_retry
  for message in (JUDGE_BUSY, JUDGE_DISCONNECTED):
   self.assertTrue(judge_retry(EvaluationInfrastructureError(message),True))  # only the wait window bounds it
   self.assertFalse(judge_retry(EvaluationInfrastructureError(message),False))
  self.assertFalse(judge_retry(EvaluationInfrastructureError('Service used an unexpected physical GPU'),True))

 def test_retries_slow_down_while_the_judge_is_unreachable(self):
  from .kcoral_evaluator import JUDGE_BUSY,JUDGE_DISCONNECTED,EvaluationInfrastructureError,retry_pause
  lost,busy=EvaluationInfrastructureError(JUDGE_DISCONNECTED),EvaluationInfrastructureError(JUDGE_BUSY)
  self.assertEqual([retry_pause(lost,n) for n in (1,6,7,8,9,10,5000)],[5,5,10,20,40,60,60])
  self.assertEqual(retry_pause(busy,0),5)

 def test_the_judge_window_counts_only_time_after_submission(self):
  import time
  from .kcoral_evaluator import JUDGE_BUSY,EvaluationInfrastructureError,JudgeWindow
  def error(seconds_ago):
   e=EvaluationInfrastructureError(JUDGE_BUSY)
   if seconds_ago is not None: e.submitted_at=time.monotonic()-seconds_ago
   return e
  window=JudgeWindow(900)
  window.spend(error(None))  # never submitted: uses none of it
  window.spend(error(10))
  self.assertTrue(window.open())
  window.spend(error(600)); self.assertTrue(window.open())
  window.spend(error(300)); self.assertFalse(window.open())

 def test_saturated_kcoral_is_reported_as_busy(self):
  from kcoral.errors import KCoralError
  from .kcoral_evaluator import EvaluationInfrastructureError,execute_or_busy
  class Saturated:
   def __init__(self,status): self.status=status
   def execute(self,*args,**kwargs): raise KCoralError(status_code=self.status,message='server saturated')
  with self.assertRaisesRegex(EvaluationInfrastructureError,'kcoral is busy; retry when idle'):
   execute_or_busy(Saturated(503),None,600)
  with self.assertRaises(KCoralError):
   execute_or_busy(Saturated(400),None,600)

 def test_dropped_judge_connection_is_retryable_and_recorded(self):
  import json,tempfile
  from kcoral.errors import TransportError
  from .kcoral_evaluator import EvaluationInfrastructureError,JUDGE_DISCONNECTED,RETRYABLE_JUDGE_ERRORS,execute_or_busy
  class Dropped:
   def execute(self,*args,**kwargs): raise TransportError('Server disconnected without sending a response.')
  with tempfile.TemporaryDirectory() as d:
   busy=Path(d)/'evaluation-001.busy.json'
   with self.assertRaises(EvaluationInfrastructureError) as caught:
    execute_or_busy(Dropped(),None,600,busy_path=busy,timing={'request_written':1.0})
   self.assertEqual(str(caught.exception),JUDGE_DISCONNECTED)
   self.assertIn(str(caught.exception),RETRYABLE_JUDGE_ERRORS)
   self.assertFalse(busy.exists())
   record=json.loads((Path(d)/'evaluation-001.disconnected.json').read_text())
   self.assertIn('Server disconnected',record['error'])

 def test_request_beyond_the_cap_waits_for_a_free_slot(self):
  import threading,time
  from contextlib import ExitStack
  from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT,kcoral_slot
  self.assertEqual(KCORAL_MAX_IN_FLIGHT,6)
  held=[ExitStack() for _ in range(KCORAL_MAX_IN_FLIGHT)]
  self.assertEqual(sorted(h.enter_context(kcoral_slot(.01)) for h in held),list(range(KCORAL_MAX_IN_FLIGHT)))
  acquired=threading.Event();release=threading.Event();slot=[]
  def extra():
   with kcoral_slot(.01) as index:
    slot.append(index);acquired.set();release.wait(5)
  thread=threading.Thread(target=extra);thread.start()
  try:
   self.assertFalse(acquired.wait(.3))
   held[1].close()
   self.assertTrue(acquired.wait(5));self.assertEqual(slot,[1])
  finally:
   release.set();thread.join(5)
   for h in held: h.close()
  with kcoral_slot(.01) as index: self.assertEqual(index,0)

 def test_submits_to_busy_judge_once(self):
  import tempfile
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator
  from . import kcoral_evaluator as module
  busy={'target':{'arch':'sm_100a'},'versions':{'tvm_tirx':COMPILER},
        'load':{'requests_in_progress':2,'requests_waiting':2}}
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory);client=MagicMock();client.health.return_value=busy
   client.execute.side_effect=RuntimeError('submission reached')
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaisesRegex(RuntimeError,'submission reached'):
     evaluate(evaluator,'source',Path(directory)/'evaluation')
   client.execute.assert_called_once()
   self.assertEqual(client.execute.call_args.kwargs['timeout_seconds'],600)
   client.health.return_value={**busy,'versions':{'tvm_tirx':'0.2.0'}};client.execute.reset_mock()
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaises(module.EvaluationInfrastructureError):
     evaluate(evaluator,'source',Path(directory)/'evaluation-2')
   client.execute.assert_not_called()

 def test_restarting_judge_is_retryable_before_submission(self):
  import tempfile
  from unittest.mock import MagicMock
  from kcoral.errors import KCoralError,TransportError
  from . import kcoral_evaluator as module
  for error in (TransportError('[Errno 111] Connection refused'),KCoralError(status_code=503,message='HTTP 503')):  # 503: it has closed
   with self.subTest(error=error),tempfile.TemporaryDirectory() as directory:
    evaluator=make_evaluator(directory);client=MagicMock()
    client.health.side_effect=error
    with patch.object(module,'Client') as cls:
     cls.return_value.__enter__.return_value=client
     with self.assertRaises(module.EvaluationInfrastructureError) as caught:
      evaluate(evaluator,'source',Path(directory)/'evaluation')
    self.assertIn(str(caught.exception),module.RETRYABLE_JUDGE_ERRORS)
    client.execute.assert_not_called()

 def test_only_a_closed_judge_is_retryable_when_its_health_check_fails(self):
  import tempfile
  from unittest.mock import MagicMock
  from kcoral.errors import KCoralError
  from . import kcoral_evaluator as module
  for status,raised in ((503,module.EvaluationInfrastructureError),(500,KCoralError)):
   with self.subTest(status=status),tempfile.TemporaryDirectory() as directory:
    evaluator=make_evaluator(directory);client=MagicMock()
    client.health.side_effect=KCoralError(status_code=status,message=f'HTTP {status}')
    with patch.object(module,'Client') as cls:
     cls.return_value.__enter__.return_value=client
     with self.assertRaises(raised) as caught:
      evaluate(evaluator,'source',Path(directory)/'evaluation')
    self.assertEqual(str(caught.exception) in module.RETRYABLE_JUDGE_ERRORS,status==503)
    client.execute.assert_not_called()

 def test_busy_retry_window_must_be_positive(self):
  from . import kcoral_evaluator as module
  with patch.dict(module.os.environ,{'PITH_TIRX_JUDGE_WAIT_SECONDS':'3600'}):
   self.assertEqual(module.judge_wait_seconds(),3600)
  with patch.dict(module.os.environ,{'PITH_TIRX_JUDGE_WAIT_SECONDS':'0'}):
   with self.assertRaises(ValueError):
    module.judge_wait_seconds()

 def test_wrong_runtime_fails_without_submission(self):
  import tempfile
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator,EvaluationInfrastructureError
  from . import kcoral_evaluator as module
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory);client=MagicMock()
   client.health.return_value={'target':{'arch':'sm_100a'},'versions':{'tvm_tirx':'wrong'}}
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaisesRegex(EvaluationInfrastructureError,'calibrated'):
     evaluate(evaluator,'source',Path(directory)/'evaluation')
   client.execute.assert_not_called()

def _follow_on_waiter(held,release,order):
 # Holds a slot, then re-requests the moment it frees it, as a retry does.
 from examples.tirx_agent.kcoral_evaluator import kcoral_slot
 with kcoral_slot(.01):
  held.set();release.wait(10)
 with kcoral_slot(.01): order.put('follow-on')

def _older_waiter(order,hold):
 from examples.tirx_agent.kcoral_evaluator import kcoral_slot
 with kcoral_slot(.2):
  order.put('older');time.sleep(hold)

def _hold_ticket(ready):
 import os
 from examples.tirx_agent.kcoral_evaluator import _enqueue
 ticket=_enqueue(os.path.join(os.environ['TIRX_RL_RUNTIME'],'kcoral-tickets'));ready.set();time.sleep(60)

import time

class KcoralQueueTests(unittest.TestCase):
 def tickets(self):
  import os
  return os.path.join(os.environ['TIRX_RL_RUNTIME'],'kcoral-tickets')

 def test_follow_on_request_does_not_overtake_an_older_waiter(self):
  import multiprocessing,os
  from contextlib import ExitStack
  from .kcoral_evaluator import KCORAL_MAX_IN_FLIGHT,kcoral_slot
  context=multiprocessing.get_context('fork')
  held,release=context.Event(),context.Event();order=context.Queue()
  with ExitStack() as stack:
   # Fill all but one slot; the follow-on caller takes the last.
   indices={stack.enter_context(kcoral_slot(.01)) for _ in range(KCORAL_MAX_IN_FLIGHT-1)}
   follow=context.Process(target=_follow_on_waiter,args=(held,release,order));follow.start()
   self.assertTrue(held.wait(5))
   older=context.Process(target=_older_waiter,args=(order,.5));older.start()
   deadline=time.monotonic()+5
   while not [n for n in os.listdir(self.tickets()) if not n.startswith('.')]:
    self.assertLess(time.monotonic(),deadline);time.sleep(.01)
   # The older waiter polls slowly; without the queue the follow-on caller would win the slot.
   release.set()
   self.assertEqual([order.get(timeout=10),order.get(timeout=10)],['older','follow-on'])
   follow.join(10);older.join(10)
  self.assertEqual((follow.exitcode,older.exitcode),(0,0))
  self.assertEqual(len(indices),KCORAL_MAX_IN_FLIGHT-1)
  self.assertEqual([n for n in os.listdir(self.tickets()) if not n.startswith('.')],[])

 def test_dead_waiters_tickets_do_not_block(self):
  import multiprocessing,os,threading
  from .kcoral_evaluator import kcoral_slot
  os.makedirs(self.tickets(),exist_ok=True)
  # An unlocked leftover, as a crashed process leaves it.
  Path(self.tickets(),'00000000000000000001-gone-1-1').touch()
  timing={}
  with kcoral_slot(.01,timing=timing): pass
  self.assertEqual(timing['queue'],'fifo')
  self.assertLess(timing['slot_acquired']-timing['slot_wait_start'],2)
  self.assertFalse(Path(self.tickets(),'00000000000000000001-gone-1-1').exists())
  # A live older waiter blocks until its process dies.
  context=multiprocessing.get_context('fork');ready=context.Event()
  owner=context.Process(target=_hold_ticket,args=(ready,));owner.start()
  try:
   self.assertTrue(ready.wait(5))
   acquired=threading.Event()
   def wait():
    with kcoral_slot(.01): acquired.set()
   thread=threading.Thread(target=wait);thread.start()
   self.assertFalse(acquired.wait(.3))
   owner.kill();owner.join(5)
   self.assertTrue(acquired.wait(5));thread.join(5)
  finally:
   if owner.is_alive(): owner.kill()
  self.assertEqual([n for n in os.listdir(self.tickets()) if not n.startswith('.')],[])

 def test_full_quota_falls_back_to_unordered_slots(self):
  import errno
  from . import kcoral_evaluator as module
  timing={}
  with patch.object(module,'_enqueue',side_effect=OSError(errno.ENOSPC,'No space left on device')):
   with module.kcoral_slot(.01,timing=timing) as index:
    self.assertIn(index,range(module.KCORAL_MAX_IN_FLIGHT))
  self.assertEqual(timing['queue'],'unordered (ENOSPC)')
  self.assertIn('slot_acquired',timing)

 def evaluator_and_client(self,root):
  import hashlib,json
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  evaluator=make_evaluator(root);src='candidate'
  digest=hashlib.sha256(src.encode()).hexdigest()
  report={'sha256':digest,'task_id':evaluator.task_id,'correct':False,'eligible':False,'numerically_correct':False,
          'failure_kind':'correctness','compiler_version':COMPILER,
          'reference_sha256':evaluator.hashes[evaluator.reference_name]}
  envelope={'exit_code':0,'stdout':json.dumps(report),'stderr':'',
            'source_hashes':judge_hashes(evaluator,src),
            'device_uuid':evaluator.expected_device_uuid,'isolation':'test',
            'artifact_sha256':DIGESTS}
  client=MagicMock();client.__enter__.return_value=client
  client.health.return_value={'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'instance_id':'test'}
  Result=make_dataclass('Result',['status','results','request_id'])
  client.execute.return_value=Result('COMPLETED',{'evaluation':envelope},'r')
  return evaluator,client,src

 def test_service_record_has_client_timing(self):
  import json,tempfile
  from . import kcoral_evaluator as module
  with tempfile.TemporaryDirectory() as root:
   evaluator,client,src=self.evaluator_and_client(root)
   token=module.BUSY_RETRIES.set(2)
   try:
    with patch.object(module,'Client',return_value=client):
     evaluate(evaluator,src,Path(root)/'evaluation')
   finally:
    module.BUSY_RETRIES.reset(token)
   timing=json.loads((Path(root)/'evaluation.service.json').read_text())['client_timing']
  order=['request_written','slot_wait_start','slot_acquired','health_checked','execute_returned']
  self.assertEqual([timing[k] for k in order],sorted(timing[k] for k in order))
  self.assertEqual((timing['busy_retries'],timing['queue']),(2,'fifo'))
  self.assertIn(timing['slot_index'],range(module.KCORAL_MAX_IN_FLIGHT))
  self.assertIsInstance(timing['queue_position'],int)

 def test_the_retry_window_starts_when_the_request_leaves_the_slot_queue(self):
  # 2026-12-12 v12i: 81 min in the slot queue closed a window counted from the evaluate call.
  import tempfile,time
  from contextlib import contextmanager
  from kcoral.errors import KCoralError
  from . import kcoral_evaluator as module
  @contextmanager
  def slow_slot(timing=None, **order):
   time.sleep(0.5)  # queued for a slot
   yield 0
  with tempfile.TemporaryDirectory() as root:
   evaluator,client,src=self.evaluator_and_client(root)
   client.execute.side_effect=KCoralError(503,'no worker slot',request_id='req-7')
   with patch.object(module,'Client',return_value=client),patch.object(module,'kcoral_slot',slow_slot):
    queued=time.monotonic()
    with self.assertRaises(module.EvaluationInfrastructureError) as caught:
     evaluate(evaluator,src,Path(root)/'evaluation')
  self.assertGreaterEqual(caught.exception.submitted_at-queued,0.5)
  window=module.JudgeWindow(0.4)
  window.spend(caught.exception)
  self.assertTrue(window.open())  # the 0.5 s in the queue did not count

 def test_busy_rejection_leaves_a_record(self):
  import json,tempfile
  from kcoral.errors import KCoralError
  from . import kcoral_evaluator as module
  with tempfile.TemporaryDirectory() as root:
   evaluator,client,src=self.evaluator_and_client(root)
   client.execute.side_effect=KCoralError(503,'no worker slot',request_id='req-7')
   with patch.object(module,'Client',return_value=client):
    with self.assertRaisesRegex(module.EvaluationInfrastructureError,'kcoral is busy; retry when idle'):
     evaluate(evaluator,src,Path(root)/'evaluation')
   record=json.loads((Path(root)/'evaluation.busy.json').read_text())
   self.assertFalse((Path(root)/'evaluation.service.json').exists())
  self.assertEqual((record['status_code'],record['request_id']),(503,'req-7'))
  self.assertGreaterEqual(record['busy_at'],record['client_timing']['slot_acquired'])
  self.assertIn('health_checked',record['client_timing'])

# A kcoral-like supervisor: a child subreaper that forks the worker ("runner"), lets it
# launch one sandbox the way remote_executor does, then lists the children it adopted.
SUPERVISOR = r"""
import ctypes, json, os, subprocess, sys, time, types
executor = types.ModuleType('remote_executor')
exec(open(sys.argv[1]).read(), executor.__dict__)
command, reap = json.loads(sys.argv[2]), sys.argv[3] == '1'
assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0
done_r, done_w = os.pipe()
runner = os.fork()
if runner == 0:
    os.close(done_r)
    if reap:
        with executor._ReapedSandboxTree():
            proc = subprocess.run(command, capture_output=True, text=True, timeout=60)
    else:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=60)
    flag = ctypes.c_int(-1)
    ctypes.CDLL(None).prctl(37, ctypes.byref(flag), 0, 0, 0)
    report = {'exit_code': proc.returncode, 'stdout': proc.stdout, 'stderr': proc.stderr[-500:],
              'runner_children': sorted(executor._children()), 'subreaper_after': flag.value}
    os.write(done_w, json.dumps(report).encode())
    os.close(done_w)
    time.sleep(1.5)  # stay alive, as a kcoral worker does, while the supervisor checks
    os._exit(0)
os.close(done_w)
report = json.loads(os.read(done_r, 1 << 20))
time.sleep(0.5)  # long enough for any orphan of the sandbox to be adopted by us
report['adopted'] = sorted(executor._children() - {runner})
print(json.dumps(report))
os.waitpid(runner, 0)
"""

# Like bwrap --unshare-pid: the launcher returns while its forked "init" still lives.
FAKE_BWRAP = ['import os, time', 'if os.fork() == 0:', '    time.sleep(0.3)', '    os._exit(0)', 'print("ran")']

# remote_executor's own launch helper, run in a fresh process (it becomes a subreaper).
MEASURE = r"""
import json, sys, types
executor = types.ModuleType('remote_executor')
exec(open(sys.argv[1]).read(), executor.__dict__)
proc, elapsed, cpu = executor._run_reaped(json.loads(sys.argv[2]), {}, 60)
print(json.dumps({'exit_code': proc.returncode, 'stdout': proc.stdout, 'elapsed': elapsed, 'cpu': cpu,
                  'children': sorted(executor._children())}))
"""
BURN = 'import time\nend = time.process_time() + 0.6\nwhile time.process_time() < end: pass\n'
BURNING_BWRAP = ['import os, time', 'if os.fork() == 0:', '    os.close(1); os.close(2)',
                 '    end = time.process_time() + 0.6',
                 '    while time.process_time() < end: pass', '    os._exit(0)', 'print("ran")']

# A namespace init that outlives SIGKILL for a while, as one does while the CUDA processes of its
# namespace tear down: the child sleeps and the kill is a no-op.
SLOW_INIT = r"""
import json, os, sys, time, types
executor = types.ModuleType('remote_executor')
exec(open(sys.argv[1]).read(), executor.__dict__)
seconds, limit = float(sys.argv[2]), float(sys.argv[3])
existing = executor._children()
child = os.fork()
if child == 0:
    time.sleep(seconds)
    os._exit(0)
os.kill = lambda pid, sig: None
spent = executor._reap_new_children(existing, limit=limit)
print(json.dumps({'spent': spent, 'left': sorted(executor._children() - existing)}))
"""

class SandboxReapingTests(unittest.TestCase):
 """A judge request must leave no child for kcoral's supervisor, or kcoral retires the worker."""
 def supervise(self,command,reap):
  import json,subprocess,sys
  out=subprocess.run([sys.executable,'-c',SUPERVISOR,str(BASE/'remote_executor.py'),json.dumps(command),'1' if reap else '0'],
                     capture_output=True,text=True,timeout=60)
  self.assertEqual(out.returncode,0,out.stderr)
  return json.loads(out.stdout)

 def fake(self):
  import sys
  return [sys.executable,'-c','\n'.join(FAKE_BWRAP)]

 def test_launcher_orphan_reaches_the_supervisor_without_reaping(self):
  # The failure kcoral saw: the launcher's surviving child is adopted by the supervisor.
  report=self.supervise(self.fake(),reap=False)
  self.assertEqual(report['stdout'],'ran\n')
  self.assertEqual(len(report['adopted']),1)

 def test_reaped_launch_leaves_no_child_anywhere(self):
  report=self.supervise(self.fake(),reap=True)
  self.assertEqual((report['exit_code'],report['stdout']),(0,'ran\n'))
  self.assertEqual((report['runner_children'],report['adopted']),([],[]))
  self.assertEqual(report['subreaper_after'],0)

 def test_real_bwrap_namespace_init_is_reaped(self):
  import shutil,subprocess
  bwrap=shutil.which('bwrap')
  if bwrap is None: self.skipTest('bwrap is not installed')
  # The PID/user-namespace flags of kcoral's Sandbox.command that create the namespace init.
  command=[bwrap,'--unshare-all','--unshare-user','--die-with-parent','--new-session','--cap-drop','ALL',
           '--disable-userns','--ro-bind','/','/','--proc','/proc','--dev','/dev','--','/bin/echo','ran']
  if subprocess.run(command,capture_output=True).returncode:
   self.skipTest('unprivileged bwrap namespaces are unavailable here')
  leaked=self.supervise(command,reap=False)
  self.assertEqual(len(leaked['adopted']),1)
  report=self.supervise(command,reap=True)
  self.assertEqual((report['exit_code'],report['stdout']),(0,'ran\n'))
  self.assertEqual((report['runner_children'],report['adopted']),([],[]))

 def test_a_slow_namespace_init_is_waited_for_within_the_limit(self):
  # 2026-12-12: two namespace inits took ~12 s and ~41 s to exit; the old 2+2 s grace gave up, and
  # kcoral discarded those results. The reap now waits up to REAP_LIMIT_SECONDS, and no longer.
  import json,subprocess,sys
  def run(seconds,limit):
   out=subprocess.run([sys.executable,'-c',SLOW_INIT,str(BASE/'remote_executor.py'),str(seconds),str(limit)],
                      capture_output=True,text=True,timeout=60)
   self.assertEqual(out.returncode,0,out.stderr)
   return json.loads(out.stdout)
  reaped=run(5,10)
  self.assertEqual(reaped['left'],[])
  self.assertGreater(reaped['spent'],4.5)  # the child slept from just before the reap started
  bounded=run(4,1)
  self.assertEqual(len(bounded['left']),1)
  self.assertLess(bounded['spent'],3)
  namespace={}
  exec((BASE/'remote_executor.py').read_text(),namespace)
  self.assertGreaterEqual(namespace['REAP_LIMIT_SECONDS'],60)

 def measure(self,command):
  import json,subprocess,sys
  out=subprocess.run([sys.executable,'-c',MEASURE,str(BASE/'remote_executor.py'),json.dumps(command)],
                     capture_output=True,text=True,timeout=60)
  self.assertEqual(out.returncode,0,out.stderr)
  return json.loads(out.stdout)

 def test_sandbox_cpu_includes_the_reaped_namespace_init(self):
  # The launcher returns at once; its surviving "init" burns the CPU, as the program under
  # bwrap's init does. Its time counts only once it is reaped; the wall time ends at the launcher.
  import sys
  report=self.measure([sys.executable,'-c','\n'.join(BURNING_BWRAP)])
  self.assertEqual((report['exit_code'],report['stdout']),(0,'ran\n'))
  self.assertGreaterEqual(report['cpu']['user']+report['cpu']['system'],0.5)
  self.assertLess(report['elapsed'],0.5)
  self.assertEqual(report['children'],[])

 def test_real_bwrap_sandbox_cpu_is_reported(self):
  import shutil,subprocess,sys
  bwrap=shutil.which('bwrap')
  if bwrap is None: self.skipTest('bwrap is not installed')
  prefix=[bwrap,'--unshare-all','--unshare-user','--die-with-parent','--new-session','--cap-drop','ALL',
          '--disable-userns','--ro-bind','/','/','--proc','/proc','--dev','/dev','--']
  if subprocess.run(prefix+['/bin/true'],capture_output=True).returncode:
   self.skipTest('unprivileged bwrap namespaces are unavailable here')
  report=self.measure(prefix+[sys.executable,'-c',BURN+'print("ran")'])
  self.assertEqual((report['exit_code'],report['stdout']),(0,'ran\n'))
  self.assertGreaterEqual(report['cpu']['user']+report['cpu']['system'],0.5)
  self.assertEqual(report['children'],[])

class LocalBuildJudgeTests(unittest.TestCase):
 """Our build runs the worker's prepare step; the judge program only measures."""
 def executor(self):
  import types
  module=types.ModuleType('remote_executor')
  exec((BASE/'remote_executor.py').read_text(),module.__dict__)
  return module

 def client(self,report=None,artifact_sha256=None):
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  Result=make_dataclass('Result',['status','results','request_id','lease_wait_ms','lease_held_ms'])
  client=MagicMock();client.__enter__.return_value=client
  client.health.return_value={'versions':{'tvm_tirx':COMPILER},'target':{'arch':'sm_100a'},'instance_id':'test'}
  def execute(program,**kwargs):
   import hashlib,json
   files=next(i for i in program.instructions if i['op']=='run')['args'][0]
   r=dict(report);r['sha256']=hashlib.sha256(files['kernel.py'].encode()).hexdigest()
   envelope={'exit_code':0,'stdout':json.dumps(r),'stderr':'','isolation':'test','device_uuid':DEVICE,
             'source_hashes':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()},
             'artifact_sha256':artifact_sha256 or DIGESTS,'worker_step':'measure',
             'worker_cpu_seconds':{'user':2.0,'system':0.3},'wall_seconds':6.0}
   execute.count+=1
   return Result('COMPLETED',{'evaluation':envelope},f'request-{execute.count}',100.0,9000.0)
  execute.count=0
  client.execute.side_effect=execute
  return client

 def correct(self,evaluator):
  return {'task_id':evaluator.task_id,'reference_sha256':evaluator.hashes[evaluator.reference_name],
          'compiler_version':COMPILER,'correct':True,'eligible':True,'numerically_correct':True,
          'failure_kind':None,'candidate_samples_ms':[0.007],
          'latency_ms':0.007,'baseline_ms':0.04,'generated_code':{'candidate_cuda':'code'}}

 def submitted(self,directory,split=True):
  """The program one evaluation submits, with SPLIT_MEASURE as given."""
  from . import kcoral_evaluator as module
  evaluator=make_evaluator(directory);client=self.client({})
  client.execute.side_effect=RuntimeError('submitted')
  with patch.object(module,'Client') as cls, patch.object(module,'SPLIT_MEASURE',split):
   cls.return_value.__enter__.return_value=client
   with self.assertRaisesRegex(RuntimeError,'submitted'):
    evaluate(evaluator,'source',Path(directory)/'evaluation',True)
  manifest={'artifact_sha256':DIGESTS,'large_compile':True,
            **({'staged':True,'launch_deadline_seconds':module.LAUNCH_DEADLINE_SECONDS} if split else {})}
  return evaluator,client.execute.call_args.args[0],manifest

 def test_program_uploads_built_libraries_then_prepares_off_and_measures_on_the_gpu(self):
  import tempfile
  with tempfile.TemporaryDirectory() as directory:
   evaluator,program,manifest=self.submitted(directory)
  ops=program.instructions
  self.assertEqual([(i['op'],i['kind'],i['path']) for i in ops[:2]],
                   [('upload','file','prepared/candidate.so'),('upload','file','prepared/prepare.json')])
  self.assertEqual((ops[2]['op'],ops[2]['kind']),('upload','module'))
  # module -> get_function(prepare, cpu_only) -> get_function(measure) -> run prepare -> run measure -> return
  self.assertEqual([i['op'] for i in ops[3:]],['get_function','get_function','run','run','return'])
  prepare,measure,run_prepare,run_measure,returned=ops[3:]
  self.assertEqual((prepare['name'],prepare.get('cpu_only')),('prepare_measure',True))
  self.assertEqual(measure['name'],'measure_prepared');self.assertFalse(measure.get('cpu_only',False))
  self.assertEqual([prepare['module'],measure['module']],[{'$ref':ops[2]['id']}]*2)
  self.assertEqual(run_prepare['fn'],{'$ref':prepare['id']})
  self.assertEqual(run_prepare['args'][1:],['gemm_worker.py',manifest])
  files=run_prepare['args'][0]
  self.assertEqual(files['kernel.py'],'source')
  self.assertEqual(files['measure_launcher.py'],(BASE/'measure_launcher.py').read_text())
  self.assertEqual(files['staged_measure.py'],(BASE/'staged_measure.py').read_text())
  self.assertEqual({k:v for k,v in files.items() if k not in ('measure_launcher.py','staged_measure.py')},{**evaluator.files,'kernel.py':'source'})
  # measure_prepared gets prepare_measure's return value, by reference within the request.
  self.assertEqual((run_measure['fn'],run_measure['args']),({'$ref':measure['id']},[{'$ref':run_prepare['id']}]))
  self.assertEqual(returned,{'op':'return','key':'evaluation','value':{'$ref':run_measure['id']}})

 def test_single_run_fallback_measures_once_on_the_gpu(self):
  import tempfile
  with tempfile.TemporaryDirectory() as directory:
   evaluator,program,manifest=self.submitted(directory,split=False)
  ops=program.instructions
  functions=[i for i in ops if i['op']=='get_function'];runs=[i for i in ops if i['op']=='run']
  self.assertEqual([f['name'] for f in functions],['measure_isolated'])
  self.assertNotIn('cpu_only',functions[0])
  self.assertEqual(len(runs),1)
  self.assertEqual(runs[0]['args'][1:],['gemm_worker.py',manifest])
  self.assertEqual(runs[0]['args'][0],{**evaluator.files,'kernel.py':'source'})
  self.assertEqual(ops[-1],{'op':'return','key':'evaluation','value':{'$ref':runs[0]['id']}})

 def test_fallback_and_split_reports_agree(self):
  import tempfile
  from . import kcoral_evaluator as module
  reports={}
  for split in (True,False):
   with tempfile.TemporaryDirectory() as directory:
    evaluator=make_evaluator(directory);client=self.client(self.correct(evaluator))
    with patch.object(module,'Client') as cls, patch.object(module,'SPLIT_MEASURE',split):
     cls.return_value.__enter__.return_value=client
     reports[split]=evaluate(evaluator,'source',Path(directory)/'evaluation')
  for name in ('measure_launcher.py','staged_measure.py'):  # only the split measure uploads them
   self.assertEqual(reports[True]['trusted_source_hashes'].pop(name),__import__('hashlib').sha256((BASE/name).read_bytes()).hexdigest())
  for report in reports.values(): report.pop('service_request_id')
  self.assertEqual(reports[True],reports[False])

 def test_build_verdict_is_the_answer_without_a_judge_request(self):
  import hashlib,json,tempfile
  from . import kcoral_evaluator as module
  from .performance_reward import failure_credit
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory)
   def build(files):
    verdict={'task_id':evaluator.task_id,'sha256':hashlib.sha256(files['kernel.py'].encode()).hexdigest(),
             'reference_sha256':evaluator.hashes[evaluator.reference_name],'compiler_version':COMPILER,
             'device':None,'compute_capability':None,'correct':False,'eligible':False,'numerically_correct':None,
             'failure_kind':'compile_error','error':'bad dtype'}
    return {**ready_build(files,{}),'stdout':json.dumps(verdict)}
   with patch.object(module,'Client') as cls:
    report=evaluate(evaluator,'source',Path(directory)/'evaluation',build=build)
   cls.assert_not_called()
  self.assertEqual(report['failure_kind'],'compile_error');self.assertEqual(failure_credit(report),-1.)
  self.assertIsNone(report['service_request_id']);self.assertIsNone(report['device_uuid'])
  self.assertEqual(report['worker_steps']['prepare']['host'],'local')
  self.assertEqual(report['trusted_source_hashes']['kernel.py'],hashlib.sha256(b'source').hexdigest())

 def test_build_kill_is_ungraded_and_repeated_without_a_judge_request(self):
  import tempfile
  from . import kcoral_evaluator as module
  from .performance_reward import failure_credit
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory)
   killed=lambda files:{**ready_build(files,{}),'exit_code':152,'stdout':'','worker_cpu_seconds':{'user':91.0,'system':1.0}}
   with patch.object(module,'Client') as cls:
    report=evaluate(evaluator,'source',Path(directory)/'evaluation',build=killed)
   cls.assert_not_called()
  self.assertEqual(evaluate.builds,3)
  self.assertEqual((report['failure_kind'],report['worker_step']),('gpu_worker_cpu_limit','prepare'))
  self.assertIsNone(failure_credit(report));self.assertEqual(len(report['worker_kill_retries']),2)
  self.assertFalse(report['host_pressure_suspected'])

 def test_build_killed_at_its_cpu_limit_is_the_kernels_compile_failure(self):
  # 1bb7c31d (v12p gqa_window_attention): its build reached the CPU limit on each of three attempts.
  # CPU time is the same on each, so it is one failed compile: not retried, deferred or built again.
  import tempfile
  from . import kcoral_evaluator as module
  from .performance_reward import failure_credit
  from .judge_build import PREPARE_CPU
  from .deferred_remeasure import deferrable,infra_failure
  hard=PREPARE_CPU[False][1]
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory)
   killed=lambda files:{**ready_build(files,{}),'exit_code':-9,'stdout':'',
                        'worker_cpu_seconds':{'user':hard-0.6,'system':0.6}}
   with patch.object(module,'Client') as cls:
    report=evaluate(evaluator,'source',Path(directory)/'evaluation',build=killed)
    self.assertEqual(evaluate.builds,1)
    again=evaluate(evaluator,'source',Path(directory)/'evaluation-2',build=killed)
   cls.assert_not_called()
  self.assertEqual(evaluate.builds,0)
  for item in (report,again):
   self.assertEqual((item['failure_kind'],item['limit_kind'],item['worker_step']),
                    ('compile_error','gpu_worker_killed','prepare'))
   self.assertEqual(failure_credit(item),-1.);self.assertFalse(deferrable(item));self.assertFalse(infra_failure(item))
   self.assertNotIn('worker_kill_retries',item);self.assertIn('did not finish within 600 s',item['error'])
  self.assertIsNone(report['worker_steps']['prepare']['reused_from'])
  self.assertEqual(again['worker_steps']['prepare']['reused_from'],'evaluation')

 def test_build_has_its_own_cpu_budget_apart_from_the_kernels_measure(self):
  # The 2026-12-14 1bb7c31d build was killed at the measure's 95 s; v12 builds reach 81 s
  # (258 s for a large compile). The judge measure keeps the kernel's 90 s budget.
  import importlib.util,tempfile,types
  from . import judge_build
  from .enroot_environment import JUDGE_LOADER
  spec=importlib.util.spec_from_file_location('remote_executor',BASE/'remote_executor.py')
  executor=importlib.util.module_from_spec(spec);spec.loader.exec_module(executor)
  self.assertEqual(executor._cpu_limits(False),(90,95))
  self.assertEqual(judge_build.PREPARE_CPU,{False:(600,605),True:(850,855)})
  for large in (False,True):
   soft,hard=judge_build.PREPARE_CPU[large]
   self.assertLess(soft,hard);self.assertLess(hard,judge_build.BUILD_TIMEOUT[large])
   self.assertIn(f'--cpu={soft}:{hard}',judge_build.docker_command('image',Path('/t'),Path('/l'),'gemm_worker.py',large)[-1])
  spec=importlib.util.spec_from_file_location('enroot_worker',Path(__file__).with_name('enroot_worker.py'))
  worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
  self.assertEqual(worker.JUDGE_PREPARE_CPU,judge_build.PREPARE_CPU)
  self.assertEqual(worker.JUDGE_PREPARE_SECONDS,judge_build.BUILD_TIMEOUT)
  with tempfile.TemporaryDirectory() as rootfs:
   for target in JUDGE_LOADER.values():
    path=Path(rootfs)/target.lstrip('/');path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
   request={'files':{'kernel.py':'k','gemm_worker.py':'w'},'entry':'gemm_worker.py','loader':JUDGE_LOADER}
   for large in (False,True):
    with self.subTest(large_compile=large), patch.object(worker.subprocess,'run'), \
         patch.object(type(Path()),'rmdir'), patch.object(worker,'execute') as execute:
     execute.return_value={'exit_code':-9,'timed_out':False,'truncated':False,'stdout':b'','stderr':b''}
     result=worker.judge_prepare({**request,'large_compile':large},
                                 args=types.SimpleNamespace(workspace_size=1,enroot='/usr/bin/enroot'),
                                 rootfs=Path(rootfs),state=Path(rootfs),entry_script=Path('e'),environment={},
                                 count=int(large))
     soft,hard=judge_build.PREPARE_CPU[large]
     command=execute.call_args.args[0]
     self.assertIn(f'--cpu={soft}:{hard}',command)
     self.assertEqual(command[command.index('/opt/tirx-exec.py')+3],str(hard))  # enroot_entry's RLIMIT_CPU
     self.assertEqual(execute.call_args.kwargs['timeout'],judge_build.BUILD_TIMEOUT[large])
     self.assertEqual(result['exit_code'],-9)

 def test_build_failure_timeout_or_identity_drift_is_infrastructure(self):
  import tempfile
  from . import kcoral_evaluator as module
  from .kcoral_evaluator import EvaluationInfrastructureError
  cases={'exit':lambda f:{**ready_build(f,{}),'exit_code':1,'stdout':'','stderr':'Traceback'},
         'timeout':lambda f:{**ready_build(f,{}),'exit_code':None,'timed_out':True},
         'missing':lambda f:ready_build(f,{'prepare.json':b'{}'}),
         'sources':lambda f:ready_build({**f,'kernel.py':'other'})}
  for name,build in cases.items():
   with self.subTest(name), tempfile.TemporaryDirectory() as directory, patch.object(module,'Client') as cls:
    with self.assertRaises(EvaluationInfrastructureError):
     evaluate(make_evaluator(directory),'source',Path(directory)/'evaluation',build=build)
    cls.assert_not_called()

 def test_timing_only_asks_for_no_verdict_and_is_one_request(self):
  import asyncio,tempfile
  from . import kcoral_evaluator as module
  timed={'compiler_version':COMPILER,'correct':False,'eligible':False,'numerically_correct':None,'failure_kind':None,
         'timing_only':True,'latency_ms':0.007,'candidate_samples_ms':[0.007],'baseline_ms':0.04}
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory,task='silu_and_mul')
   async def fake(runtime,image,task,files,entry,*,large_compile=False,log_dir=None):
    return ready_build(files,{name:b'x' for name in evaluator.shape.artifacts})
   digests=ready_build({},{name:b'x' for name in evaluator.shape.artifacts})['artifact_sha256']
   client=self.client({**timed,'task_id':evaluator.task_id,'reference_sha256':evaluator.hashes[evaluator.reference_name]},digests)
   with patch.object(module,'Client') as cls, patch.object(module,'build_judge_artifacts',side_effect=fake):
    cls.return_value.__enter__.return_value=client
    report=asyncio.run(evaluator.time_only('source'))
   [call]=client.execute.call_args_list
   manifest=next(i for i in call.args[0].instructions if i['op']=='run')['args'][2]
   self.assertEqual({k:v for k,v in manifest.items() if k!='artifact_sha256'},
                    {'large_compile':False,'staged':True,'timing_only':True})
   self.assertEqual((report['correct'],report['latency_ms'],report['service_request_id']),(False,0.007,'request-1'))
   self.assertEqual(evaluator.proven,{})

 def test_evaluations_of_one_kernel_share_one_build_but_each_is_its_own_request(self):
  import asyncio,tempfile
  from . import kcoral_evaluator as module
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory);client=self.client(self.correct(evaluator))
   async def fake(runtime,image,task,files,entry,*,large_compile=False,log_dir=None):
    return ready_build(files)
   async def run():
    return [await evaluator(s,{'task_id':evaluator.task_id}) for s in ('a','a','a','b')]
   with patch.object(module,'Client') as cls, patch.object(module,'build_judge_artifacts',side_effect=fake) as builder:
    cls.return_value.__enter__.return_value=client
    reports=asyncio.run(run())
  self.assertEqual(builder.call_count,2)
  self.assertEqual([r['service_request_id'] for r in reports],['request-1','request-2','request-3','request-4'])
  self.assertEqual([r['worker_steps']['prepare']['reused_from'] for r in reports],[None,'evaluation-001','evaluation-001',None])
  self.assertEqual(reports[0]['service_lease_ms'],{'wait':100.0,'held':9000.0})
  self.assertEqual(reports[0]['worker_steps']['measure']['worker_cpu_seconds'],{'user':2.0,'system':0.3})

 def test_judge_must_measure_the_libraries_we_built(self):
  import tempfile
  from . import kcoral_evaluator as module
  from .kcoral_evaluator import EvaluationInfrastructureError
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory)
   client=self.client(self.correct(evaluator),artifact_sha256={**DIGESTS,'candidate.so':'0'*64})
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaisesRegex(EvaluationInfrastructureError,'different libraries'):
     evaluate(evaluator,'source',Path(directory)/'evaluation')

 def fake_sandbox(self,executor):
  calls=[]
  class Box:
   def close(self):pass
  def sandboxed(files,entry,args,*,gpu,large_compile,timeout,artifacts=None,wall=None):
   calls.append({'args':args,'gpu':gpu,'timeout':timeout,
                 'mounted':{p.name:p.read_bytes() for p in Path(artifacts).iterdir()} if artifacts else None})
   return {'exit_code':0,'stdout':'{"correct": true}','stderr':'','worker_cpu_seconds':{'user':1.0,'system':0.5},
           'wall_seconds':5.0,'trusted_paths':['t']},Box()
  executor._sandboxed=sandboxed
  executor._device_uuid=lambda:'uuid'
  return calls

 def uploads(self,directory,artifacts):
  (Path(directory)/'prepared').mkdir()
  for name,data in artifacts.items():(Path(directory)/'prepared'/name).write_bytes(data)

 def test_measure_verifies_and_mounts_the_uploaded_libraries(self):
  import os,tempfile
  executor=self.executor();calls=self.fake_sandbox(executor)
  files={'kernel.py':'k','gemm_worker.py':'w'}
  with tempfile.TemporaryDirectory() as directory, patch('tempfile.tempdir',tempfile.mkdtemp()):
   self.uploads(directory,ARTIFACTS);cwd=os.getcwd();os.chdir(directory)
   try:
    envelope=executor.measure_isolated(files,'gemm_worker.py',{'artifact_sha256':DIGESTS,'large_compile':True})
   finally:
    os.chdir(cwd)
  self.assertEqual(calls,[{'args':('measure',),'gpu':True,'timeout':875,'mounted':ARTIFACTS}])
  self.assertEqual((envelope['worker_step'],envelope['exit_code'],envelope['device_uuid']),('measure',0,'uuid'))
  self.assertEqual(envelope['artifact_sha256'],DIGESTS)
  self.assertEqual(envelope['worker_cpu_seconds'],{'user':1.0,'system':0.5})

 def test_forged_linked_or_unexpected_uploads_never_reach_the_gpu(self):
  import os,tempfile
  partial={'prepare.json':ARTIFACTS['prepare.json']}
  cases={'forged':(ARTIFACTS,{**DIGESTS,'candidate.so':'0'*64},'gemm_worker.py','does not match'),
         'missing':(partial,DIGESTS,'gemm_worker.py','No such file'),
         'set':(ARTIFACTS,{**DIGESTS,'reference.so':'0'*64},'gemm_worker.py','Unexpected prepared artifact set'),
         'link':(ARTIFACTS,DIGESTS,'gemm_worker.py','Too many levels|symbolic link')}
  for name,(uploaded,digests,entry,error) in cases.items():
   executor=self.executor();calls=self.fake_sandbox(executor)
   with self.subTest(name), tempfile.TemporaryDirectory() as directory, patch('tempfile.tempdir',tempfile.mkdtemp()):
    self.uploads(directory,uploaded)
    if name=='link':
     os.unlink(Path(directory)/'prepared/candidate.so');os.symlink('/etc/passwd',Path(directory)/'prepared/candidate.so')
    cwd=os.getcwd();os.chdir(directory)
    try:
     with self.assertRaisesRegex((RuntimeError,OSError),error):
      executor.measure_isolated({'kernel.py':'k',entry:'w'},entry,{'artifact_sha256':digests,'large_compile':False})
    finally:
     os.chdir(cwd)
    self.assertEqual(calls,[])

 def test_judge_diagnostic_build_runs_without_a_gpu(self):
  import tempfile
  executor=self.executor();calls=[]
  class Box:
   def __init__(self):
    self.root=Path(tempfile.mkdtemp());self.workspace=self.root/'work';(self.workspace/'artifacts').mkdir(parents=True)
    for name,data in ARTIFACTS.items():(self.workspace/'artifacts'/name).write_bytes(data)
   def close(self):
    import shutil;shutil.rmtree(self.root)
  def sandboxed(files,entry,args,*,gpu,large_compile,timeout,artifacts=None,wall=None):
   calls.append((args,gpu));return {'exit_code':0,'stdout':'{"prepared": true}','stderr':''},Box()
  executor._sandboxed=sandboxed
  result=executor.prepare_isolated({'kernel.py':'k','gemm_worker.py':'w'},'gemm_worker.py')
  self.assertEqual(calls,[(('prepare',),False)]);self.assertEqual(result['artifact_sha256'],DIGESTS)

 def test_build_and_judge_agree_on_entries_files_artifacts_and_loader(self):
  import importlib.util
  executor=self.executor()
  spec=importlib.util.spec_from_file_location('enroot_worker',Path(__file__).with_name('enroot_worker.py'))
  worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
  from .enroot_environment import JUDGE_LOADER
  from . import judge_build
  self.assertEqual(worker.JUDGE_ENTRIES,executor.ENTRIES-{'probe_worker.py'})
  # The launcher runs only on the judge, in the split measure; our build never needs it.
  self.assertEqual(worker.JUDGE_FILES,executor.ALLOWED-{'probe_worker.py',executor.LAUNCHER,executor.STAGED})
  self.assertEqual(worker.JUDGE_ARTIFACTS,executor.ARTIFACTS);self.assertEqual(judge_build.ARTIFACTS,executor.ARTIFACTS)
  self.assertEqual(set(JUDGE_LOADER),worker.JUDGE_LOADER_NAMES)

 def test_enroot_build_rejects_untrusted_requests_before_any_sandbox(self):
  import importlib.util,tempfile,types
  spec=importlib.util.spec_from_file_location('enroot_worker',Path(__file__).with_name('enroot_worker.py'))
  worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
  from .enroot_environment import JUDGE_LOADER
  with tempfile.TemporaryDirectory() as rootfs:
   for target in JUDGE_LOADER.values():
    path=Path(rootfs)/target.lstrip('/');path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
   files={'kernel.py':'k','gemm_worker.py':'w'}
   bad=[{'files':files,'entry':'probe_worker.py','loader':JUDGE_LOADER},
        {'files':{**files,'sitecustomize.py':'x'},'entry':'gemm_worker.py','loader':JUDGE_LOADER},
        {'files':files,'entry':'gemm_worker.py','loader':{**JUDGE_LOADER,'libnvrtc.so.13':'/usr/local/cuda-13.4/lib64/libnvrtc.so.13'}},
        {'files':files,'entry':'gemm_worker.py','loader':{**JUDGE_LOADER,'libcuda.so.1':'/opt/trusted/kernel.py'}}]
   with patch.object(worker.subprocess,'run') as run:
    for request in bad:
     with self.subTest(request=request), self.assertRaises(ValueError):
      worker.judge_prepare(request,args=types.SimpleNamespace(workspace_size=1),rootfs=Path(rootfs),
                           state=Path(rootfs),entry_script=Path('e'),environment={},count=1)
   run.assert_not_called()

 def test_tool_loader_is_the_approved_stub_set_and_never_the_real_driver(self):
  import importlib.util,tempfile
  spec=importlib.util.spec_from_file_location('enroot_worker',Path(__file__).with_name('enroot_worker.py'))
  worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
  from .enroot_environment import TOOL_LOADER,JUDGE_LOADER
  self.assertEqual(set(TOOL_LOADER),{'libcuda.so.1','libcudart.so.13','libnvrtc.so.13','libnvJitLink.so.13'})
  self.assertEqual(TOOL_LOADER['libcuda.so.1'],'/usr/local/cuda-13.4/lib64/stubs/libcuda.so')
  with tempfile.TemporaryDirectory() as rootfs:
   rootfs=Path(rootfs).resolve()
   for target in [*TOOL_LOADER.values(),'/usr/local/cuda-13.4/compat/libcuda.so.1']:
    path=rootfs/target.lstrip('/');path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
   (rootfs/'usr/local/cuda-13.4/lib64/libcuda.so.1').symlink_to('../compat/libcuda.so.1')
   self.assertEqual(worker.check_loader(TOOL_LOADER,rootfs,worker.TOOL_LOADER_NAMES),TOOL_LOADER)
   self.assertEqual(worker.check_loader(JUDGE_LOADER,rootfs,worker.JUDGE_LOADER_NAMES),JUDGE_LOADER)
   for bad in ({**TOOL_LOADER,'libcuda.so.1':'/usr/local/cuda-13.4/compat/libcuda.so.1'},
               {**TOOL_LOADER,'libcuda.so.1':'/usr/local/cuda-13.4/lib64/libcuda.so.1'},
               {**TOOL_LOADER,'libnvrtc.so.13':'/usr/local/cuda-13.4/compat/libcuda.so.1'},
               {**TOOL_LOADER,'libcublas.so.13':'/usr/local/cuda-13.4/lib64/libcudart.so.13'},
               JUDGE_LOADER):
    with self.subTest(bad=bad), self.assertRaises(ValueError):
     worker.check_loader(bad,rootfs,worker.TOOL_LOADER_NAMES)
  source=Path(worker.__file__).read_text()
  self.assertIn("['/usr/bin/env', command_limit(args.timeout), *COMMAND_ARGV, request['command']]",source)
  self.assertIn("'LD_LIBRARY_PATH=/run/tirx-loader'",source)

 def test_docker_build_matches_the_judge_sandbox_layout(self):
  from . import judge_build
  command=judge_build.docker_command('image',Path('/t'),Path('/l'),'gemm_worker.py',True)
  for flag in ('--user=65534:65534','--network=none','--read-only','--cap-drop=ALL','/t:/opt/trusted:ro',
               'LD_LIBRARY_PATH=/run/judge-loader','CUDA_VISIBLE_DEVICES=','NVIDIA_VISIBLE_DEVICES=void'):
   self.assertIn(flag,command)
  self.assertIn('--cpu=850:855',command[-1]);self.assertIn('/opt/trusted/gemm_worker.py prepare',command[-1])
  self.assertNotIn('--gpus',command)

 def test_workers_split_compile_from_timing(self):
  source=(BASE/'task_worker.py').read_text()
  prepare=source[source.index('def prepare('):source.index('def time_baseline(')]
  measure=source[source.index('def measure('):source.index('def main(')]
  self.assertIn('export_library',prepare);self.assertNotIn('import samples_ms',prepare);self.assertNotIn('tvm.cuda(',prepare)
  self.assertNotIn('tvm.compile(',measure);self.assertNotIn('load_kernel(',measure)
  self.assertIn('samples_ms(',measure);self.assertIn('Executable(tvm_ffi.load_module(',measure)

# measure_launcher.main in a fresh process, with its trusted directory and preload list replaced.
LAUNCH = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location('measure_launcher', sys.argv[1])
launcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(launcher)
launcher.TRUSTED = sys.argv[2]
sys.path.insert(0, sys.argv[2])
preload = json.loads(sys.argv[3])
if preload is not None: launcher.PRELOAD = tuple(preload)
sys.exit(launcher.main(['measure_launcher.py', *sys.argv[4:]]))
"""
# A stand-in worker entry: its own __main__ reports argv and imports, then exits as told.
ENTRY = r"""
import json, os, sys
if __name__ == '__main__':
    report = {'argv': sys.argv, 'noisy_loaded': 'noisy' in sys.modules,
              'bridge_env': os.environ.get('TVM_FFI_DISABLE_TORCH_C_DLPACK')}
    torch = sys.modules.get('torch')
    if torch is not None:
        report['cuda_initialized_at_go'] = torch.cuda.is_initialized()
    print(json.dumps(report))
    code = int(os.environ.get('ENTRY_EXIT', '0'))
    if code == 1: raise RuntimeError('uncaught worker error')
    sys.exit(code)
"""

class MeasureLauncherTests(unittest.TestCase):
 """The launcher imports before go without touching the GPU, then runs the entry's own __main__."""
 def launch(self,*args,stdin='go\n',preload=('noisy',),env=None,timeout=60,entry=ENTRY,extra=None):
  import json,os,subprocess,sys,tempfile
  with tempfile.TemporaryDirectory() as trusted:
   Path(trusted,'gemm_worker.py').write_text(entry)
   # Writes to stdout at import, from Python and from C, as library loaders sometimes do.
   Path(trusted,'noisy.py').write_text("import os, sys\nprint('python noise')\nsys.stdout.flush()\nos.write(1, b'c noise\\n')\n")
   for name,source in (extra or {}).items(): Path(trusted,name).write_text(source)
   command=[sys.executable,'-c',LAUNCH,str(BASE/'measure_launcher.py'),trusted,json.dumps(preload),*args]
   environment={**os.environ,**(env or {})}
   if stdin!='hold':
    return subprocess.run(command,input=stdin,capture_output=True,text=True,timeout=timeout,env=environment)
   with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=environment) as proc:
    proc.wait(timeout=timeout)
    return subprocess.CompletedProcess(command,proc.returncode,proc.stdout.read(),proc.stderr.read())

 def test_ready_then_go_runs_the_entry_main_with_measure_argv(self):
  import json
  out=self.launch('gemm_worker.py','30')
  self.assertEqual(out.returncode,0,out.stderr)
  ready,report=out.stdout.splitlines()
  self.assertTrue(ready.startswith('ready '))
  self.assertEqual(json.loads(ready[6:])['imported'],['noisy'])
  report=json.loads(report)
  self.assertEqual(report['argv'],['/'.join([report['argv'][0].rsplit('/',1)[0],'gemm_worker.py']),'measure'])
  self.assertTrue(report['argv'][0].endswith('/gemm_worker.py'))
  self.assertTrue(report['noisy_loaded'])
  self.assertIsNone(report['bridge_env'])  # the deferral is undone before the worker runs
  self.assertIn('python noise',out.stderr);self.assertIn('c noise',out.stderr)

 def test_worker_exit_codes_pass_through(self):
  out=self.launch('gemm_worker.py','30',env={'ENTRY_EXIT':'70'})
  self.assertEqual(out.returncode,70)
  out=self.launch('gemm_worker.py','30',env={'ENTRY_EXIT':'1'})
  self.assertEqual(out.returncode,1);self.assertIn('uncaught worker error',out.stderr)

 def test_eof_or_timeout_before_go_exits_without_running_the_entry(self):
  out=self.launch('gemm_worker.py','30',stdin='')
  self.assertEqual((out.returncode,out.stdout.count('\n')),(0,1))
  self.assertTrue(out.stdout.startswith('ready '))
  out=self.launch('gemm_worker.py','0.5',stdin='hold')  # stdin stays open, and silent
  self.assertEqual(out.returncode,124);self.assertIn('no go within',out.stderr)
  self.assertEqual(out.stdout.count('\n'),1)

 def test_unknown_entry_or_command_is_refused(self):
  self.assertEqual(self.launch('kernel.py','30').returncode,2)
  out=self.launch('gemm_worker.py','30',stdin='start\n')
  self.assertEqual(out.returncode,2);self.assertNotIn('argv',out.stdout)

 def test_self_check_refuses_to_report_ready_after_cuda_init(self):
  fake="import sys, types\ncuda = types.SimpleNamespace(is_initialized=lambda: True)\nsys.modules['torch'] = types.SimpleNamespace(cuda=cuda)\n"
  out=self.launch('gemm_worker.py','30',preload=('fake_torch',),extra={'fake_torch.py':fake})
  self.assertEqual(out.returncode,75);self.assertEqual(out.stdout,'')
  self.assertIn('torch_cuda_initialized',out.stderr)

 def test_self_check_sees_open_nvidia_files(self):
  import importlib.util,os
  spec=importlib.util.spec_from_file_location('measure_launcher',BASE/'measure_launcher.py')
  launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
  self.assertEqual(launcher.gpu_touched(),{})
  real=os.readlink
  with patch('os.readlink',side_effect=lambda p:'/dev/nvidiactl' if p.endswith('/0') else real(p)):
   self.assertEqual(launcher.gpu_touched(),{'nvidia_files':['/dev/nvidiactl']})

 def test_real_runtime_imports_leave_the_gpu_untouched(self):
  # On a host with the runtime (and a GPU, if any): the default preload list passes the
  # self-check, and Torch is still uninitialized when the worker starts after go.
  import importlib.util,json
  if any(importlib.util.find_spec(m) is None for m in ('torch','tvm_ffi','tvm_tirx')):
   self.skipTest('the TIRx runtime is not installed here')
  trusted={name:(BASE/name).read_text() for name in ('gpu_timing.py','factory_contract.py')}
  trusted['harness_benchmark_common.py']=(BASE/'upstream/benchmark_common.py').read_text()
  out=self.launch('gemm_worker.py','60',preload=None,extra=trusted,timeout=300)
  self.assertEqual(out.returncode,0,out.stderr[-3000:])
  ready,report=out.stdout.splitlines()
  ready=json.loads(ready[6:])
  self.assertEqual(ready['failed'],{});self.assertTrue(ready['bridge_deferred'])
  self.assertFalse(json.loads(report)['cuda_initialized_at_go'])

 def test_launcher_entries_match_the_judge(self):
  import importlib.util,types
  spec=importlib.util.spec_from_file_location('measure_launcher',BASE/'measure_launcher.py')
  launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
  executor=types.ModuleType('remote_executor');exec((BASE/'remote_executor.py').read_text(),executor.__dict__)
  self.assertEqual(launcher.ENTRIES,executor.ENTRIES)
  self.assertNotIn(executor.LAUNCHER,executor.ENTRIES);self.assertIn(executor.LAUNCHER,executor.ALLOWED)
  self.assertNotIn('flashinfer.testing',launcher.PRELOAD)  # it initializes CUDA on import


# A stand-in for bwrap running the launcher: like bwrap's namespace init, a forked child outlives
# the launcher, and the protocol follows sys.argv[1].
FAKE_LAUNCHER = r"""
import os, sys, time
mode = sys.argv[1]
if os.fork() == 0:
    for fd in (0, 1, 2): os.close(fd)
    time.sleep(0.3); os._exit(0)
sys.stderr.write('importing\n'); sys.stderr.flush()
if mode == 'exit152': sys.exit(152)
if mode == 'hang_before_ready': time.sleep(30); sys.exit(0)
if mode == 'garbage': print('hello', flush=True); time.sleep(30)
print('ready {"import_seconds": 0.1}', flush=True)
if sys.stdin.readline() != 'go\n': sys.exit(0)
if mode == 'crash_after_go': sys.stderr.write('boom\n'); sys.exit(70)
if mode == 'hang_after_go': time.sleep(30)
if mode == 'hang_in_candidate':
    sys.stderr.write('tirx-measure-phase candidate_run case 1\n'); sys.stderr.flush(); time.sleep(30)
print('{"correct": true}')
"""

# A kcoral-like supervisor (child subreaper) forks a worker that runs prepare_measure and then
# the action under test, as kcoral runs the two instructions, then lists every leftover child.
SPLIT_SUPERVISOR = r"""
import ctypes, gc, json, os, sys, tempfile, time, types
executor = types.ModuleType('remote_executor')
exec(open(sys.argv[1]).read(), executor.__dict__)
mode, action, digests = sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
class Box:
    closed = 0
    def close(self): Box.closed += 1
def launch(files, program, *, gpu, large_compile, artifacts=None, wall=None):
    assert gpu and os.path.isdir(artifacts)
    launch.program, launch.artifacts = program, artifacts
    if program == ('/opt/trusted/gemm_worker.py', 'measure'):  # the single-run fallback
        return Box(), [sys.executable, '-c', 'print(\'{"single": true}\')'], {}, ['t']
    assert program[0] == '/opt/trusted/measure_launcher.py'
    return Box(), [sys.executable, '-c', open(sys.argv[5]).read(), mode], {}, ['t']
executor._sandbox_launch = launch
executor._device_uuid = (lambda: 1 / 0) if action == 'uuid_fails' else (lambda: 'uuid')
executor.READY_TIMEOUT = 1
executor._budget = lambda large: 1
assert ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) == 0
done_r, done_w = os.pipe()
runner = os.fork()
if runner == 0:
    os.close(done_r)
    os.chdir(sys.argv[6])
    files = {'kernel.py': 'k', 'gemm_worker.py': 'w', 'measure_launcher.py': 'l'}
    report = {}
    try:
        prepared = executor.prepare_measure(files, 'gemm_worker.py', {'artifact_sha256': digests, 'large_compile': False})
        report['prepared'] = True
        if action == 'drop':
            del prepared; gc.collect()  # kcoral clears its values; measure never runs
        else:
            if action == 'kill': prepared.proc.kill()
            if action in ('kill', 'late'): time.sleep(1.0)  # the launcher is gone before go
            report['envelope'] = executor.measure_prepared(prepared)
    except BaseException as error:
        report['error'] = type(error).__name__ + ': ' + str(error)[:2000]  # kcoral keeps the whole text
    flag = ctypes.c_int(-1)
    ctypes.CDLL(None).prctl(37, ctypes.byref(flag), 0, 0, 0)
    report.update(runner_children=sorted(executor._children()), subreaper_after=flag.value,
                  boxes_closed=Box.closed, staged_left=os.path.exists(getattr(launch, 'artifacts', '')))
    os.write(done_w, json.dumps(report).encode()); os.close(done_w)
    time.sleep(1.0)  # alive, as a kcoral worker, while the supervisor checks
    os._exit(0)
os.close(done_w)
chunks = []
while True:
    chunk = os.read(done_r, 1 << 20)
    if not chunk: break
    chunks.append(chunk)
report = json.loads(b''.join(chunks))
time.sleep(0.6)  # long enough for any orphan of the sandbox to be adopted by us
report['adopted'] = sorted(executor._children() - {runner})
print(json.dumps(report))
os.waitpid(runner, 0)
"""

class SplitMeasureTests(unittest.TestCase):
 """prepare_measure/measure_prepared leave no child behind, so kcoral keeps reusing the worker."""
 def run_split(self,mode,action='measure',launcher=FAKE_LAUNCHER,boxes=1):
  import json,subprocess,sys,tempfile
  with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as scratch:
   (Path(directory)/'prepared').mkdir()
   for name,data in ARTIFACTS.items():(Path(directory)/'prepared'/name).write_bytes(data)
   fake=Path(scratch)/'fake_launcher.py';fake.write_text(launcher)
   out=subprocess.run([sys.executable,'-c',SPLIT_SUPERVISOR,str(BASE/'remote_executor.py'),mode,action,
                       json.dumps(DIGESTS),str(fake),directory],capture_output=True,text=True,timeout=60,
                      env={'PATH':'/usr/bin:/bin','TMPDIR':scratch})
  self.assertEqual(out.returncode,0,out.stderr)
  report=json.loads(out.stdout)
  self.assertEqual((report['runner_children'],report['adopted']),([],[]),report)
  self.assertEqual(report['subreaper_after'],0)
  self.assertFalse(report['staged_left'])
  if report.get('prepared') or 'error' not in report: self.assertEqual(report['boxes_closed'],boxes)
  return report

 def test_success(self):
  envelope=self.run_split('ok')['envelope']
  self.assertEqual((envelope['exit_code'],envelope['stdout'],envelope['stderr']),(0,'{"correct": true}\n','importing\n'))
  self.assertEqual((envelope['worker_step'],envelope['device_uuid'],envelope['artifact_sha256']),('measure','uuid',DIGESTS))
  self.assertEqual(set(envelope),{'isolation','trusted_paths','source_hashes','artifact_sha256','worker_step','exit_code',
                                  'stdout','stderr','worker_cpu_seconds','wall_seconds','device_uuid','marks',
                                  'cpu_limits','memory_pressure'})
  # The launched limits (the kernel's 90 s budget; the hard one at least 95 s, the wall budget being
  # patched to 1 s here) and the sandbox's faults with the memory counters over its working time.
  self.assertEqual(envelope['cpu_limits'],[90,95])
  self.assertLessEqual({'minflt','majflt','window_seconds'},set(envelope['memory_pressure']))
  marks=envelope['marks']
  self.assertLessEqual(marks['prepare'][0],marks['prepare'][1]);self.assertLessEqual(marks['prepare'][1],marks['go'])
  self.assertLessEqual(marks['measure'][0],marks['go']);self.assertLessEqual(marks['go'],marks['measure'][1])
  self.assertEqual(marks['launcher'],{'import_seconds':0.1})
  self.assertEqual(set(envelope['worker_cpu_seconds']),{'user','system'})

 def test_exit_before_ready_is_the_measure_result(self):
  # A CPU-limit kill during startup reaches the evaluator as it did from a single run.
  report=self.run_split('exit152')
  self.assertEqual((report['envelope']['exit_code'],report['envelope']['stderr']),(152,'importing\n'))
  self.assertNotIn('go',report['envelope']['marks'])

 def test_failure_in_prepare(self):
  for mode,error in (('hang_before_ready','not ready within 1 s'),('garbage','Unexpected measure launcher output')):
   with self.subTest(mode):
    report=self.run_split(mode)
    self.assertNotIn('prepared',report);self.assertIn(error,report['error'])

 def test_failure_in_measure(self):
  report=self.run_split('hang_after_go')
  self.assertIn('TimeoutExpired',report['error'])
  report=self.run_split('crash_after_go')
  self.assertEqual((report['envelope']['exit_code'],report['envelope']['stderr']),(70,'importing\nboom\n'))
  report=self.run_split('ok','uuid_fails')
  self.assertIn('ZeroDivisionError',report['error'])

 def test_a_measure_timeout_names_its_last_phase_and_cpu(self):
  # kcoral reports only the exception text, so it carries where the measure was and its CPU split.
  from .kcoral_evaluator import judge_timed_out, timeout_detail, timeout_evidence
  for mode,phase in (('hang_in_candidate','candidate_run case 1'),('hang_after_go','none')):
   with self.subTest(mode):
    error=self.run_split(mode)['error']
    self.assertTrue(error.startswith('TimeoutExpired: '),error)
    message={'kind':'engine','message':error}
    self.assertTrue(judge_timed_out(message))
    detail=timeout_detail(message)
    self.assertTrue(detail.startswith(f'measure: last phase {phase}; sandbox cpu user '),detail)
    # ...and then the sandbox's memory-pressure evidence (remote_executor._pressure_text).
    self.assertIsInstance(timeout_evidence(detail)['minflt'],int)
  self.assertIsNone(timeout_detail({'kind':'engine','message':"TimeoutExpired: Command '['/usr/bin/bwrap']' timed out"}))

 def test_launcher_gone_before_go_falls_back_to_a_single_run(self):
  # The lease wait outlasted the go timeout, or the launcher died: measure_prepared runs the
  # measure as measure_isolated within its lease and records the launcher's exit.
  real=f'import sys\nsys.argv[1:]={[str(BASE/"measure_launcher.py"),str(BASE),"[]","gemm_worker.py","0.3"]!r}\n'+LAUNCH
  for mode,action,launcher,code,stderr in (('ok','kill',FAKE_LAUNCHER,-9,'importing\n'),
                                           ('real','late',real,124,'measure_launcher: no go within 0.3 s\n')):
   with self.subTest(action):
    envelope=self.run_split(mode,action,launcher,boxes=2)['envelope']
    self.assertEqual((envelope['exit_code'],envelope['stdout'],envelope['worker_step']),(0,'{"single": true}\n','measure'))
    self.assertEqual(set(envelope),{'isolation','trusted_paths','source_hashes','artifact_sha256','worker_step','exit_code',
                                    'stdout','stderr','worker_cpu_seconds','wall_seconds','device_uuid','marks',
                                    'cpu_limits','memory_pressure'})
    self.assertEqual((envelope['device_uuid'],envelope['artifact_sha256']),('uuid',DIGESTS))
    marks=envelope['marks'];fallback=marks['fallback']
    self.assertEqual((fallback['launcher_exit_code'],fallback['launcher_stderr']),(code,stderr))
    self.assertEqual(fallback['launcher_stdout'],'')
    self.assertNotIn('go',marks);self.assertIn('launcher',marks)
    self.assertLessEqual(marks['prepare'][1],marks['measure'][0])

 def test_go_never_sent(self):
  report=self.run_split('ok','drop')
  self.assertTrue(report['prepared']);self.assertNotIn('error',report)

 def test_forged_uploads_never_start_a_sandbox(self):
  import os,tempfile,types
  executor=types.ModuleType('remote_executor');exec((BASE/'remote_executor.py').read_text(),executor.__dict__)
  executor._sandbox_launch=lambda *a,**k:self.fail('sandbox started')
  files={'kernel.py':'k','gemm_worker.py':'w','measure_launcher.py':'l'}
  with tempfile.TemporaryDirectory() as directory, patch('tempfile.tempdir',tempfile.mkdtemp()):
   (Path(directory)/'prepared').mkdir()
   for name,data in ARTIFACTS.items():(Path(directory)/'prepared'/name).write_bytes(data)
   cwd=os.getcwd();os.chdir(directory)
   try:
    with self.assertRaisesRegex(RuntimeError,'does not match'):
     executor.prepare_measure(files,'gemm_worker.py',{'artifact_sha256':{**DIGESTS,'candidate.so':'0'*64},'large_compile':False})
    with self.assertRaisesRegex(ValueError,'launcher'):
     executor.prepare_measure({'kernel.py':'k','gemm_worker.py':'w'},'gemm_worker.py',{'artifact_sha256':DIGESTS,'large_compile':False})
    with self.assertRaisesRegex(ValueError,'Unknown trusted entry'):
     executor.prepare_measure(files,'measure_launcher.py',{'artifact_sha256':DIGESTS,'large_compile':False})
   finally:
    os.chdir(cwd)
