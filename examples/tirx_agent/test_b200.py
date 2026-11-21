"""CPU source-boundary tests; real GPU tests live in smoke_b200."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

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

ARTIFACTS={'prepare.json':b'{"identity": {}}','reference.so':b'reference','candidate.so':b'candidate'}

def ready_build(files,artifacts=ARTIFACTS):
 """What our build returns when the worker's prepare step exported its libraries."""
 import hashlib
 return {'exit_code':0,'timed_out':False,'truncated':False,'stdout':'{"prepared": true}\n','stderr':'',
         'artifacts':dict(artifacts),'artifact_sha256':{k:hashlib.sha256(v).hexdigest() for k,v in artifacts.items()},
         'source_hashes':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in files.items()},
         'worker_cpu_seconds':{'user':5.0,'system':0.5},'wall_seconds':7.0,'large_compile':False}

DIGESTS=ready_build({})['artifact_sha256']

def make_evaluator(directory,**kwargs):
 from .kcoral_evaluator import KcoralEvaluator
 return KcoralEvaluator(Path(directory)/'gpu',execution_runtime={'backend':'docker'},image='test-image',**kwargs)

def evaluate(evaluator,source,stem,large_compile=False,build=ready_build):
 """One evaluation with our sandboxed build replaced by build(files)."""
 import asyncio
 async def fake(runtime,image,task,files,entry,*,large_compile=False,log_dir=None):
  return build(files)
 with patch('examples.tirx_agent.kcoral_evaluator.build_judge_artifacts',side_effect=fake) as builder:
  try:
   return asyncio.run(evaluator._evaluate(source,stem,large_compile))
  finally:
   evaluate.builds=builder.call_count

class B200SourceTests(unittest.TestCase):
 def test_public_factory_copy_and_import_preserve_boundary(self):
  spec=importlib.util.spec_from_file_location('factory_contract',BASE/'factory_contract.py')
  factory=importlib.util.module_from_spec(spec);spec.loader.exec_module(factory)
  wrapper="from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel\ngemm = make_kernel('bf16',1024,1024,1024)\n"
  reference=(BASE/'zoo_reference.py').read_text()
  self.assertEqual(factory.factory_shape(wrapper),1024)
  self.assertEqual(factory.factory_shape(wrapper+'__all__ = ["gemm"]\n'),1024)
  alias = "from tirx_kernels.gemm.fp16_bf16_gemm import make_kernel as build\nSIZE = 1024\ngemm=build(dtype='bf16',M=SIZE,N=SIZE,Kdim=SIZE)\n__all__=['gemm']\n"
  self.assertEqual(factory.factory_shape(alias),1024)
  self.assertIsNone(factory.factory_shape(alias.replace('SIZE = 1024','build = 1024')))
  self.assertIsNone(factory.factory_shape(wrapper+"__all__ = build_exports()\n"))
  self.assertEqual(factory.factory_shape(reference+"\ngemm=make_kernel('bf16',1024,1024,1024)\n"),1024)
  self.assertIsNone(factory.factory_shape(wrapper+"open('/tmp/tamper','w')\n"))
  self.assertIsNone(factory.factory_shape(reference.replace('import torch','import subprocess')+"\ngemm=make_kernel('bf16',1024,1024,1024)\n"))
  with self.assertRaises(ValueError):factory.factory_shape(wrapper.replace('1024,1024,1024','1024,128,1024'))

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
           REFERENCE.replace('    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))',"    open('/opt/trusted/b200_worker.py', 'w')"),
           REFERENCE.replace('    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))',"    T.call_extern('int32', 'system', 'id')"),
           REFERENCE.replace('    T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))',"    for T in range(3):\n        C[0, 0] = 1")]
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
  attacks=[source.replace('return txl.cuda.elect_sync() != txl.uint32(0)', "return open('/opt/trusted/b200_worker.py').read()"),
           source.replace('def elected():', 'def elected(txl):'),
           source.replace('for i in range(4)', 'for T in range(4)'),
           source.replace('def elected():', '@txl.kernel\ndef elected():'),
           source.replace('        wait_for_load()', '        A[0] = txl.bfloat16(0)'),
           source.replace('def elected():', 'def gemm():')]
  for attack in attacks:
   with self.subTest(source=attack),self.assertRaises(ValueError): exploration.validate(attack)
 def test_qwen_xml_tool_calls(self):
  from .core import parse_action
  command="cat <<'PY' > /workspace/kernel.py\nx = 1 < 2\nPY"
  text='<tool_call>\n<function=run_command>\n<parameter=command>\n'+command+'\n</parameter>\n</function>\n</tool_call>'
  self.assertEqual(parse_action(text),('run_command',{'command':command}))
  self.assertEqual(parse_action('<tool_call><function=evaluate></function></tool_call>'),('evaluate',{}))
  with self.assertRaises(ValueError): parse_action(text+text)
class CheckerFeedbackTests(unittest.IsolatedAsyncioTestCase):
 async def test_blocked_cpu_check_preserves_cause_without_claiming_numerical_failure(self):
  import hashlib, json, subprocess, tempfile
  from unittest.mock import AsyncMock
  from .explore_b200 import CheckedEvaluator
  source = "candidate source"
  digest = hashlib.sha256(source.encode()).hexdigest()
  for kind, verdict in [('checker_unsupported','incomplete'), ('checker_findings','error')]:
   with self.subTest(kind=kind), tempfile.TemporaryDirectory() as root:
    evaluator = CheckedEvaluator(Path(root),'test-image','http://unused')
    evaluator.gpu = AsyncMock()
    checks = {name: {'source_sha256':digest, 'tool':name,
              'stage':name, 'failure_kind':kind, 'next_step':'specific feedback',
              'report':{'verdict':verdict}} for name in ('synccheck','racecheck')}
    completed = subprocess.CompletedProcess([],0,json.dumps(checks),'')
    with patch('examples.tirx_agent.checked_evaluator.subprocess.run',return_value=completed):
     report = await evaluator(source,{})
    self.assertEqual(report['failure_kind'],kind)
    self.assertIsNone(report['numerically_correct'])
    self.assertEqual(report['next_step'],'specific feedback')
    evaluator.gpu.assert_not_called()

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
   evaluator.gpu = AsyncMock()
   with patch('examples.tirx_agent.checked_evaluator.subprocess.run',side_effect=subprocess.TimeoutExpired('docker',620)) as cpu:
    report = await evaluator('source',{})
   # Two timeouts on the same bytes in fresh sandboxes: a reproduced budget overrun.
   self.assertEqual(cpu.call_count,2)
   self.assertEqual(report['failure_kind'],'cpu_check_budget_exceeded')
   self.assertEqual([t['attempt'] for t in report['cpu_check_timeouts']],['preflight-001','preflight-001-retry1'])
   self.assertIsNone(report['numerically_correct'])
   self.assertTrue((Path(root)/'preflight-001-retry1.stderr').exists())
   evaluator.gpu.assert_not_called()
   from .performance_reward import failure_credit
   self.assertEqual(failure_credit(report),-1.)
   self.assertEqual(failure_credit({'failure_kind':'cpu_check_timeout'}),None)

 async def test_cpu_gate_out_of_memory_twice_fails_the_candidate(self):
  import subprocess, tempfile
  from unittest.mock import AsyncMock
  from .checked_evaluator import CheckedEvaluator
  from .performance_reward import failure_credit
  oom=subprocess.CompletedProcess(['docker'],1,stdout='',stderr='Traceback (most recent call last):\nMemoryError\n')
  with tempfile.TemporaryDirectory() as root:
   e=CheckedEvaluator(Path(root),'test-image','http://unused')
   e.gpu=AsyncMock()
   with patch('examples.tirx_agent.checked_evaluator.subprocess.run',side_effect=[oom,oom]) as cpu:
    report=await e('source',{})
   self.assertEqual(cpu.call_count,2)
   self.assertEqual(report['failure_kind'],'cpu_check_memory_exceeded')
   self.assertIsNone(report['numerically_correct'])
   e.gpu.assert_not_called()
   self.assertEqual(failure_credit(report),-1.)

 async def test_single_cpu_gate_out_of_memory_is_rechecked_then_graded_normally(self):
  import hashlib, json, subprocess, tempfile
  from unittest.mock import AsyncMock
  from .checked_evaluator import CheckedEvaluator
  with tempfile.TemporaryDirectory() as root:
   e=CheckedEvaluator(Path(root),'test-image','http://unused')
   e.gpu=AsyncMock(return_value={'correct':True})
   src='kernel'; sha=hashlib.sha256(src.encode()).hexdigest()
   checks={n:{'source_sha256':sha,'tool':n,'report':{'verdict':'clean'}} for n in ('synccheck','racecheck')}
   oom=subprocess.CompletedProcess(['docker'],1,stdout='',stderr='MemoryError\n')
   ok=subprocess.CompletedProcess(['docker'],0,stdout=json.dumps(checks),stderr='')
   with patch('examples.tirx_agent.checked_evaluator.subprocess.run',side_effect=[oom,ok]) as cpu:
    report=await e(src,{})
   self.assertEqual(cpu.call_count,2)
   self.assertTrue(report['correct'])
   e.gpu.assert_awaited_once()

 async def test_single_cpu_timeout_is_rechecked_then_graded_normally(self):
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
   self.assertEqual(cpu.call_count,2)
   self.assertTrue(report['correct'])
   self.assertEqual([t['attempt'] for t in report['cpu_check_timeouts']],['preflight-001'])
   e.gpu.assert_called_once()

class GpuFaultFeedbackTests(unittest.TestCase):
 def test_worker_version_drift_is_rejected_even_if_health_is_current(self):
  import hashlib, json, tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator, EvaluationInfrastructureError
  with tempfile.TemporaryDirectory() as root:
   evaluator=make_evaluator(root)
   src='candidate'; digest=hashlib.sha256(src.encode()).hexdigest()
   report={'sha256':digest,'task_id':evaluator.task_id,'correct':True,
           'compiler_version':'0.1.0rc3','reference_sha256':evaluator.hashes[evaluator.reference_name]}
   client=MagicMock();client.__enter__.return_value=client
   client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},
       'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
   envelope={'exit_code':0,'stdout':json.dumps(report),'stderr':'',
             'source_hashes':{**evaluator.hashes,'kernel.py':digest},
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
   client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
   envelope={'exit_code':152,'stdout':'','stderr':'','source_hashes':{**evaluator.hashes,'kernel.py':digest},'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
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
   hashes={**evaluator.hashes,'kernel.py':hashlib.sha256(src.encode()).hexdigest()}
   client=MagicMock();client.__enter__.return_value=client
   client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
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
    hashes={**evaluator.hashes,'kernel.py':hashlib.sha256(src.encode()).hexdigest()}
    envelope={'exit_code':152,'stdout':'','stderr':'','source_hashes':hashes,
              'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
    if cpu: envelope['worker_cpu_seconds']=cpu
    client=MagicMock();client.__enter__.return_value=client
    client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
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
                'source_hashes':{**evaluator.hashes,'kernel.py':hashlib.sha256(source.encode()).hexdigest()},
                'device_uuid':evaluator.expected_device_uuid,'isolation':'test','artifact_sha256':DIGESTS}
    if tamper: envelope['source_hashes']['kernel.py']='wrong'
    client = MagicMock()
    client.__enter__.return_value = client
    client.health.return_value = {'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
    client.execute.return_value = Result('COMPLETED',{'evaluation':envelope},'request')
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     if tamper or error=='unexpected worker failure':
      with self.assertRaises(EvaluationInfrastructureError): evaluate(evaluator,source,Path(root)/'evaluation')
     else:
      report=evaluate(evaluator,source,Path(root)/'evaluation')
      self.assertEqual(report['failure_kind'],'gpu_runtime_error')
      self.assertFalse(report['correct'])
      self.assertIsNone(report['numerically_correct'])

if __name__=='__main__': unittest.main()

class KcoralAvailabilityTests(unittest.TestCase):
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
  busy={'target':{'arch':'sm_100a'},'versions':{'tvm_tirx':'0.1.0'},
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
 # Holds a slot, then re-requests the moment it frees it, as a recheck does.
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
  report={'sha256':digest,'task_id':evaluator.task_id,'correct':False,
          'reference_sha256':evaluator.hashes[evaluator.reference_name]}
  envelope={'exit_code':0,'stdout':json.dumps(report),'stderr':'',
            'source_hashes':{**evaluator.hashes,'kernel.py':digest},
            'device_uuid':evaluator.expected_device_uuid,'isolation':'test',
            'artifact_sha256':DIGESTS}
  client=MagicMock();client.__enter__.return_value=client
  client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'instance_id':'test'}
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
  client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'instance_id':'test'}
  def execute(program,**kwargs):
   import hashlib,json
   files=next(i for i in program.instructions if i['op']=='run')['args'][0]
   r=dict(report);r['sha256']=hashlib.sha256(files['kernel.py'].encode()).hexdigest()
   envelope={'exit_code':0,'stdout':json.dumps(r),'stderr':'','isolation':'test','device_uuid':'aff76307-71d5-37df-fd90-83fe611b5e73',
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
          'compiler_version':'0.1.0','correct':True,'eligible':True,'numerically_correct':True,
          'latency_ms':0.007,'baseline_ms':0.04,'generated_code':{'candidate_cuda':'code'}}

 def test_program_uploads_built_libraries_then_measures_once_on_the_gpu(self):
  import tempfile
  from . import kcoral_evaluator as module
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory,task='attention');client=self.client({})
   client.execute.side_effect=RuntimeError('submitted')
   attention={k:v for k,v in ARTIFACTS.items() if k!='reference.so'}
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaisesRegex(RuntimeError,'submitted'):
     evaluate(evaluator,'source',Path(directory)/'evaluation',True,build=lambda f:ready_build(f,attention))
   ops=client.execute.call_args.args[0].instructions
  self.assertEqual([(i['op'],i['kind'],i['path']) for i in ops[:2]],
                   [('upload','file','prepared/candidate.so'),('upload','file','prepared/prepare.json')])
  self.assertEqual((ops[2]['op'],ops[2]['kind']),('upload','module'))
  functions=[i for i in ops if i['op']=='get_function'];runs=[i for i in ops if i['op']=='run']
  self.assertEqual([f['name'] for f in functions],['measure_isolated'])
  self.assertNotIn('cpu_only',functions[0])
  self.assertEqual(len(runs),1)
  self.assertEqual(runs[0]['args'][1:],['attention_worker.py',{'artifact_sha256':ready_build({},attention)['artifact_sha256'],'large_compile':True}])
  self.assertEqual(runs[0]['args'][0]['kernel.py'],'source')
  self.assertEqual(ops[-1],{'op':'return','key':'evaluation','value':{'$ref':runs[0]['id']}})

 def test_build_verdict_is_the_answer_without_a_judge_request(self):
  import hashlib,json,tempfile
  from . import kcoral_evaluator as module
  from .performance_reward import failure_credit
  with tempfile.TemporaryDirectory() as directory:
   evaluator=make_evaluator(directory)
   def build(files):
    verdict={'task_id':evaluator.task_id,'sha256':hashlib.sha256(files['kernel.py'].encode()).hexdigest(),
             'reference_sha256':evaluator.hashes[evaluator.reference_name],'compiler_version':'0.1.0',
             'device':None,'compute_capability':None,'correct':False,'eligible':False,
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

 def test_rechecks_share_one_build_but_each_is_its_own_request(self):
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
  def sandboxed(files,entry,args,*,gpu,large_compile,timeout,artifacts=None):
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
  files={'kernel.py':'k','b200_worker.py':'w'}
  with tempfile.TemporaryDirectory() as directory, patch('tempfile.tempdir',tempfile.mkdtemp()):
   self.uploads(directory,ARTIFACTS);cwd=os.getcwd();os.chdir(directory)
   try:
    envelope=executor.measure_isolated(files,'b200_worker.py',{'artifact_sha256':DIGESTS,'large_compile':True})
   finally:
    os.chdir(cwd)
  self.assertEqual(calls,[{'args':('measure',),'gpu':True,'timeout':875,'mounted':ARTIFACTS}])
  self.assertEqual((envelope['worker_step'],envelope['exit_code'],envelope['device_uuid']),('measure',0,'uuid'))
  self.assertEqual(envelope['artifact_sha256'],DIGESTS)
  self.assertEqual(envelope['worker_cpu_seconds'],{'user':1.0,'system':0.5})

 def test_forged_linked_or_unexpected_uploads_never_reach_the_gpu(self):
  import os,tempfile
  attention={k:v for k,v in ARTIFACTS.items() if k!='reference.so'}
  cases={'forged':(ARTIFACTS,{**DIGESTS,'candidate.so':'0'*64},'b200_worker.py','does not match'),
         'missing':(attention,DIGESTS,'b200_worker.py','No such file'),
         'set':(ARTIFACTS,DIGESTS,'attention_worker.py','Unexpected prepared artifact set'),
         'link':(ARTIFACTS,DIGESTS,'b200_worker.py','Too many levels|symbolic link')}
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
  def sandboxed(files,entry,args,*,gpu,large_compile,timeout,artifacts=None):
   calls.append((args,gpu));return {'exit_code':0,'stdout':'{"prepared": true}','stderr':''},Box()
  executor._sandboxed=sandboxed
  result=executor.prepare_isolated({'kernel.py':'k','b200_worker.py':'w'},'b200_worker.py')
  self.assertEqual(calls,[(('prepare',),False)]);self.assertEqual(result['artifact_sha256'],DIGESTS)

 def test_build_and_judge_agree_on_entries_files_artifacts_and_loader(self):
  import importlib.util
  executor=self.executor()
  spec=importlib.util.spec_from_file_location('enroot_worker',Path(__file__).with_name('enroot_worker.py'))
  worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
  from .enroot_environment import JUDGE_LOADER
  from . import judge_build
  self.assertEqual(worker.JUDGE_ENTRIES,executor.ENTRIES-{'probe_worker.py'})
  self.assertEqual(worker.JUDGE_FILES,executor.ALLOWED-{'probe_worker.py'})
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
   files={'kernel.py':'k','b200_worker.py':'w'}
   bad=[{'files':files,'entry':'probe_worker.py','loader':JUDGE_LOADER},
        {'files':{**files,'sitecustomize.py':'x'},'entry':'b200_worker.py','loader':JUDGE_LOADER},
        {'files':files,'entry':'b200_worker.py','loader':{**JUDGE_LOADER,'libnvrtc.so.13':'/usr/local/cuda-13.2/lib64/libnvrtc.so.13'}},
        {'files':files,'entry':'b200_worker.py','loader':{**JUDGE_LOADER,'libcuda.so.1':'/opt/trusted/kernel.py'}}]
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
  self.assertEqual(TOOL_LOADER['libcuda.so.1'],'/usr/local/cuda-13.2/lib64/stubs/libcuda.so')
  with tempfile.TemporaryDirectory() as rootfs:
   rootfs=Path(rootfs).resolve()
   for target in [*TOOL_LOADER.values(),'/usr/local/cuda-13.2/compat/libcuda.so.1']:
    path=rootfs/target.lstrip('/');path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'')
   (rootfs/'usr/local/cuda-13.2/lib64/libcuda.so.1').symlink_to('../compat/libcuda.so.1')
   self.assertEqual(worker.check_loader(TOOL_LOADER,rootfs,worker.TOOL_LOADER_NAMES),TOOL_LOADER)
   self.assertEqual(worker.check_loader(JUDGE_LOADER,rootfs,worker.JUDGE_LOADER_NAMES),JUDGE_LOADER)
   for bad in ({**TOOL_LOADER,'libcuda.so.1':'/usr/local/cuda-13.2/compat/libcuda.so.1'},
               {**TOOL_LOADER,'libcuda.so.1':'/usr/local/cuda-13.2/lib64/libcuda.so.1'},
               {**TOOL_LOADER,'libnvrtc.so.13':'/usr/local/cuda-13.2/compat/libcuda.so.1'},
               {**TOOL_LOADER,'libcublas.so.13':'/usr/local/cuda-13.2/lib64/libcudart.so.13'},
               JUDGE_LOADER):
    with self.subTest(bad=bad), self.assertRaises(ValueError):
     worker.check_loader(bad,rootfs,worker.TOOL_LOADER_NAMES)
  source=Path(worker.__file__).read_text()
  self.assertIn("['/bin/bash', '-c', request['command']]",source)
  self.assertIn("'LD_LIBRARY_PATH=/run/tirx-loader'",source)

 def test_docker_build_matches_the_judge_sandbox_layout(self):
  from . import judge_build
  command=judge_build.docker_command('image',Path('/t'),Path('/l'),'attention_worker.py',True)
  for flag in ('--user=65534:65534','--network=none','--read-only','--cap-drop=ALL','/t:/opt/trusted:ro',
               'LD_LIBRARY_PATH=/run/judge-loader','CUDA_VISIBLE_DEVICES=','NVIDIA_VISIBLE_DEVICES=void'):
   self.assertIn(flag,command)
  self.assertIn('--cpu=850:855',command[-1]);self.assertIn('/opt/trusted/attention_worker.py prepare',command[-1])
  self.assertNotIn('--gpus',command)

 def test_workers_split_compile_from_timing(self):
  for name in ('b200_worker.py','attention_worker.py'):
   source=(BASE/name).read_text()
   prepare=source[source.index('def prepare('):source.index('def measure(')]
   measure=source[source.index('def measure('):source.index('def main(')]
   self.assertIn('export_library',prepare);self.assertNotIn('samples_ms',prepare);self.assertNotIn('tvm.cuda(',prepare)
   self.assertNotIn('tvm.compile(',measure);self.assertNotIn('load_kernel(',measure)
   self.assertIn('samples_ms(',measure);self.assertIn('Executable(tvm_ffi.load_module(',measure)
