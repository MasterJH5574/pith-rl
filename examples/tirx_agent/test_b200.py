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
   evaluator=KcoralEvaluator(Path(root)/'gpu')
   src='candidate'; digest=hashlib.sha256(src.encode()).hexdigest()
   report={'sha256':digest,'task_id':evaluator.task_id,'correct':True,
           'compiler_version':'0.1.0rc3','reference_sha256':evaluator.hashes[evaluator.reference_name]}
   client=MagicMock();client.__enter__.return_value=client
   client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},
       'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
   envelope={'exit_code':0,'stdout':json.dumps(report),'stderr':'',
             'source_hashes':{**evaluator.hashes,'kernel.py':digest},
             'device_uuid':evaluator.expected_device_uuid,'isolation':'test'}
   Result=make_dataclass('Result',['status','results','request_id'])
   client.execute.return_value=Result('COMPLETED',{'evaluation':envelope},'test')
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    with self.assertRaisesRegex(EvaluationInfrastructureError,'Worker compiler changed'):
     evaluator._evaluate(src,Path(root)/'evaluation')

 def test_cpu_budget_exhaustion_remains_ungraded_on_recorded_worker_response(self):
  import hashlib,tempfile
  from dataclasses import make_dataclass
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator
  from .performance_reward import failure_credit
  with tempfile.TemporaryDirectory() as root:
   evaluator=KcoralEvaluator(Path(root)/'gpu')
   src='candidate'; digest=hashlib.sha256(src.encode()).hexdigest()
   client=MagicMock(); client.__enter__.return_value=client
   client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
   envelope={'exit_code':152,'stdout':'','stderr':'','source_hashes':{**evaluator.hashes,'kernel.py':digest},'device_uuid':evaluator.expected_device_uuid,'isolation':'test'}
   result=make_dataclass('Result',['status','results','request_id'])
   client.execute.return_value=result('COMPLETED',{'evaluation':envelope},'test')
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    r=evaluator._evaluate(src,Path(root)/'evaluation',True)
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
   root=tempfile.mkdtemp();evaluator=KcoralEvaluator(Path(root)/'gpu');src='candidate'
   hashes={**evaluator.hashes,'kernel.py':hashlib.sha256(src.encode()).hexdigest()}
   client=MagicMock();client.__enter__.return_value=client
   client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
   client.execute.side_effect=[Result('COMPLETED',{'evaluation':{'exit_code':c,'stdout':'','stderr':'boom','source_hashes':hashes,
       'device_uuid':evaluator.expected_device_uuid,'isolation':'test'}},f'r{i}') for i,c in enumerate(codes)]
   with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
    try:
     return client,root,evaluator._evaluate(src,Path(root)/'evaluation')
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
    evaluator=KcoralEvaluator(Path(root)/'gpu');src='candidate'
    hashes={**evaluator.hashes,'kernel.py':hashlib.sha256(src.encode()).hexdigest()}
    envelope={'exit_code':152,'stdout':'','stderr':'','source_hashes':hashes,
              'device_uuid':evaluator.expected_device_uuid,'isolation':'test'}
    if cpu: envelope['worker_cpu_seconds']=cpu
    client=MagicMock();client.__enter__.return_value=client
    client.health.return_value={'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
    client.execute.return_value=Result('COMPLETED',{'evaluation':envelope},'r')
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     r=evaluator._evaluate(src,Path(root)/'evaluation')
    self.assertEqual(r['worker_cpu_seconds'],cpu)
    self.assertIs(r['host_pressure_suspected'],pressure)
    self.assertEqual([k['host_pressure_suspected'] for k in r['worker_kill_retries']],[pressure]*2)
    self.assertIsNone(r['numerically_correct'])

 def test_remote_executor_reports_sandbox_cpu_split(self):
  source=(Path(__file__).resolve().parents[2]/'setup/tirx-b200/remote_executor.py').read_text()
  self.assertIn("resource.getrusage(resource.RUSAGE_CHILDREN)", source)
  self.assertIn("'worker_cpu_seconds':{'user'", source)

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
    evaluator = KcoralEvaluator(Path(root)/'gpu')
    source = 'candidate'
    envelope = {'exit_code':134,'stdout':'','stderr':error,
                'source_hashes':{**evaluator.hashes,'kernel.py':hashlib.sha256(source.encode()).hexdigest()},
                'device_uuid':evaluator.expected_device_uuid,'isolation':'test'}
    if tamper: envelope['source_hashes']['kernel.py']='wrong'
    client = MagicMock()
    client.__enter__.return_value = client
    client.health.return_value = {'versions':{'tvm_tirx':'0.1.0'},'target':{'arch':'sm_100a'},'load':{'requests_in_progress':0,'requests_waiting':0},'instance_id':'test'}
    client.execute.return_value = Result('COMPLETED',{'evaluation':envelope},'request')
    with patch('examples.tirx_agent.kcoral_evaluator.Client',return_value=client):
     if tamper or error=='unexpected worker failure':
      with self.assertRaises(EvaluationInfrastructureError): evaluator._evaluate(source,Path(root)/'evaluation')
     else:
      report=evaluator._evaluate(source,Path(root)/'evaluation')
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
   evaluator=KcoralEvaluator(Path(directory)/'gpu');client=MagicMock();client.health.return_value=busy
   client.execute.side_effect=RuntimeError('submission reached')
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaisesRegex(RuntimeError,'submission reached'):
     evaluator._evaluate('source',Path(directory)/'evaluation')
   client.execute.assert_called_once()
   self.assertEqual(client.execute.call_args.kwargs['timeout_seconds'],600)
   client.health.return_value={**busy,'versions':{'tvm_tirx':'0.2.0'}};client.execute.reset_mock()
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaises(module.EvaluationInfrastructureError):
     evaluator._evaluate('source',Path(directory)/'evaluation-2')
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
   evaluator=KcoralEvaluator(Path(directory)/'gpu');client=MagicMock()
   client.health.return_value={'target':{'arch':'sm_100a'},'versions':{'tvm_tirx':'wrong'}}
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaisesRegex(EvaluationInfrastructureError,'calibrated'):
     evaluator._evaluate('source',Path(directory)/'evaluation')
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
  from .kcoral_evaluator import KcoralEvaluator
  evaluator=KcoralEvaluator(Path(root)/'gpu');src='candidate'
  digest=hashlib.sha256(src.encode()).hexdigest()
  report={'sha256':digest,'task_id':evaluator.task_id,'correct':False,
          'reference_sha256':evaluator.hashes[evaluator.reference_name]}
  envelope={'exit_code':0,'stdout':json.dumps(report),'stderr':'',
            'source_hashes':{**evaluator.hashes,'kernel.py':digest},
            'device_uuid':evaluator.expected_device_uuid,'isolation':'test'}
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
     evaluator._evaluate(src,Path(root)/'evaluation')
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
     evaluator._evaluate(src,Path(root)/'evaluation')
   record=json.loads((Path(root)/'evaluation.busy.json').read_text())
   self.assertFalse((Path(root)/'evaluation.service.json').exists())
  self.assertEqual((record['status_code'],record['request_id']),(503,'req-7'))
  self.assertGreaterEqual(record['busy_at'],record['client_timing']['slot_acquired'])
  self.assertIn('health_checked',record['client_timing'])

class SplitJudgeTests(unittest.TestCase):
 """The judge program: a cpu_only prepare run, then a GPU measure run."""
 def executor(self):
  import types
  module=types.ModuleType('remote_executor')
  exec((BASE/'remote_executor.py').read_text(),module.__dict__)
  return module

 def test_program_releases_the_lease_only_around_prepare(self):
  import tempfile
  from unittest.mock import MagicMock
  from .kcoral_evaluator import KcoralEvaluator
  from . import kcoral_evaluator as module
  with tempfile.TemporaryDirectory() as directory:
   evaluator=KcoralEvaluator(Path(directory)/'gpu',task='attention');client=MagicMock()
   client.health.return_value={'target':{'arch':'sm_100a'},'versions':{'tvm_tirx':'0.1.0'}}
   client.execute.side_effect=RuntimeError('submitted')
   with patch.object(module,'Client') as cls:
    cls.return_value.__enter__.return_value=client
    with self.assertRaisesRegex(RuntimeError,'submitted'):
     evaluator._evaluate('source',Path(directory)/'evaluation',True)
   ops=client.execute.call_args.args[0].instructions
  functions={i['id']:i for i in ops if i['op']=='get_function'}
  runs=[i for i in ops if i['op']=='run']
  self.assertEqual([functions[r['fn']['$ref']]['name'] for r in runs],['prepare_isolated','measure_isolated'])
  self.assertTrue(functions[runs[0]['fn']['$ref']].get('cpu_only'))
  self.assertNotIn('cpu_only',functions[runs[1]['fn']['$ref']])
  self.assertEqual(runs[0]['args'][1:],['attention_worker.py',True])
  self.assertEqual(runs[1]['args'][2],{'$ref':runs[0]['id']})
  self.assertEqual(runs[0]['args'][0],runs[1]['args'][0])
  self.assertEqual(ops[-1],{'op':'return','key':'evaluation','value':{'$ref':runs[1]['id']}})

 def fake(self,executor,stdout,exit_code=0,artifacts=('prepare.json','candidate.so'),wall=10.0):
  """Replace the sandbox launcher; record each step's arguments."""
  import tempfile
  calls=[]
  class Box:
   def __init__(self):
    self.root=Path(tempfile.mkdtemp());self.workspace=self.root/'work';(self.workspace/'artifacts').mkdir(parents=True)
    for name in artifacts:(self.workspace/'artifacts'/name).write_bytes(name.encode())
   def close(self):
    import shutil;shutil.rmtree(self.root)
  def sandboxed(files,entry,args,*,gpu,large_compile,timeout,artifacts=None):
   calls.append({'args':args,'gpu':gpu,'timeout':timeout,'artifacts':artifacts,
                 'mounted':sorted(p.name for p in Path(artifacts).iterdir()) if artifacts else None})
   step=stdout if not gpu else '{"correct": true}'
   return {'exit_code':exit_code if not gpu else 0,'stdout':step,'stderr':'',
           'worker_cpu_seconds':{'user':1.0,'system':0.5 if gpu else 0.25},'wall_seconds':wall,'trusted_paths':['t']},Box()
  executor._sandboxed=sandboxed
  executor._device_uuid=lambda:'uuid'
  return calls

 def test_prepare_verdict_skips_the_gpu_sandbox(self):
  import json,tempfile,sys,types
  executor=self.executor()
  verdict={'failure_kind':'compile_error','device':None,'compute_capability':None,'correct':False}
  calls=self.fake(executor,json.dumps(verdict))
  device=types.SimpleNamespace(device_name='NVIDIA B200',compute_version='10.0')
  files={'kernel.py':'k','b200_worker.py':'w'}
  with patch('tempfile.tempdir',tempfile.mkdtemp()), patch.dict(sys.modules,{'tvm_tirx':types.SimpleNamespace(cuda=lambda i:device)}):
   prepared=executor.prepare_isolated(files,'b200_worker.py')
   self.assertFalse(prepared['ready']);self.assertIsNone(prepared['artifacts'])
   envelope=executor.measure_isolated(files,'b200_worker.py',prepared)
  self.assertEqual([c['gpu'] for c in calls],[False])
  self.assertEqual(json.loads(envelope['stdout']),{**verdict,'device':'NVIDIA B200','compute_capability':'10.0'})
  self.assertEqual((envelope['worker_step'],envelope['exit_code']),('prepare',0))
  self.assertEqual(envelope['worker_cpu_seconds'],{'user':1.0,'system':0.25})
  self.assertNotIn('measure',envelope['steps'])

 def test_prepare_kill_is_reported_with_its_own_cpu(self):
  import tempfile
  executor=self.executor();calls=self.fake(executor,'',exit_code=152)
  files={'kernel.py':'k','b200_worker.py':'w'}
  with patch('tempfile.tempdir',tempfile.mkdtemp()):
   envelope=executor.measure_isolated(files,'b200_worker.py',executor.prepare_isolated(files,'b200_worker.py',True))
  self.assertEqual((envelope['exit_code'],envelope['worker_step']),(152,'prepare'))
  self.assertEqual(envelope['worker_cpu_seconds'],{'user':1.0,'system':0.25})
  self.assertEqual(calls[0]['timeout'],875)

 def test_measure_loads_verified_artifacts_within_the_single_worker_budget(self):
  import tempfile
  executor=self.executor();calls=self.fake(executor,'{"prepared": true}',wall=30.0)
  files={'kernel.py':'k','b200_worker.py':'w'}
  with patch('tempfile.tempdir',tempfile.mkdtemp()):
   prepared=executor.prepare_isolated(files,'b200_worker.py')
   self.assertTrue(prepared['ready']);self.assertEqual(set(prepared['artifact_sha256']),{'prepare.json','candidate.so'})
   envelope=executor.measure_isolated(files,'b200_worker.py',prepared)
   self.assertFalse(Path(prepared['artifacts']).exists())
  self.assertEqual([(c['args'],c['gpu']) for c in calls],[(('prepare',),False),(('measure',),True)])
  self.assertEqual(calls[1]['mounted'],['candidate.so','prepare.json'])
  self.assertEqual(calls[1]['timeout'],90.0)
  self.assertEqual((envelope['worker_step'],envelope['stdout']),('measure','{"correct": true}'))
  self.assertEqual(envelope['steps']['prepare']['worker_cpu_seconds'],{'user':1.0,'system':0.25})
  self.assertEqual(envelope['steps']['measure']['worker_cpu_seconds'],{'user':1.0,'system':0.5})

 def test_changed_artifact_or_sources_never_reach_the_gpu(self):
  import tempfile
  executor=self.executor();calls=self.fake(executor,'{"prepared": true}')
  files={'kernel.py':'k','b200_worker.py':'w'}
  with patch('tempfile.tempdir',tempfile.mkdtemp()):
   prepared=executor.prepare_isolated(files,'b200_worker.py')
   with self.assertRaisesRegex(RuntimeError,'different sources'):
    executor.measure_isolated({**files,'kernel.py':'other'},'b200_worker.py',prepared)
   (Path(prepared['artifacts'])/'candidate.so').write_bytes(b'forged')
   with self.assertRaisesRegex(RuntimeError,'changed between steps'):
    executor.measure_isolated(files,'b200_worker.py',prepared)
  self.assertEqual([c['gpu'] for c in calls],[False])

 def test_prepare_copies_only_regular_expected_files(self):
  import os,tempfile
  executor=self.executor()
  with tempfile.TemporaryDirectory() as source, tempfile.TemporaryDirectory() as target:
   Path(source,'prepare.json').write_text('{}');Path(source,'other.so').write_text('x')
   os.symlink('/etc/passwd',Path(source,'candidate.so'))
   with self.assertRaises(OSError):
    executor._copy_artifacts(Path(source),Path(target))
   os.unlink(Path(source,'candidate.so'))
   self.assertEqual(set(executor._copy_artifacts(Path(source),Path(target))),{'prepare.json'})
   self.assertEqual(os.listdir(target),['prepare.json'])

 def test_workers_split_compile_from_timing(self):
  for name in ('b200_worker.py','attention_worker.py'):
   source=(BASE/name).read_text()
   prepare=source[source.index('def prepare('):source.index('def measure(')]
   measure=source[source.index('def measure('):source.index('def main(')]
   self.assertIn('export_library',prepare);self.assertNotIn('samples_ms',prepare);self.assertNotIn('tvm.cuda(',prepare)
   self.assertNotIn('tvm.compile(',measure);self.assertNotIn('load_kernel(',measure)
   self.assertIn('samples_ms(',measure);self.assertIn('Executable(tvm_ffi.load_module(',measure)
