# Completed rollout outcomes

| Configuration | Candidate at `kernel.py` | Native compilation confirmed | GPU correct | Malformed calls | Generated tokens per episode |
|---|---:|---:|---:|---:|---|
| GPT-OSS-120B control | 2/3 | 0/3 | 0/3 | 2 | 15,460, 19,388, 20,798 |
| GPT-OSS-120B improved | 3/3 | 0/3 | 0/3 | 0 | 15,036, 17,246, 23,172 |
| Qwen3-Coder-30B-A3B-Instruct | 3/3 | 0/3 | 0/3 | 0 | 21,302, 20,238, 25,022 |
| Qwen3-Coder-Next | 2/3 | 0/3 | 0/3 | 0 | 10,406, 7,228, 46,346 |

Token counts are in seed order 50, 51, 52 and count sampled output, including
reasoning and tool arguments. The source milestone is a snapshot of the required `/workspace/kernel.py`,
not proof of valid Python or a compiled kernel; other scratch files may exist
before that milestone. Native compilation requires compiler evidence;
simply importing a factory is insufficient. Preflight and engineering-replay
successes are excluded from this table.

| Run | First source: turn / generated tokens | First compile / correct | Stop | Active context | Readable trace |
|---|---|---|---|---:|---|
| [coder-next-tools-50](runs/coder-next-tools-50/milestones.json) | 35 / 9,159 | Not reached / Not reached | turn_limit | 37,145 | [Actual model input](runs/coder-next-tools-50/model-visible-trace.txt) |
| [coder-next-tools-51](runs/coder-next-tools-51/milestones.json) | Not reached | Not reached / Not reached | turn_limit | 39,010 | [Actual model input](runs/coder-next-tools-51/model-visible-trace.txt) |
| [coder-next-tools-52](runs/coder-next-tools-52/milestones.json) | 16 / 7,364 | Not reached / Not reached | turn_limit | 76,338 | [Actual model input](runs/coder-next-tools-52/model-visible-trace.txt) |
| [coder30-tools-50](runs/coder30-tools-50/milestones.json) | 8 / 8,411 | Not reached / Not reached | submitted | 42,256 | [Actual model input](runs/coder30-tools-50/model-visible-trace.txt) |
| [coder30-tools-51](runs/coder30-tools-51/milestones.json) | 10 / 1,899 | Not reached / Not reached | turn_limit | 41,610 | [Actual model input](runs/coder30-tools-51/model-visible-trace.txt) |
| [coder30-tools-52](runs/coder30-tools-52/milestones.json) | 8 / 9,622 | Not reached / Not reached | submitted | 48,994 | [Actual model input](runs/coder30-tools-52/model-visible-trace.txt) |
| [gptoss-control-50](runs/gptoss-control-50/milestones.json) | Not reached | Not reached / Not reached | turn_limit | 83,932 | [Actual model input](runs/gptoss-control-50/model-visible-trace.txt) |
| [gptoss-control-51](runs/gptoss-control-51/milestones.json) | 25 / 10,480 | Not reached / Not reached | turn_limit | 67,152 | [Actual model input](runs/gptoss-control-51/model-visible-trace.txt) |
| [gptoss-control-52](runs/gptoss-control-52/milestones.json) | 37 / 14,455 | Not reached / Not reached | turn_limit | 73,248 | [Actual model input](runs/gptoss-control-52/model-visible-trace.txt) |
| [gptoss-tools-50](runs/gptoss-tools-50/milestones.json) | 32 / 10,937 | Not reached / Not reached | turn_limit | 77,619 | [Actual model input](runs/gptoss-tools-50/model-visible-trace.txt) |
| [gptoss-tools-51](runs/gptoss-tools-51/milestones.json) | 40 / 15,890 | Not reached / Not reached | turn_limit | 65,994 | [Actual model input](runs/gptoss-tools-51/model-visible-trace.txt) |
| [gptoss-tools-52](runs/gptoss-tools-52/milestones.json) | 40 / 19,734 | Not reached / Not reached | turn_limit | 70,822 | [Actual model input](runs/gptoss-tools-52/model-visible-trace.txt) |
