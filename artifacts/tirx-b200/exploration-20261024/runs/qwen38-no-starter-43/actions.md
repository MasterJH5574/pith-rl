# Model actions

Only parsed model tool calls are listed. Complete raw sampled tokens, log probabilities, observations, command logs and evaluator requests are in the trajectory archive.

## Action 1: run_command

```sh
cat /opt/tirx-docs/EXPLORATION.md
```

## Action 2: run_command

```sh
ls /opt/tirx-docs/tirx-wiki/references/ /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/ 2>/dev/null; echo ---; cat /opt/tirx-docs/tirx-wiki/references/INDEX.md 2>/dev/null | head -80
```

## Action 3: run_command

```sh
find /opt/tirx-docs/tirx-wiki/references/repos/tirx-kernels/tirx_kernels -type f | head -40; echo ---; ls /opt/venv/lib/python3.12/site-packages/tirx_kernels/
```

## Action 4: run_command

```sh
ls /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/; echo ---; head -50 /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/*.py 2>/dev/null | head -80
```

## Action 5: run_command

```sh
wc -l /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/fp16_bf16_gemm.py; sed -n '1,120p' /opt/venv/lib/python3.12/site-packages/tirx_kernels/gemm/fp16_bf16_gemm.py
```
