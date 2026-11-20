# Model actions

Only parsed model tool calls are listed. Complete raw sampled tokens, log probabilities, observations, command logs and evaluator requests are in the trajectory archive.

## Action 1: run_command

```sh
cat /opt/tirx-docs/EXPLORATION.md; echo ---; ls /workspace; echo ---; head -50 /workspace/example.py
```

## Action 2: run_command

```sh
sed -n '50,120p' /workspace/example.py
```

## Action 3: run_command

```sh
cp /workspace/example.py /workspace/kernel.py && python /opt/harness_check.py synccheck /workspace/kernel.py && python /opt/harness_check.py racecheck /workspace/kernel.py
```

## Action 4: evaluate

`evaluate()`

## Action 5: submit

`submit()`
