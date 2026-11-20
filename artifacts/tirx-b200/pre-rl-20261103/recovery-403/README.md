# Queue recovery after shared-judge contention

Seed 403 reached evaluate on turn 38. The CPU checks were clean. The judge rejected the request during its busy check before submission. The disposable workspace closed. Its original 14,224 generated tokens and source are retained, and the cohort records a missing terminal reward. Any later independent numerical evaluation is separate. The resumed group starts at seed 404 without replacing siblings. Completed seeds 401 and 402 retain their original outcomes.

The recovery snapshot uses the same prompts, reward, model, budgets and evaluator image. The collector reuses the existing study evaluator's bounded wait on a pre-submission busy response. Only the queue's pre-launch device check can return the special retry signal if a GPU is taken during startup. [Checks](retry-test.log) · [recovery snapshot manifest](checkout-sha256.json).

The local follower checks every two minutes, updates the live report, and records state or count changes. During a running stage it flags a missing queue process or one hour without stage log output. Signals are available in [monitor status](../monitor-status.json) and [transition history](../monitor-events.jsonl).
