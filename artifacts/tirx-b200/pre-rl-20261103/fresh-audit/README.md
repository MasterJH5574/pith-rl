# Independent checks of the fresh cohorts

GEMM seed 402's terminal candidate compiled for B200. Both native safety checks reported unsupported thread-binding loops. The final evaluator reproduced this on the same source digest. No GPU numerical result exists. Its terminal reward remains unknown. This result is separate from the earlier worker CPU-limit failures. [Independent report](gemm-402/preflight-001.json) · [original source](../fresh/gemm/seed-402/first/evaluations/preflight-001.py).

The report follower checks frozen-run records for CPU timeouts or a GPU worker exiting on its CPU limit. If either occurs it rechecks that exact source under the final evaluator, storing the result by task and digest here. These results are independent audits. The model's observations and original cohort labels remain as recorded.
