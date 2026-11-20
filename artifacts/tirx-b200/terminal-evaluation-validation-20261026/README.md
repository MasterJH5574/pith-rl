# Terminal evaluation: frozen-candidate validation

This is a replay of two saved candidates, not two new model rollouts. No model
generation, edits to the candidates, or API spending occurred. The original
sealed controller study is unchanged. Copies retain the original run metadata;
`replay-manifest.json` identifies their source and hashes.

| Saved episode | Terminal result on unchanged bytes |
|---|---|
| Direct A-r4, previously unevaluated final artifact | Correct: clean CPU checks, nine B200 numerical cases, and fresh GPU recheck |
| Codex E-r3, invalid final artifact | Failed CPU checks; not credited |

The invocation was `audit_final_candidates.py --run-directory RUN`, the same
adapter called by `run_api_study.py --evaluate-final-candidate`. Replaying known
artifacts validates scoring behavior; it does not measure new model capability,
pass rates, or token savings.

The batch comparison launcher now accepts `--evaluate-final-candidate` and
forwards it to every condition. Historical behavior remains available with the
option omitted. Resuming rejects inconsistent settings and unfinished terminal
checks instead of silently skipping them or resampling the model.

Validation: all 36 CPU controller tests passed. Mocked launcher checks verified
forwarding to all five conditions, historical defaults, completed-run reuse,
setting mismatch rejection, and incomplete-terminal-check rejection. A prior
eligible successful fresh recheck does not require another terminal evaluation.

Keep both metrics: successes verified within the rollout budget, and correctness
of saved final artifacts. Three out of five means three successful independent
episodes out of five, with potentially many drafts and tests inside each episode.

- [Replay provenance](replay-manifest.json)
- [Validation record](validation.json)
- [Passing result](runs/deepseek-direct-A-r4/terminal-evaluation/result.json)
- [Rejected result](runs/deepseek-codex-E-r3/terminal-evaluation/result.json)
