# B200 reward v2: promotion decision

**Selected for new direct-controller final evaluations on 128³ GEMM and the
128×64 window-17 attention task, on the pinned B200 judge.** No training,
model generation, or changes to the numerical oracle. Other tasks, including
1024 GEMM, retain the uncalibrated legacy path. Historical scores are untouched.

For a valid immutable winner, run three fresh correctness/timing checks. Use
ln(1 + fixed task reference / median candidate latency). Fixed source-balanced
calibration reference: 38.950555 µs GEMM, 70.350403 µs attention. Require at
least two measurements to agree within 5%; otherwise withhold timing credit.
Per-request reference timing and every candidate timing remain auditable; score
rejects changes of oracle, worker version, device, or source. Correctness and
eligibility remain mandatory. A demonstrated failure receives -1; an unresolved
checker/infrastructure outcome without a verified winner is ungraded. Episodes
without any submitted candidate on a normal budget termination are gradable
failures. External service exceptions still propagate. Selection during a rollout
continues to use verified raw latency.

For a future original group of 20, canonicalize repeated measurements of the
same source, then assign equal performance credit to sorted bands no wider than
5% in latency (measured from fastest member). Use one vote per unique source
to determine each band value. Broadcast advantages normalized over the 20
episode credits, not over timing repeats or segments. This gives zero reward
advantage for all-equivalent groups; unlike chaining neighbors, a band cannot
grow arbitrarily wide. Borderline neighbors in a mixed group can straddle a
band edge. This batching helper is verified, not a claim that GRPO training
is running or that the true resolution for every future kernel is exactly 5%.

## Results

- [Archive replay](replay.json): 118 distinct successful GPU requests (50 GEMM
  acquisition, 52 GEMM continuation, 16 attention acquisition); 16 unsuccessful
  preflight records are [classified separately](failures.json), 6 demonstrated
  failures and 10 withheld without adjudication. Split by full source identity
  (first SHA byte parity) within benchmark version. The two GEMM worker hashes
  are reported separately. Reference and quartile milestones use only calibration
  sources. No GRPO group was invented from forked episodes.
- On current GEMM, for 225 held-out cross-source pairs differing by more than 5%
  in median candidate time, v1 distinguished 62, quartile milestones 182 and
  log1p 225. On attention (only three held-out sources), the counts were 3/3,
  0/3 and 3/3. Fixed-reference ordering is monotone by construction; these
  counts diagnose ties, **not** independent evidence of timing accuracy.
- [Fresh measurements](fresh-results.json): six independent, interleaved
  checks on each of two held-out kernels per task. All 24 passed. First-three
  vs last-three median candidate latency differed by 0.02%, 0.18% (GEMM)
  and 0.28%, 1.99% (attention); both clear within-task orderings persisted.
  Fresh median candidate times were within 1.1% of archived medians. With the
  contemporaneous reference/candidate ratio, maximum block difference was
  4.17%. The archives contain individual repeat spreads up to 9.82% on GEMM
  and 12.70% on attention. These ranges are not confidence intervals.
- The 5% resolution was [declared before fresh collection](protocol.md); it is
  a conservative operating choice for this pilot, not a population estimate.
  No independent on-policy group of 20 or RL learning outcome is claimed.
  Check new workloads and judge versions separately. Monitor same-source spread
  and reference drift; invalidate calibration on device/protocol changes.

The initial probe could not start the private Docker daemon. Its failed records
are saved in daemon-unavailable/ and excluded. The permanent daemon was then
started; all reported fresh measurements pass the standard CPU and GPU checks.

[Per-report data](replay.csv) · [replay script](replay.py) · [GPU protocol runner](fresh.py)
· [fresh timing analysis](analyze_fresh.py) · [score implementation](../../../examples/tirx_agent/performance_reward.py).

The [live terminal report](live-score/terminal.json) additionally exercises three new GPU rechecks through the promoted scorer, separately from the 24 calibration-validation checks.
