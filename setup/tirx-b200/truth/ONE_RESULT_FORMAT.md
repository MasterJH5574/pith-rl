# One result format for all checks (steps 1 and 2 built)

## The problem

A check result passes through three programs before the model reads it: the engine (synccheck, racecheck, numsim), our wrapper (`harness_check.py`) and `evaluate`. Each adds sentences of its own. A sentence is often written from another sentence, by searching the engine's message for known words, or from the kernel's source, by guessing. That is how texts become false: the fact was never passed on as a fact.

## The idea

Every check returns one small record. Only one function turns a record into text. A program may add facts to a record, but it may not write sentences.

| Field | What it holds | Example |
| --- | --- | --- |
| outcome | passed, failed, no verdict or not run | no verdict |
| kind | the type of defect, or the reason for no verdict | barrier completed too early |
| places | role, file, line, call lines, and the loops around it, marked txl or Python | commit, `kernel.py:88`, txl loop pass 3 |
| evidence | the numbers and names behind the kind: threads, barrier, count expected, count seen | 2 arrivals seen, 1 expected |
| not checked | what was skipped, and why | racecheck: did not run after synccheck stopped |
| unknown | the facts this check could not find out | the line of the second access |
| raw | the engine's own message, for the saved report only | |

Three rules:

1. A fact that is missing is listed under `unknown`, and the text says so. Nobody fills it in by guessing.
2. The outcome is decided once. Status, exit code, closing line, budget warning and compaction record all read this one field.
3. When a text is too long, whole fields are left out, the raw message first. A sentence is never cut in the middle.

A candidate has one more field next to its checks: scored, or not scored and why. "Passed the GPU tests, not scored" is then one fact, and not a contradiction between two texts.

## What changes, in this order

Steps 1 and 2 are in `setup/tirx-b200/check_record.py`, which `harness_check.py` and `evaluate` (`finding_feedback.py`) both read. Steps 3 and 4 are not built.

1. **The text function.** Write it once, for `harness_check.py` and `evaluate`. Before, two copies of the race and barrier texts were kept equal by a test. At first it is fed from today's reports by one converter, which marks every value it had to guess.
2. **`evaluate`, the budget warning and the compaction record.** They read the outcome and the scored field from the record. This removes the contradictions, and needs no engine change.
3. **The wrapper.** It fills the record instead of adding `reason`, `next_step`, `where` and `summary` separately. The model sees one shape for every check, so this changes the prompts document and needs your approval.
4. **The engine (tirx-harness).** It reports the facts we guess today: both places of a race with their call lines, the statement that initializes each barrier, the loops in the kernel's own terms, and a typed finding where an error now arrives as a sentence. Each fact that arrives removes one guess from the converter. This can go kind by kind, the most frequent first.

Steps 1 and 2 are useful without 3 and 4.

## How verdicts and grades stay the same

- The grade is still computed by today's code from today's fields (`failure_kind`, `verdict`, the list of proven kinds). The record is made next to them and is never read by the grading code.
- Each step is tested on stored reports: the grading fields before and after must be identical, byte for byte, for every stored candidate.
- An engine change adds fields and changes no verdict. It follows the checker change process: a writer, a separate reviewer who tries to break it, then a parity run.
- If the record and the grade ever disagree on the outcome, the test fails. We do not choose one silently.

## How we know that it worked

The truth tests in this folder run before and after each step. The aim is no false text, and fewer facts under `unknown` with each engine change.

## Open decision

- Should step 3 wait until the current training version is finished, since it changes what the model reads?
