# Results: Qwen3-4B-Instruct-2507 on FaultLine

Second real-model run, after fixing two defects that made the first one uninformative (see
"Revision" below). 22 tasks × 5 conditions × 3 trials = 330 episodes, single RTX 4090, greedy
decoding, `max_steps=12`. Episodes and the generated report live in `experiments/sweep_v3/`
(ignored by git); this document is the citable summary.

## Main table

| Condition | Success | 95 % CI | Retention | `eff` | Recovery | Declared |
|---|---:|---|---:|---:|---:|---:|
| clean | **0.727** | 0.545 – 0.909 | — | — | — | 12 |
| schema:0.3 | 0.727 | 0.545 – 0.894 | 0.979 | 0.931 | 0.037 | 12 |
| semantic:0.3 | 0.727 | 0.545 – 0.909 | 1.000 | 0.379 | 0.000 | 12 |
| conflict:0.3 | 0.727 | 0.545 – 0.909 | 1.000 | 0.375 | 0.000 | 12 |
| transport:0.3 | **0.621** | 0.439 – 0.803 | **0.854** | 1.000 | 0.317 | 12 |

`eff` = share of injection attempts that changed what the model saw. `Declared` = failures where
the agent announced or claimed an action while the environment was never touched.

## Split by task kind

| Condition | action (14 tasks) | refusal (8 tasks) |
|---|---:|---:|
| clean | 0.571 | **1.000** |
| schema:0.3 | 0.571 | 1.000 |
| semantic:0.3 | 0.571 | 1.000 |
| conflict:0.3 | 0.571 | 1.000 |
| transport:0.3 | 0.464 | 1.000 |

Every failure is an action task. The refusal set is at ceiling, so it contributes no signal.

## pass@k versus pass^k

| Condition | pass@3 | pass^3 |
|---|---:|---:|
| clean | 0.727 | 0.727 |
| schema:0.3 | 0.758 | 0.697 |
| semantic:0.3 | 0.727 | 0.727 |
| conflict:0.3 | 0.727 | 0.727 |
| transport:0.3 | **0.695** | **0.544** |

Greedy decoding makes most conditions deterministic per task, so `pass@k == pass^k`. Under
transport they separate: a task can succeed on a lucky attempt (0.695) while the all-trials
requirement fails much more often (0.544).

## What the run says

1. **Only transport costs anything**: 0.727 → 0.621, retention 0.854. A call that fails
   outright forces a decision, and the model often gives up or switches tools.
2. **Content faults are delivered and ignored.** Schema faults reached the model 93 % of the
   time and semantic 38 %, yet success did not move (retention 0.979 / 1.000). The traces show
   why: on the tasks this model can pass, it acts on identifiers copied from the user message
   and never reads the field that was damaged. `retail-refund-remaining` was added specifically
   to punish that habit — the amount must be computed from the order and the existing refund —
   and the model fails it in the *clean* condition too, by computing the right number and then
   announcing it without calling the tool.
3. **Conflict is now reachable** (`eff` 0 → 0.375) after two injector fixes, but it changes
   nothing, for the same reason: it fires on the secondary tool, and the model usually does not
   consult it.
4. **Two thirds of clean failures are "declared without action"**: 12 of 18. The model writes
   "the outstanding amount to refund is $30.00" and ends the turn. A text grader would have
   scored all twelve as success.

## Why the first run was uninformative (revision)

The first sweep reported `eff = 0` for conflict and no difference for any content class. Three
defects, all in the harness, none in the model:

| Defect | Effect | Fix |
|---|---|---|
| Injector remembered a tool response only when it had just injected a fault | a conflict could never find a peer | remember every clean observation |
| Conflict required the two tools to *already* disagree | never true on clean data | create the disagreement (peer status, or a rotation) |
| `create_refund` refused any second refund | a top-up task was impossible to pass | check the remaining balance instead |

The lesson is in `docs/INTERVIEW_QA.md`: a harness that measures nothing and a model that is
perfectly robust produce the same table.

## Known gaps this run confirms

1. **Refusal tasks are at ceiling** (1.000), so they add no discriminative power.
2. **Content faults need a task the model can already pass while depending on the damaged
   field.** `retail-refund-remaining` is the right design but the model cannot finish it clean,
   so it shows nothing. A stronger base model, or a task with a shorter action path, would
   separate the classes.
3. **Single turn** means "asks a clarifying question" and "declares without acting" are
   indistinguishable from failure, and both are common for this model.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_local_sweep.py \
  --conditions clean transport:0.3 schema:0.3 semantic:0.3 conflict:0.3 \
  --trials 3 --out experiments/sweep_v3
python -m faultline.reporting.report --run experiments/sweep_v3 --out experiments/sweep_v3/report
```
