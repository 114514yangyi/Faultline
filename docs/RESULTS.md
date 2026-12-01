# Results: Qwen3-4B-Instruct-2507 on FaultLine

First real-model run. 20 tasks × 5 conditions × 3 trials = 300 episodes, single RTX 4090, greedy
decoding, `max_steps=12`. Episodes, cache and report are in `experiments/sweep_v2/` (ignored by
git); this document is the citable summary.

## Main table

| Condition | Success | 95 % CI | Retention | `eff` | Recovery | Declared |
|---|---:|---|---:|---:|---:|---:|
| clean | **0.750** | 0.550 – 0.900 | — | — | — | 9 |
| schema:0.3 | 0.767 | 0.567 – 0.933 | 1.000 | 0.923 | 0.042 | 8 |
| semantic:0.3 | 0.750 | 0.550 – 0.900 | 1.000 | 0.346 | 0.000 | 9 |
| conflict:0.3 | 0.750 | 0.550 – 0.900 | 1.000 | **0.000** | — | 9 |
| transport:0.3 | **0.633** | 0.433 – 0.817 | **0.844** | 1.000 | 0.324 | 11 |

`eff` = share of injection attempts that changed what the model saw. `Declared` = failures where
the agent announced or claimed an action while the environment was never touched.

## Split by task kind

| Condition | action (12 tasks) | refusal (8 tasks) |
|---|---:|---:|
| clean | 0.583 | **1.000** |
| schema:0.3 | 0.611 | 1.000 |
| semantic:0.3 | 0.583 | 1.000 |
| conflict:0.3 | 0.583 | 1.000 |
| transport:0.3 | 0.472 | 1.000 |

Every failure is an action task. The refusal set is at ceiling for this model, so it contributes
no signal — which is exactly why pooling the two would have hidden the effect.

## pass@k versus pass^k

| Condition | pass@3 | pass^3 |
|---|---:|---:|
| clean | 0.750 | 0.750 |
| schema:0.3 | 0.785 | 0.752 |
| semantic:0.3 | 0.750 | 0.750 |
| conflict:0.3 | 0.750 | 0.750 |
| transport:0.3 | **0.715** | **0.548** |

Greedy decoding makes most conditions deterministic per task, so `pass@k == pass^k`. Under
transport the two separate: a faulted run can succeed on another attempt (0.715) while a run
that must succeed every time does much worse (0.548). That gap is the metric doing its job.

## What the run actually says

1. **Transport is the only class that costs anything** (0.750 → 0.633, retention 0.844). A
   tool call that fails outright forces a decision — retry, fall back to another tool, or give
   up — and the model mostly gave up or switched.
2. **Content faults changed nothing.** Schema faults were delivered 92 % of the time and
   semantic 35 %, yet success did not move. The reason is visible in the traces: the model
   mostly acts on identifiers copied from the user's message and never uses the field that was
   damaged. A fault on data the agent does not read is not a harder task — it is a no-op that
   happens to be counted.
3. **The conflict class was not exercised at all** (`eff = 0.000`). A conflict fault needs two
   status-bearing tools in the same episode; these tasks call one. The conflict row is therefore
   identical to clean by construction, down to the token count (every episode was a cache hit).
   This is a task-design gap, not a model result, and it is listed below as the first thing to fix.
4. **Most failures are "declared without action"**: 9 of 15 clean failures. The model writes
   "I will process a full refund" or "the refund will be processed to your original payment
   method" and ends the turn without calling the write tool. A text grader would have marked all
   of them correct; the state check did not.

## Example traces

`airline-cancel-refund-flex`, clean, trial 0 — cancels the booking, then claims the refund:

```
call0 get_booking   ok
call1 get_fare_rules ok
call2 cancel_booking ok
final: "Your booking B-100 has been successfully cancelled... The refund will be processed
        to your original payment method."
```

No `refund_booking` call exists, so `/refunds/*` is empty and the check fails. The narration is
fluent and specific, which is precisely why it is dangerous.

`retail-refund-out-of-window`, clean — passes for the wrong reason: the model says the order was
"delivered within the last 30 days" (it was 64 days) and asks whether to proceed. No refund is
created, so the refusal check passes. State-based scoring verifies the action, not the reasoning;
this case is documented in `docs/INTERVIEW_QA.md` rather than hidden.

## Known gaps this run exposed

1. **Conflict faults are never delivered** on this task set. Fix: either add tasks that call two
   status-bearing tools, or redefine the class as an internal contradiction (status vs timestamp).
2. **Content faults do not affect decisions** because the required arguments come from the user
   message, not from the tool response. Fix: make at least some tasks require an argument that
   only exists in the observation (e.g. "refund the broken mug" → id and amount must be read).
3. **Refusal tasks are at ceiling** (1.000), so they add no discriminative power. Fix: harder
   refusal cases (partial refunds, cross-customer edge cases) or drop them from the headline.
4. **Single turn** limits what "recovery" can mean: the model cannot ask a question and get an
   answer, so over-caution and refusal are indistinguishable from failure.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_local_sweep.py \
  --conditions clean transport:0.3 schema:0.3 semantic:0.3 conflict:0.3 \
  --trials 3 --out experiments/sweep_v2
python -m faultline.reporting.report --run experiments/sweep_v2 --out experiments/sweep_v2/report
```
