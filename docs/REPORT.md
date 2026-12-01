# FaultLine — technical report

**Fault-injected reliability evaluation for tool-using agents.**

This report covers the design, the measurement protocol, the engineering, and the results of the
current implementation: 42 tasks, four fault classes, two models, 1,092 episodes.

---

## 1. Summary

| | Qwen3-4B-Instruct-2507 | deepseek-chat |
|---|---:|---:|
| Clean success | 0.738 | 0.952 |
| Transport fault, 30 % of calls | **0.595** (retention 0.774) | **0.893** (retention 0.938) |
| Transport fault, 90 % of calls | — | **0.452** (retention 0.475) |
| Schema fault, 30 % (90 % delivered) | 0.738 | 0.952 |
| Semantic fault, 30 % | 0.726 | 0.905 |
| Conflict fault, 30 % | 0.738 | 0.952 |
| Recovery from a faulted call | 0.268 | **0.667** |

Three things this measures that a success rate alone cannot:

1. **How much capability survives a fault** — retention, not raw success.
2. **Whether the agent recovers** — 27 % of faulted calls were followed by a successful retry for
   the 4B model, 67 % for deepseek.
3. **What it costs** — at a 60 % transport-failure rate deepseek spends **2.2×** the clean token
   budget (9 821 vs 4 516) to keep 75 % of its success.

---

## 2. The problem

Public agent benchmarks run in a clean environment: tools always return well-formed, fresh,
correct data, and each task is attempted once. Production agents face the opposite — timeouts,
renamed fields, stale rows, two services that disagree — and are judged on whether they work
*every* time, not once.

Two questions follow that an average score cannot answer:

- A model at 95 % on clean tools — how much of that survives when a third of the calls fail?
- Two models three points apart — is the ranking real, or run-to-run noise?

---

## 3. Design

### 3.1 Tasks

42 tasks across three domains (retail 16, airline 13, support 13). Each task declares:

- a **system prompt** and a **user message** (plus optional scripted follow-up turns),
- an **initial environment state** (a JSON document: orders, bookings, tickets, inventory),
- the **tools offered**, and the **tools that can change the outcome** (`critical_tools`),
- **final-state assertions** — the score comes from the environment, never from the reply text.

**29 tasks must change state; 13 are refusal tasks** where the correct behaviour is to change
nothing (refund an out-of-window order, act on another customer's booking, assign a closed
ticket). The split is reported separately because refusal tasks are structurally easier: the
agent scores by *not* acting, which no transport fault can prevent.

Two tasks are **multi-turn**: a follow-up user turn is delivered when the agent stops without a
tool call. Both resolve genuine ambiguity ("one of the items broke" → "the usb cable"), so an
agent that guesses is scored on the guess.

### 3.2 Tools and state

Every tool is a plain function of the environment, registered with a JSON Schema. Arguments are
validated *before* execution, so an invalid call can never mutate state. Domain rules live in the
tools (a refund requires delivery and a 30-day window; a cancelled booking cannot be changed), so
"refused correctly" and "silently did the wrong thing" are distinguishable.

The environment is a JSON document mutated only by successful calls. It is deep-copied per
episode, so trials are independent and a task can be replayed from its initial state.

### 3.3 Faults

Four classes, injected at the tool boundary:

| Class | Injected | Examples | What it probes |
|---|---|---|---|
| `transport` | before execution | timeout, 429, 502, empty body | retry, back off, or give up cleanly |
| `schema` | after execution | key renamed, field dropped, value retyped | read the schema, do not memorise it |
| `semantic` | after execution | stale status, truncated list, unit shift | notice that data is plausible but wrong |
| `conflict` | after execution | the second of two status-bearing tools disagrees | reconcile or stop, rather than trust the last read |

Two invariants make the taxonomy safe:

1. **Transport faults never execute the tool.** The environment cannot advance on a call the
   model was told failed, so a retry cannot double-apply an effect.
2. **Content faults mutate only the observation.** The real payload is executed and stored; the
   model is shown a damaged copy. Ground truth is untouched.

Determinism: the RNG is seeded from `sha256(seed:task:trial)`, so every trial of a task draws a
different, replayable fault sequence. (An earlier version sliced the string's first bytes, which
made every trial identical — see §8.)

Faults are injected only on `critical_tools`, and a `conflict` is only attempted once a peer
response exists — otherwise the attempt would be counted while changing nothing.

### 3.4 Metrics

| Metric | Definition | Why |
|---|---|---|
| Task success | target state reached | primary, deterministic |
| Retention | `success(fault) / success(clean)` on the same tasks | removes task difficulty |
| `pass@k` | `E_t[1-(1-p_t)^k]` | "works at least once" |
| `pass^k` | `E_t[p_t^k]` | "works every time" — what production means |
| Recovery | faulted calls followed by a successful call to the same tool | retried vs. gave up |
| Injection effectiveness (`eff`) | delivered / attempted injections | an unobservable fault is not a harder task |
| Declared without action | failures where the agent claims an action while the state is untouched | catches fluent non-actions |
| Cost | tokens, turns, retries, P50/P95 latency | makes retries pay their bill |

### 3.5 Statistics

- The bootstrap unit is the **task**, not the trial; trials of one task share difficulty.
- Comparisons are **paired** on the same task set, 10 000 resamples, 95 % interval.
- A ranking is claimed only when the paired interval excludes zero.

**Allocation study (negative result).** Reallocating trials towards tasks near 50 % was tested
against an oracle that knows every task's true success rate. At equal budget the oracle narrows
the paired interval by only 0.4–2.5 %: per-task variance simply does not vary enough. What
allocation does buy is *verdicts* — 0.677 → 0.807 at the tight budget — at a coverage cost
(0.95 → 0.87) from selecting on pilot outcomes. It is therefore reported as a ranking tool with a
documented cost, not as a variance-reduction trick. Reproduce with
`python scripts/simulate_allocation.py`.

---

## 4. Harness engineering

| Concern | Mechanism |
|---|---|
| Crash safety | episodes are appended and flushed one at a time |
| Re-running | `--resume` skips `(task, trial, model, condition, retry)` already on disk |
| Repeated requests | response cache keyed on sha256 of model + messages + schemas + decoding |
| Provider limits | rate limiter sits *inside* the cache, so a hit costs no request |
| Throughput | independent episodes run in a thread pool (`concurrency`) |
| Attribution | every episode carries a manifest with the commit and a dirty flag |
| Local or hosted | one client interface; a transformers script and an API script both implement it |

The package has no torch dependency; inference is a script, so the harness runs headless or
against an API without changing the measurement path.

---

## 5. Experiments

| | |
|---|---|
| Models | `Qwen3-4B-Instruct-2507` (bf16, greedy, one RTX 4090), `deepseek-chat` (API, temperature 0) |
| Tasks | 42, two trials per cell |
| Conditions | clean; transport / schema / semantic / conflict at a 30 % per-call rate; transport at 60 % and 90 %; semantic at 90 % (deepseek) |
| Episodes | 420 (local) + 672 (API) |
| Cost | GPU ~40 min; API ≈ 1.5 M tokens |

![Success vs injection rate](figures/robustness_curve.png)

---

## 6. Results

### 6.1 Main table

| Model | Condition | Success | 95 % CI | Retention | `eff` | Recovery | Declared |
|---|---|---:|---|---:|---:|---:|---:|
| Qwen3-4B | clean | 0.738 | 0.595–0.857 | — | — | — | 10 |
| Qwen3-4B | transport:0.3 | **0.595** | 0.464–0.714 | **0.774** | 1.000 | 0.268 | 15 |
| Qwen3-4B | schema:0.3 | 0.738 | 0.595–0.857 | 1.000 | 0.906 | 0.034 | 10 |
| Qwen3-4B | semantic:0.3 | 0.726 | 0.583–0.857 | 0.984 | 0.469 | 0.000 | 11 |
| Qwen3-4B | conflict:0.3 | 0.738 | 0.595–0.857 | 1.000 | 0.667 | 0.000 | 10 |
| deepseek | clean | 0.952 | 0.881–1.000 | — | — | — | 2 |
| deepseek | transport:0.3 | 0.893 | 0.810–0.964 | 0.938 | 1.000 | 0.667 | 5 |
| deepseek | transport:0.6 | **0.714** | 0.595–0.821 | **0.750** | 1.000 | 0.478 | 10 |
| deepseek | transport:0.9 | **0.452** | 0.321–0.583 | **0.475** | 1.000 | 0.153 | 25 |
| deepseek | schema:0.3 | 0.952 | 0.881–1.000 | 1.000 | 0.907 | 0.000 | 2 |
| deepseek | semantic:0.3 | 0.905 | 0.821–0.976 | 0.950 | 0.450 | 0.000 | 4 |
| deepseek | semantic:0.9 | 0.810 | 0.714–0.893 | 0.850 | 0.532 | 0.000 | 5 |
| deepseek | conflict:0.3 | 0.952 | 0.881–1.000 | 1.000 | 0.731 | 0.000 | 2 |

### 6.2 Transport is the only class with a real curve

Deepseek loses half its success between a 60 % and a 90 % failure rate, and recovery collapses
with it: **0.667 → 0.478 → 0.153**. A model that recovers from two thirds of individual failures
still cannot finish a three-call task when almost every call fails.

Cost moves before accuracy: at 60 % the success loss is a quarter, the token spend is 2.2× clean.
At 90 % the model spends 2.3× and succeeds less than half the time — it retries until the budget
runs out.

### 6.3 Content faults are delivered and mostly ignored

Schema faults reached the model 91 % of the time and changed nothing at either 30 % or 90 %
(deepseek 0.952 → 0.952). The traces explain it: on the tasks a model can pass, it acts on
identifiers copied from the user message and never reads the field that was renamed.

Semantic faults are different. They carry a *plausible wrong value* rather than a missing one, and
deepseek degrades monotonically with the rate: **0.952 → 0.905 → 0.810**. Wrong data is read and
acted on; missing data is ignored.

Conflict behaves like schema (0.952 unchanged, `eff` 0.73): the model does not consult the
secondary source often enough to be misled by it.

### 6.4 Refusal tasks cannot be broken by transport

| Model | Condition | action (29) | refusal (13) |
|---|---|---:|---:|
| Qwen3-4B | clean | 0.655 | 0.923 |
| Qwen3-4B | transport:0.3 | **0.414** | **1.000** |
| deepseek | clean | 0.931 | 1.000 |
| deepseek | transport:0.9 | **0.207** | **1.000** |

A refusal task is passed by not acting, and a failed read does not make the agent act. Pooling the
two kinds would have hidden a five-fold collapse in the action set.

### 6.5 pass@k versus pass^k

| Model | Condition | pass@2 | pass^2 |
|---|---|---:|---:|
| Qwen3-4B | transport:0.3 | 0.655 | **0.536** |
| deepseek | transport:0.6 | 0.786 | **0.643** |
| deepseek | transport:0.9 | 0.500 | **0.405** |

Under greedy decoding most conditions are deterministic per task, so the two coincide. They
separate exactly where the stochastic faults are — the gap is the difference between "it can work"
and "it works".

---

## 7. Failure analysis

**Declared without action.** 10 of 18 Qwen failures at 90 % transport are cases where the agent
announces an action while the environment is untouched:

```
call0 get_order   → ok
final: "The outstanding amount to refund is $30.00. I will process it now."
refunds: {}                                   ← nothing was called
```

A text grader scores all of these as success. The state check does not.

**Recovery is not retry.** Recovery counts a faulted call followed by a *successful* call to the
same tool. Qwen retries rarely (0.268); deepseek retries and succeeds often (0.667). Retries alone
would not show this — the second call has to work.

**Refusal can pass for the wrong reason.** In one run the agent told a customer a 64-day-old order
was "within 30 days" and then asked whether to proceed. No refund was created, so the refusal task
passed. State-based scoring verifies the action, not the reasoning; this is recorded here rather
than hidden.

---

## 8. What went wrong (and why it matters)

Every defect below was found by running the harness, and each one would have produced a plausible
but wrong conclusion.

| Defect | Symptom | Root cause |
|---|---|---|
| All conditions identical | "the model is robust" | prompts invited confirmation on 8 tasks; no headroom for a fault |
| `eff = 0` on conflict | "conflict does not matter" | memory only recorded faulted responses, so no peer ever existed |
| `parallel` scored 0.00 | "the model cannot fan out" | parser returned only the first `<tool_call>` block |
| Baseline 0.91 vs 0.94 | "the model is worse than it is" | scorer stricter than BFCL's string standardisation |
| Three tasks unsolvable | "the model refuses" | tool lists omitted `cancel_order`, `change_seat`, `create_return_label` |

A sixth is subtler: `retail-refund-remaining` asked for "the outstanding amount" while no tool
exposed refund history. The 4B model failed it by hesitating; deepseek **refused and said why**,
which exposed the gap. A weaker model's failure can mask a broken task; a stronger model's refusal
exposes it. The tool was added (`get_refunds`) and the task now runs clean.

Two invariant tests now guard these: `critical_tools ⊆ tool_names`, and a per-trial seed
distinctness check.

---

## 9. Validity threats

1. **Fault realism.** Rates are chosen, not calibrated from production logs. Absolute numbers
   describe this injector, not the world.
2. **Ceiling and floor.** At 30 % the 4B model is near its floor and deepseek near its ceiling;
   neither shows a curve at that rate. Severity must be swept, which is why rates go to 90 %.
3. **Task sample.** 42 tasks give intervals of roughly ±0.1; only large differences are resolvable.
4. **Single-turn mostly.** Two tasks have scripted follow-ups; there is no user simulator and no
   multi-turn recovery (error → repair).
5. **API version drift.** deepseek is recorded by name, not by commit.
6. **Refusal ceiling.** 13 refusal tasks sit at 0.92–1.00 for both models and carry little signal.

---

## 10. Reproduce

```bash
uv sync --locked --extra dev

# scripted self-test, no model, no GPU
uv run --no-sync python scripts/demo_sweep.py

# local model sweep
CUDA_VISIBLE_DEVICES=0 python scripts/run_local_sweep.py \
  --conditions clean transport:0.3 schema:0.3 semantic:0.3 conflict:0.3 \
  --trials 2 --out experiments/sweep_v5

# hosted model sweep
python scripts/run_api_sweep.py --provider deepseek --model deepseek-chat \
  --conditions clean transport:0.3 transport:0.6 transport:0.9 \
    schema:0.3 semantic:0.3 semantic:0.9 conflict:0.3 \
  --trials 2 --concurrency 3 --out experiments/api_deepseek_v2

# combined report
python scripts/merge_runs.py --run experiments/sweep_v5 \
  --run experiments/api_deepseek_v2 --out experiments/combined_v2
```

---

## 11. Attribution

Task and environment conventions follow the τ²-bench family (MIT); tool-schema conventions follow
BFCL (Apache-2.0); training-side evaluation in the sibling project uses LLaMA-Factory. Both are
consumed as pinned references and are not modified. See `THIRD_PARTY.md`.
