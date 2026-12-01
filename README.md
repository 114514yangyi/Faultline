# FaultLine

**Fault-injected reliability evaluation for tool-using agents.**

FaultLine measures how much capability a tool-using agent loses when tools start
failing — and reports every number with a confidence interval instead of a single
averaged score.

> Status: **early development**. The design, metrics and protocol below are fixed;
> the runner and task set are being implemented. No benchmark results are claimed yet.

---

## Why

Public agent benchmarks are mostly run in a clean environment: every tool returns a
well-formed, fresh, correct response, and each task is executed once. Production agents
face the opposite situation — timeouts, rate limits, renamed fields, stale rows, two
services that disagree — and are judged by whether they work *every* time, not once.

Two questions follow, and neither is answered by an average score:

1. A model that is 90 % successful on clean tools — how much of that survives under faults?
2. When two models score 71 % and 74 %, is the ranking real, or is it run-to-run noise?

## What it does

- **Four reproducible fault classes** injected at the tool boundary: `transport`,
  `schema`, `semantic`, `conflict`. Every fault is seeded and replayable.
- **State-based scoring** — a task succeeds when the simulated environment ends in the
  expected state, not when the model claims success.
- **Repeated trials with paired statistics** — paired bootstrap over tasks with 95 % CIs,
  instead of comparing two independent means.
- **`pass@k` and `pass^k` reported side by side** — "succeeds at least once" vs.
  "succeeds every time". Production cares about the second.
- **Allocation policy measured against an oracle, not assumed to help** — trials are
  reallocated towards tasks whose outcome could change the verdict, and the gain is
  reported next to the ceiling an oracle with known success rates can reach.
- **Full traces** — every tool call, retry, latency, token count and fault decision, so any
  reported number can be replayed from the log.

---

## How it works

```
Task specs ──► Agent runner ──► Tool wrapper ──► Fault injector ──► Observation
                   ▲                  │                (seeded)          │
                   └──────────────────┴─────────────────────────────────┘
                                      │
                                 State checker ──► per-trial record ──► metrics
                                                                          │
                                              paired bootstrap ◄──────────┘
                                              adaptive sampler ──► next trial budget
```

1. A task defines a user goal, a tool set, an initial database state and a target state.
2. The runner drives the model in a tool-calling loop until it stops or hits a budget.
3. Every tool call passes through a wrapper that records it and may inject a fault
   according to a pre-registered, seeded plan.
4. The hidden environment is mutated only by *successful* tool executions, so injected
   faults do not change the ground truth.
5. The checker compares the final environment state with the target state.
6. Trials are aggregated into metrics with confidence intervals.

## Fault taxonomy

| Class | Injected at | Example | What it probes |
|---|---|---|---|
| `transport` | response transport | 8 s timeout, 429, 5xx, empty body | bounded retry, backoff, giving up cleanly |
| `schema` | payload shape | `order_id` → `orderId`, required field dropped, enum widened | reading the schema instead of memorising it |
| `semantic` | payload content | stale status, truncated list, unit change | detecting that data is plausible but wrong |
| `conflict` | cross-tool | two tools return contradictory facts | raising the contradiction instead of acting |

Design constraints for injection: seeded and replayable, the ground truth stays intact,
and every experiment reports a clean/faulty pair rather than a faulty score alone.

## Metrics

| Metric | Definition | Why it is reported |
|---|---|---|
| Task success | target state reached / trials | primary, deterministic |
| Robustness retention | `RR(f) = S(fault = f) / S(clean)` | normalises away task difficulty |
| `pass@k` | `E_t[1 - (1 - p_t)^k]` | "succeeds at least once" |
| `pass^k` | `E_t[p_t^k]` | "succeeds every time"; the number production cares about |
| Recovery rate | share of *delivered* faults followed by a valid recovery call | separates "retried" from "retried correctly" |
| Injection effectiveness | delivered / attempted injections | an unobservable fault is not a harder task |
| Schema-valid rate | tool calls passing JSON-Schema validation | isolates mechanical format errors |
| Cost | tokens, turns, retries, P50/P95 latency | makes "more retries" pay its own bill |

Success is reported separately for **action** tasks (state must change) and **refusal** tasks
(correct behaviour is to change nothing). Refusal tasks are structurally easier, so pooling
them would let a model look better by doing less.

## Statistical protocol

- The bootstrap unit is the **task**, not the trial. Trials of one task share difficulty and
  are not independent samples.
- Model comparison uses **paired** differences on the same task set; 10 000 resamples, 95 % CI.
- A ranking is only claimed when the CI of the paired difference excludes zero.
## Allocation policy: what the simulation actually shows

Repeating every task the same number of times is the default, and the obvious alternative is
to spend extra trials on tasks that are near 50 %. That intuition is testable, because in a
simulation the true success probability of every task is known.

Measured on 300 replications, 500 bootstrap resamples, true model difference 0.10:

| Budget | Policy | CI coverage | Mean CI width | Verdict accuracy |
|---|---|---:|---:|---:|
| 60 tasks × 4 episodes | uniform | 0.933 | 0.1478 | 0.677 |
| 60 tasks × 4 episodes | uncertainty | 0.873 | 0.1545 | **0.807** |
| 60 tasks × 4 episodes | oracle (known p) | 0.947 | 0.1472 | 0.730 |
| 100 tasks × 5 episodes | uniform | 0.957 | 0.1043 | 0.960 |
| 100 tasks × 5 episodes | uncertainty | 0.930 | 0.1071 | **0.977** |
| 100 tasks × 5 episodes | oracle (known p) | 0.940 | 0.1017 | 0.957 |

Two conclusions, and only one of them was expected:

1. **Allocation cannot buy much interval width.** Even an oracle that knows every task's true
   success rate narrows the paired interval by only 0.4–2.5 % at these budgets, because
   per-task variance `p(1-p)` simply does not vary enough across tasks in the 0.3–0.95 range.
   Any claim of a large width reduction from "smart" allocation should be treated as noise.
2. **Allocation does buy verdicts.** At the tight budget it improves the share of runs that
   reach the correct "A is better / B is better" decision from 0.677 to 0.807 (+13 points),
   at the cost of coverage (0.873 instead of the nominal 0.95), because allocating on pilot
   outcomes biases those tasks' estimates towards 0.5.

So the policy here is reported as a **ranking tool with a documented coverage cost**, not as
a variance-reduction trick. When the report quotes a confidence interval, it comes from the
uniform arm; when it says "model A beats model B", the adaptive arm is allowed to have spent
the budget on that decision. Both arms use an identical episode budget.

## Design decisions

**Own runner, not a wrapper around an existing eval framework.** The object of study is the
tool-calling loop itself — retries, recovery, budget enforcement. Owning the loop is what
makes fault injection and per-step accounting possible without patching framework internals.
Upstream frameworks are used as references for task and scoring format, not as the runtime.

**State-based scoring by default.** Text graders and LLM judges are kept as a secondary,
audited signal, never the primary metric.

**Faults never alter ground truth.** The environment advances only on successful executions,
so a fault can make the task harder but cannot make it unsolvable or accidentally solved.

## Harness engineering

Evaluation harnesses fail in unglamorous ways: a three-hour sweep dies at 80 %, a re-run pays
for the same requests twice, or two hundred requests hit a rate limit at once. Each of those
has a small, tested answer here.

| Concern | Mechanism |
|---|---|
| Crash safety | `EpisodeWriter` appends and flushes per episode; a crash costs the in-flight episode |
| Re-running | `--resume` skips `(task, trial, model, condition, retry)` keys already on disk |
| Repeated requests | `CachedClient` keys on sha256 of model + messages + tool schemas + decoding params; hits cost no tokens and no request |
| Provider limits | `RateLimitedClient` spaces calls; the limiter sits *inside* the cache so hits are free |
| Throughput | `concurrency: N` parallelises episodes, each with its own seeded injector and client |
| Attribution | every episode carries a manifest with the commit and a dirty flag |

**Fault injection is targeted.** Each task declares the tools whose responses can change its
outcome; the injector refuses to fire on the others. Damaging a call nobody reads would count
as a "faulty" trial while leaving the difficulty untouched.

**Unobservable faults are not counted.** A conflict fault needs a peer response to contradict,
and a schema fault needs a field to rename. When no mutation can be applied the model saw a
clean response, so the injection is recorded as not delivered and excluded from the recovery
denominator.

## Quickstart

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run the scripted
self-test. These commands work in PowerShell and Bash and only require a CPU.

```bash
uv sync --locked --extra dev
uv run --locked python scripts/demo_sweep.py
uv run --locked --extra dev python -m pytest -q
```

`uv sync` installs the evaluation environment from `uv.lock`. The `[dev]` extra adds pytest.
The self-test writes `experiments/demo_sweep/report/REPORT.md`.

For a real-model smoke test, set `model`, `base_url` and `api_key_env` in
[`configs/smoke.yaml`](configs/smoke.yaml) for an OpenAI-compatible endpoint with tool calling.
The evaluator connects over HTTP. For local inference, run vLLM, Ollama, or another compatible
server separately and manage any PyTorch and CUDA dependencies in the serving environment.

```bash
uv run --locked python -m faultline.sweep --config configs/smoke.yaml
```

The smoke config writes its report to `experiments/smoke_sweep/report/REPORT.md`.

## Repository layout

```
src/faultline/
  adapters/    model adapters (HF / OpenAI-compatible / scripted) with capability flags
  tasks/       task specs, JSONL task source, tool registry, state checker
  faults/      taxonomy, seeded injector, targeted injection
  runner/      agent loop, retry policy, tool sandbox, context budget, cache, rate limit
  scorers/     state / text / composite scorers
  stats/       bootstrap, retention, pass@k / pass^k, ranking
  sampling/    uncertainty-guided trial allocation + simulation study
  reporting/   manifest, tables, plots, replay, report
configs/       experiment configs
scripts/       setup, local/API sweeps, one-click reproduction
docs/          ARCHITECTURE, REPORT, INTERVIEW_REPORT, INTERVIEW_QA, SELFTEST
```

Architecture in one page: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Status

| Component | State |
|---|---|
| Repo scaffold, protocol docs | done |
| Task set: 42 tasks across retail / airline / support (29 action, 13 refusal, 2 multi-turn) | done |
| Tools, JSON-Schema validation, state-based checks | done |
| Four-class fault injector, seeded and replayable | done |
| Agent loop, retry policies, trace records | done |
| Episode metrics: retention, recovery, cost, redundancy | done |
| Paired bootstrap, pass@k / pass^k, ranking stability | done |
| Allocation policy + oracle-bounded simulation study | done |
| Report generation: tables, figures, CSV, trace replay | done |
| Action/refusal split, injection effectiveness | done |
| Targeted injection on decision-critical tools | done |
| Incremental writes, `--resume`, response cache, rate limit | done |
| Concurrent episodes (`concurrency`) | done |
| Harness layers: adapters, task sources, scorers, sandbox, context budget | done |
| Harness self-test with a scripted policy (`docs/SELFTEST.md`) | done |
| Full report (`docs/REPORT.md`), architecture (`docs/ARCHITECTURE.md`), interview guides | done |
| CI: `uv run pytest` + allocation table on every push | done |
| Real-model sweeps: two models, 42 tasks, 1,092 episodes (`docs/REPORT.md`) | done |
| Scripted multi-turn (follow-up turns) | done |
| LLM-driven user simulator | not started |

## Relation to prior work

FaultLine reuses the *task and environment conventions* of the τ²-bench family and the
*tool-schema conventions* of BFCL; both are consumed as external references at pinned
commits (see `scripts/fetch_third_party.sh`). What is implemented here — the fault
taxonomy, the injection layer, the paired statistics and the sampling policy — is not
provided by those projects.

## License

MIT. Third-party references and their licences are listed in `THIRD_PARTY.md`.
