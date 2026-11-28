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
- **Uncertainty-guided adaptive sampling** — spend the extra trials on tasks that actually
  move the ranking, validated on synthetic ground truth rather than on a small real run.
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
| Recovery rate | share of faults followed by a valid recovery call | separates "retried" from "retried correctly" |
| Schema-valid rate | tool calls passing JSON-Schema validation | isolates mechanical format errors |
| Cost | tokens, turns, retries, P50/P95 latency | makes "more retries" pay its own bill |

## Statistical protocol

- The bootstrap unit is the **task**, not the trial. Trials of one task share difficulty and
  are not independent samples.
- Model comparison uses **paired** differences on the same task set; 10 000 resamples, 95 % CI.
- A ranking is only claimed when the CI of the paired difference excludes zero.
- Adaptive sampling is evaluated on **synthetic tasks with known success probability**,
  where the true CI coverage is computable. Reported there: CI coverage, CI width at equal
  trial budget, and ranking accuracy. Real-model runs demonstrate the pipeline; the
  sampling policy's validity is argued from simulation, not from a 60-task experiment.

## Design decisions

**Own runner, not a wrapper around an existing eval framework.** The object of study is the
tool-calling loop itself — retries, recovery, budget enforcement. Owning the loop is what
makes fault injection and per-step accounting possible without patching framework internals.
Upstream frameworks are used as references for task and scoring format, not as the runtime.

**State-based scoring by default.** Text graders and LLM judges are kept as a secondary,
audited signal, never the primary metric.

**Faults never alter ground truth.** The environment advances only on successful executions,
so a fault can make the task harder but cannot make it unsolvable or accidentally solved.

## Quickstart

```bash
# environment
bash scripts/setup_env.sh

# smoke test: 5 tasks, one model, clean
python -m faultline run --config configs/smoke.yaml
```

## Repository layout

```
src/faultline/
  runner/      agent loop, budgets, trace recording
  faults/      taxonomy, seeded injector, injection policies
  tasks/       task specs, tool definitions, state checker
  stats/       bootstrap, retention, pass@k / pass^k, ranking
  sampling/    uncertainty-guided trial allocation
  reporting/   manifest, tables, plots, replay
configs/       experiment configs
scripts/       setup and one-click reproduction
docs/          protocol notes and experiment reports
```

## Status

| Component | State |
|---|---|
| Repo scaffold, protocol docs | done |
| Task set (20 tasks, 3 domains) | in progress |
| Fault injector + replay | in progress |
| State checker, metrics | planned |
| Paired bootstrap, ranking test | planned |
| Adaptive sampler + simulation study | planned |
| Report generation | planned |

## Relation to prior work

FaultLine reuses the *task and environment conventions* of the τ²-bench family and the
*tool-schema conventions* of BFCL; both are consumed as external references at pinned
commits (see `scripts/fetch_third_party.sh`). What is implemented here — the fault
taxonomy, the injection layer, the paired statistics and the sampling policy — is not
provided by those projects.

## License

MIT. Third-party references and their licences are listed in `THIRD_PARTY.md`.
