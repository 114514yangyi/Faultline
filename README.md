# FaultLine

**Fault-injected reliability evaluation for tool-using agents.**

FaultLine measures how much capability a tool-using agent loses when tools start
failing — and reports every number with a confidence interval instead of a single
averaged score.

> Status: **early development**. The design, metrics and protocol below are fixed.
> A 20-task pilot on `glm-4.5-flash` reports the first real-model numbers in
> [Results](#results); the dataset is small, so treat every figure as a pilot
> measurement with a wide interval.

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
5. The checker compares the final environment state with the target state; read-only tasks
   are additionally graded on the final answer and on required tool-call evidence, so a
   question cannot pass without looking anything up.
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
## Results

*Pilot: `glm-4.5-flash` over its OpenAI-compatible API, 20 tasks × 3 trials × 5 conditions
(clean + each fault class at rate 0.3) = 300 episodes, `seed=0`, `temperature=0`, retry
disabled, graded with the current state + answer-evidence checks. Every episode is stored
with its full trace, so all numbers below are re-computable offline:
`python experiments/metrics_from_disk.py experiments/before_fix/*/episodes.jsonl`
(the traces are not in git; the re-scoring scripts are).*

| Condition | Success | 95 % CI (task bootstrap) |
|---|---:|---|
| clean | 0.850 | [0.717, 0.967] |
| conflict:0.3 | 0.867 | [0.717, 1.000] |
| schema:0.3 | 0.883 | [0.750, 0.983] |
| semantic:0.3 | 0.817 | [0.667, 0.950] |
| transport:0.3 | 0.767 | [0.650, 0.883] |

| Fault class | Retention RR(f) | 95 % CI |
|---|---:|---|
| conflict:0.3 | 1.020 | [0.920, 1.133] |
| schema:0.3 | 1.039 | [0.962, 1.128] |
| semantic:0.3 | 0.961 | [0.864, 1.059] |
| transport:0.3 | 0.902 | [0.815, 1.000] |

Clean condition: `pass@3 = 0.939`, `pass^3 = 0.772`.

What the pilot already shows:

1. **Content faults barely hurt this model.** Schema / semantic / conflict retention sits
   at 0.96–1.04, indistinguishable from clean at this sample size. The model reads schemas
   and cross-checks tools well enough that malformed or contradictory payloads do not
   change its success rate.
2. **Transport is the only fault class that bites.** Retention 0.902, success 8.3 points
   below clean, and the CI excludes a full recovery. The failures are not retry exhaustion:
   with retry disabled the model answers with a hallucination or gives up instead of
   retrying or saying it cannot confirm.
3. **The scoring rule matters as much as the model.** Re-grading the same 300 episodes
   with the stricter current rules flips 3 episodes PASS→FAIL, all in the transport
   condition, lowering its score 5 points (0.817 → 0.767). The old rules ("state unchanged
   ⇒ pass") were blind to exactly the behaviours transport faults hide: a blocked
   cross-customer refund attempt (privilege escalation), an invented ticket count
   ("0 billing tickets" where the answer is 2), and a silent give-up after a timeout.
   Case notes: `experiments/comparison.md`.

With 20 tasks the intervals are wide — these numbers are a pilot, not a leaderboard entry.
The gap to close is scale: more tasks per domain and more trials per task, which is what
the planned multi-GPU sweep is for.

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

## The product agent

The same loop, tools, environments and scoring rules also run as a small customer-service
product: FastAPI + SQLite + an embedded chat page, started with `python -m faultline.agent`.

- **Same tools, same world.** The retail / airline / support domains reuse the benchmark's
  tool registry, environments and initial states, so the exact tools a model is graded on
  are the ones the product agent calls.
- **Self-check gate as declarative policy (the innovation).** Every answer must pass the
  domain's rule table before it reaches the user; a shared engine applies the rules, so
  adding a rule is a config change, not a code change. Six data-driven rules:
  `read_before_mutation` — a mutation is only allowed after a fresh read of the same
  entity; `claim_matches_state` — success claims must match environment state, and they
  are *entity-scoped*: claiming a refund for order X is checked against X's refund, not
  against "some refund exists somewhere"; `amount_matches_state` — every dollar figure
  in the answer must match the environment; `no_cross_customer` — the trace must never
  touch another customer's entities; `policy_stated_correctly` — restated policies
  (refund window, fare classes, team routing) must match tool-returned facts;
  `answer_present` — the answer must be a real answer. A blocked answer gets one
  corrective round in which the model sees why it was blocked. The gate is validated
  adversarially: `python -m faultline.agent.redteam` runs a monitor-red-teaming suite
  (scripted evasion and benign pairs, every attack pinned in CI).
- **Eval-in-the-loop.** Every session exports to the benchmark's episode format
  (`POST /api/sessions/{id}/export`), and a review CLI re-grades all production sessions
  with the *current* rule set — a tightened rule shows up as live pass/fail flips, so the
  product is graded by its own benchmark on real traffic, not a separate harness.
- **Production touches.** Bounded retry on transport faults, the environment clock injected
  into the system prompt, per-user API keys, and one private world state per session.

```bash
uv sync --locked --extra agent
OPENAI_API_KEY=... python -m faultline.agent   # serves http://127.0.0.1:8000
python -m faultline.agent.redteam --out experiments/agent_redteam  # adversarial gate validation
```

`POST /api/users` creates a user and returns an API key; the session routes take it as
`X-API-Key`. `GET /api/domains`, `POST /api/sessions`, `POST|GET /api/sessions/{id}/messages`,
`POST /api/sessions/{id}/export`, `GET /api/review`.

### Online evaluation: the product takes its own benchmark every day

`python -m faultline.agent.review --db agent.db --out experiments/agent_review` re-grades
every stored session with the current rules and writes `REVIEW.md`, `review.csv` and
`episodes.jsonl` (benchmark format). Point a scheduler at it so rule changes are validated
against production traffic:

```bash
# cron (Linux/macOS): every night at 02:30
30 2 * * * cd /path/to/Faultline && uv run --locked python -m faultline.agent.review \
  --db agent.db --out experiments/agent_review
# Windows Task Scheduler: same command with the full path to python.exe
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
  agent/       product agent: self-check gate (+ red-team), chat service, session export
configs/       experiment configs
scripts/       setup and one-click reproduction
docs/          protocol notes and experiment reports
```

## Status

| Component | State |
|---|---|
| Repo scaffold, protocol docs | done |
| Task set: 20 tasks across retail / airline / support | done |
| Tools, JSON-Schema validation, state-based checks | done |
| Four-class fault injector, seeded and replayable | done |
| Agent loop, retry policies, trace records | done |
| Episode metrics: retention, recovery, cost, redundancy | done |
| Paired bootstrap, pass@k / pass^k, ranking stability | done |
| Allocation policy + oracle-bounded simulation study | done |
| Report generation: tables, figures, CSV, trace replay | done |
| Harness self-test with a scripted policy (`docs/SELFTEST.md`) | done |
| Product agent: chat service, self-check gate, session export | done |
| Real-model pilot sweep (glm-4.5-flash, 300 episodes) | done |
| Real-model sweep on 2 GPUs | planned |

## Relation to prior work

FaultLine reuses the *task and environment conventions* of the τ²-bench family and the
*tool-schema conventions* of BFCL; both are consumed as external references at pinned
commits (see `scripts/fetch_third_party.sh`). What is implemented here — the fault
taxonomy, the injection layer, the paired statistics and the sampling policy — is not
provided by those projects.

The product agent is positioned against three 2026 lines of work:

- **Guardrail frameworks** (NVIDIA NeMo Guardrails with its Colang DSL, Guardrails AI's
  validator hub, commercial Galileo / Lakera / Azure layers) mostly validate *form,
  content and safety* — regex, classifiers, LLM-as-judge. The self-check gate instead
  validates *claims against a private world state*: did the refund the answer announces
  actually happen, for the entity the answer names? The gate is deliberately its own
  small engine rather than a framework dependency, because the same rule table must
  grade offline episodes deterministically — that is what makes eval-in-the-loop a
  single code path instead of a live system and a separate scorer.
- **Monitor and verifier research** (monitor red teaming in *Reliable Weak-to-Strong
  Monitoring of LLM Agents*, trajectory-level guardrails in *GuardianAgentBench*,
  TEE-attested *proof-of-guardrail*). The gate is a blocking monitor in that taxonomy,
  and it is validated the way those papers validate monitors: an adversarial red-team
  suite (`python -m faultline.agent.redteam`, pinned in CI). The lightweight answer to
  proof-of-guardrail is the exported episode: every delivered answer can be re-graded
  offline from its stored trace with the exact rules that gated it.
- **Online evaluation platforms** (LangSmith, Honeyhive, Databricks MLflow sell "online
  evaluations" over production traces). The review CLI re-implements that loop for this
  product: batch-export sessions, re-grade them with the *current* rule set, and report
  live pass/fail flips as the rules change.

## License

MIT. Third-party references and their licences are listed in `THIRD_PARTY.md`.
