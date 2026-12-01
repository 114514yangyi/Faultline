# Interview Q&A

Written to be answered out loud. Each answer points at the code that backs it. Where the
project has a known gap, the answer says so instead of deflecting — being caught bluffing is
worse than naming a limitation.

---

## Positioning

**Q: What is this project?**
A fault-injection evaluation harness for tool-using agents. It measures how much task success
survives when tools start failing, and it reports every number with a task-level confidence
interval. The unit of analysis is the task, not the trial: three runs of one task are not three
independent observations.

**Q: Why not just use Inspect AI or lm-evaluation-harness?**
They give a task abstraction, a model interface and logging; they do not inject faults into
tool responses, and their agent loop is not designed to be interrupted mid-call. I own the loop
(`runner/loop.py`) precisely because the object of study is what happens *inside* it. The cost
of that choice is real: I had to build retries, tracing and accounting myself.

**Q: What is "reliability" here, precisely?**
`retention = success(fault) / success(clean)` on the same tasks. A raw success rate under
faults is uninterpretable without the clean baseline, because task difficulty dominates it.

---

## Task design

**Q: How did you design the 42 tasks?**
Three domains (retail, airline, support), each with deterministic initial state, a declared
tool set, and final-state assertions. 29 tasks must change state; 13 are refusal tasks where the
correct behaviour is to change nothing. They are reported separately, because refusal tasks are
structurally easier and pooling them would flatter the model.

**Q: How do you stop the model from gaming the score by narrating success?**
Success is computed by querying the final environment state (`tasks/checks.py`), never by
reading the assistant's text. A model that says "I refunded it" without a refund object scores
zero. This is also why the demo's sloppy policy scores 0.167 on clean tools.

**Q: What makes a task hard rather than just annoying?**
Every task has a plausible-looking wrong action: refunding the wrong sibling order, closing the
original ticket instead of the duplicate, escalating without raising priority first. The task
set is designed so that a superficially competent sequence still fails.

---

## Fault injection

**Q: Walk me through what happens on a fault.**
`FaultInjector.decide` is called per attempt and returns a `FaultSpec` or nothing. Transport
faults raise **before** execution, so the environment never advances on a call the model was
told failed — a retry cannot double-apply an effect. Content faults execute for real, then
mutate a deep copy of the response, so the model sees damaged data while ground truth stays
clean.

**Q: Why is that ordering important?**
If a timeout happened *after* the refund was applied, a retry would refund twice and the task
check would pass for the wrong reason. Splitting pre/post execution is what makes the fault
taxonomy safe to compose.

**Q: How do you know an injected fault was actually observable?**
Each injection records `fault_applied`. A conflict fault with no peer response, or a schema
fault on an object with no preferred field, cannot reach the model and returns `applied=False`.
The report exposes `eff` = delivered/attempted, and recovery is computed only over delivered
faults. Without that, an unobservable fault silently deflates the recovery rate.

**Q: Why inject only on `critical_tools`?**
Damaging a call whose response the agent never uses is a wasted sample: the trial counts as
"faulty" while the difficulty is unchanged. Each task declares the tools that can change its
outcome, and the injector refuses to fire elsewhere.

**Q: Is the fault distribution realistic?**
Partly. The four classes come from production failure modes (timeouts, rate limits, renamed
fields, stale rows, contradictory services), but the rates are chosen by us, not calibrated
against a real traffic trace. A real calibration would fit per-tool failure rates from logs;
that is the single biggest external-validity gap in the project.

---

## Statistics

**Q: Why paired bootstrap instead of comparing two means?**
The same tasks are run under both conditions, so the paired difference removes task difficulty.
Resampling is over tasks with all their trials kept together; resampling trials independently
would understate variance because trials of one task share difficulty.

**Q: What is the difference between pass@k and pass^k?**
`pass@k` = probability at least one of k trials succeeds; `pass^k` = all k succeed. At p=0.8,
k=3: 99.2 % vs 51.2 %. Production is judged by the second.

**Q: Your README says adaptive allocation does not narrow the interval. Why keep it?**
Because the simulation said so, and the negative result is more useful than the claim. With an
oracle that knows every task's true success rate, equal-budget reallocation narrows the paired
interval by only 0.4–2.5 % — per-task variance simply does not vary enough. What it does buy is
verdict accuracy: 0.677 → 0.807 at the tight budget, at a coverage cost of 0.95 → 0.87 due to
selection on pilot outcomes. So it is reported as a ranking tool with a documented cost.

**Q: How did you catch the bug where trials replayed the same faults?**
`derive_seed` sliced the first eight bytes of `"{seed}:{task}:{trial}"`, and two trials share
that prefix. Every trial of a task replayed an identical fault timeline, which would have made
`pass^k` look far better than reality. It is now a sha256 of the full string, with a regression
test that asserts different trials produce different sequences.

---

## Engineering

**Q: How do you keep a long sweep from being wasted?**
Episodes are appended and flushed one at a time (`EpisodeWriter`), and `--resume` skips
`(task, trial, model, condition, retry)` keys already on disk. A crash costs the in-flight
episode, not the run.

**Q: How do you avoid paying twice for the same request?**
`CachedClient` keys on sha256 of model, messages, tool schemas, temperature and max tokens.
Hits return zero latency but keep the original token counts, so cost accounting does not
silently forget the price. The cache sits outside the rate limiter: a hit consumes no request.

**Q: How does concurrency not break determinism?**
Episodes are independent: each has its own environment, injector seeded by
`(seed, task, trial)`, and client. The executor only parallelises episodes; writes happen on
the main thread. Concurrency is off by default because it changes nothing about the numbers and
everything about the failure modes when something goes wrong.

**Q: How would you scale this to 10k episodes?**
Shard by task, run N workers with `concurrency`, keep the cache shared on disk, and rely on
resume for elasticity. The current implementation does all of that at one-process scale; the
missing piece for cluster scale is a work queue and object-store writes, not a redesign.

---

## Weaknesses (be ready for these)

**Q: Your tasks are single-turn. Real agents are not.**
Two of the 42 are multi-turn: a task can carry scripted follow-up turns, which are delivered
when the agent stops without calling a tool. That is enough to test "ask before you know
enough" — one task hides which of two items broke, another hides which of two tickets to move.
It is not a user simulator: the replies are fixed, so an agent that asks a *different* question
still receives the scripted answer. An LLM-driven simulator is the next step, and until then
nothing here measures multi-turn recovery (tool error, then repair).

**Q: Your tools are dictionaries, not real services. So "timeout" is fake.**
Also correct. The timeout is a raised exception, not a hung socket. That is enough to measure
the agent's *policy* (retry, give up, fabricate) but not the harness's *robustness* (does the
runner survive a wedged tool). Real tool execution with enforced timeouts is on the list.

**Q: Twenty tasks is small. What can you actually conclude?**
Differences of roughly 10 points, not 2. That is why the report leads with intervals and why
the adaptive-allocation study was done in simulation instead of on 60 tasks.

**Q: What is the biggest threat to validity?**
Fault realism. A synthetic fault distribution can make any model look robust or fragile. The
mitigation in the design is the clean/faulty pairing and the `eff` metric; the real fix is
calibrating injection rates from production logs.

**Q: A refusal task can pass because the model did nothing, even if its reasoning was wrong. You saw that?**
Yes, in the first real run: the model told a customer that a 64-day-old order was "within the
last 30 days" and then asked whether to proceed. No refund was created, so the state check
passed. That is the honest limit of state-based scoring for refusal tasks: it verifies the
action, not the reason. A text check would fix this case and introduce grader noise everywhere
else, so the position is that refusal tasks get an additional audited sample, not an automatic
text grader. It is written down rather than hidden because "it passed" and "it was right" are
different claims.

**Q: Conversely, a model that asks for confirmation before refunding scores zero. Is that fair?**
It is a deliberate choice: the user already said "I want my money back", so a confirmation step
is over-caution, and in a single-turn harness there is no second turn to confirm in. If the
harness grew a user simulator, the same trajectory would be correct. This is exactly why
multi-turn support is the next scope item rather than a cosmetic addition.

**Q: Your first real sweep showed every condition scoring identically. Did the injector break?**
No — `eff` was 0.92 on schema and 1.00 on transport, so the faults were delivered. The model
was the problem: with a neutral system prompt it asked for confirmation on 8 of 20 tasks, so
clean success was 0.60 and a fault had almost no room to remove anything. The fix was to state
in the prompt that the request is already authorised (0.60 → 0.75) and to reword one task that
invited a blanket refusal. The lesson is the order of diagnosis: verify the *treatment* can
move the outcome before suspecting the instrument. A harness that silently measures nothing
looks exactly like a model that is perfectly robust.

**Q: What is `declared_without_action`?**
The agent says "I will process a full refund" or "the refund will be processed to your
original payment method" and then ends the turn without calling the write tool. The environment
is untouched, so the state check fails — and it should. In the first real run, 3 of the 5
failures were this pattern. A text grader would have accepted all three; this is the single
clearest argument for state-based scoring that the data produced.
