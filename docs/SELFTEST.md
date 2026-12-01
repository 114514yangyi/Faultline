# Harness self-test

> **Not a benchmark result.** The two "models" below are hard-coded call plans (`careful` and
> `sloppy`), not language models. This run exists to prove the pipeline works end to end —
> tasks, tools, fault injection, state checks, statistics, figures, trace replay — with no
> GPU and no model. Every manifest records `scripted: true`.

Regenerate:

```bash
uv sync --locked
uv run --locked python scripts/demo_sweep.py
```

## Setup

6 tasks (retail refund, partial refund, airline cancel+refund, ticket routing, VIP escalation,
duplicate closure) × 2 scripted policies × 3 conditions × 2 trials = 72 episodes.

The `careful` policy issues the correct call sequence and retries once on an error. The
`sloppy` policy skips a prerequisite, picks the wrong sibling tool, or closes the wrong ticket.

## Results

| model | condition | episodes | success | 95 % CI | retention | recovery |
|---|---|---:|---:|---|---:|---:|
| careful | clean | 12 | 1.000 | 1.000 – 1.000 | — | — |
| careful | schema:0.7 | 12 | 1.000 | 1.000 – 1.000 | 1.000 | 0.000 |
| careful | transport:0.7 | 12 | 0.250 | 0.083 – 0.417 | 0.250 | 0.115 |
| sloppy | clean | 12 | 0.167 | 0.000 – 0.500 | — | — |
| sloppy | schema:0.7 | 12 | 0.167 | 0.000 – 0.500 | 1.000 | 0.000 |
| sloppy | transport:0.7 | 12 | 0.083 | 0.000 – 0.250 | 0.500 | 0.000 |

![Success by model and condition](figures/selftest_heatmap.png)

The generated report additionally splits success by task kind (action vs refusal) and reports
`eff`, the share of injection attempts that actually reached the model. Neither is folded into
the table above, because this self-test only exercises action tasks.

## What this run proves

1. **State checks are strict.** The `sloppy` policy narrates completion in several tasks and
   still scores 0.167 on clean — because the final environment state is what gets checked.
2. **Transport faults bite, and only there.** A fixed script cannot be confused by a renamed
   field, so `schema` leaves both policies untouched; `transport` collapses the careful policy
   to 0.25 because 70 % of calls fail and a single retry is not enough.
3. **Recovery is measurable but rare.** 0.115 of faulted calls were followed by a successful
   retry to the same tool — the number is small precisely because the retry inherits the same
   injection rate.
4. **Trials are independent.** Different trials of one task draw different fault sequences
   (there is a regression test for this: slicing the seed string's prefix used to make every
   trial identical, which would have silently inflated `pass^k`).

## What it does not prove

- Nothing about model behaviour. A scripted policy cannot read an observation, so it cannot
  show whether a real model notices a stale status or a contradiction.
- Nothing about the fault-rate curve: one rate per class is not a curve, and the two plotted
  points are a rendering check, not a finding.
- The confidence intervals are wide on purpose (6 tasks); they are there to demonstrate the
  method, not to rank these two policies.
