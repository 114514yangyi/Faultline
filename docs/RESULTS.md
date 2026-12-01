# Run log

Numbers live in **[REPORT.md](REPORT.md)**. This file records what was run and what changed
between runs, so a result can be traced to a date and a commit.

| # | Date | Model | Tasks | Episodes | Change that prompted it |
|---|---|---|---:|---:|---|
| 1 | 2026-11-28 | Qwen3-4B | 20 | 200 | first sweep; every condition scored 0.600 — prompts invited confirmation, no headroom |
| 2 | 2026-11-29 | Qwen3-4B | 22 | 330 | prompts authorise the request; conflict reachable; declared-without-action counted |
| 3 | 2026-12-01 | Qwen3-4B | 22 | 300 | same harness, `get_refunds` added after deepseek exposed an unsolvable task |
| 4 | 2026-12-01 | deepseek-chat | 22 | 330 | same tasks; ceiling effect at a 30 % rate |
| 5 | 2026-12-01 | deepseek-chat | 22 | 220 | severity sweep: transport 60 % and 90 % |
| 6 | 2026-12-02 | Qwen3-4B | 42 | 420 | 20 new tasks, 4 new tools, multi-turn |
| 7 | 2026-12-02 | deepseek-chat | 42 | 672 | same, plus severity conditions |

Run 6/7 supersede 1–5: the task set and the tool lists changed, so the earlier numbers are not
comparable. The current results are in `REPORT.md` §6.

## What each run invalidated

- **Runs 1–2** used prompts that invited confirmation; the model asked instead of acting and the
  fault had nothing to remove.
- **Runs 2–4** had a conflict class that could never be delivered (`eff = 0`) and a refund tool
  that refused any second refund, so a top-up task was impossible.
- **Run 6** (first 42-task run, not kept) omitted `cancel_order`, `change_seat` and
  `create_return_label` from three tasks' tool lists. A new invariant test
  (`critical_tools ⊆ tool_names`) now fails the build instead of producing a misleading row.

## Artifacts

`experiments/` is not tracked. Each run directory holds `episodes.jsonl` (one JSON object per
episode, raw generations included), `cache/`, `manifest.json` and a generated `report/` with the
tables, figures, CSV and failure case studies.
