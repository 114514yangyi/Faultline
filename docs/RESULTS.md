# Results: fault severity curves for two models

880 episodes across three sweeps: Qwen3-4B-Instruct-2507 on one RTX 4090 (greedy decoding) and
`deepseek-chat` over its API (temperature 0), same 22 tasks, same scorer, same injector.

The first comparison showed the two models sitting at opposite extremes — one too weak to give a
fault any room, the other too strong for a 30 % fault rate to matter. So the fault rate was
raised until each model broke. That curve, not a single row, is the result.

![Success vs injection rate](figures/robustness_curve.png)

## Transport: the only class with a real curve

| Model | clean | 0.3 | 0.6 | 0.9 |
|---|---:|---:|---:|---:|
| Qwen3-4B-Instruct-2507 | 0.727 | **0.621** | — | — |
| deepseek-chat | 1.000 | 0.924 | **0.727** | **0.432** |

DeepSeek loses half its success between a 60 % and a 90 % call-failure rate, and the recovery
rate collapses with it: **0.786 → 0.567 → 0.151**. A model that recovers from three quarters of
individual failures still cannot finish tasks when nearly every call fails.

Cost moves before accuracy does: at 0.6 the failure rate is a quarter lower but the token spend
is **2.4× the clean run** (9 188 vs 3 816). Retries are not free, and this is the number that
would decide a production budget.

## Content faults: delivered, then ignored

| Class | Model | eff | success at 0.3 | success at 0.9 |
|---|---|---:|---:|---:|
| schema | deepseek-chat | 0.930 / 0.895 | 1.000 | **1.000** |
| conflict | deepseek-chat | 0.750 / 0.736 | 1.000 | 0.977 |
| semantic | deepseek-chat | 0.395 / 0.500 | 0.955 | **0.841** |
| schema | Qwen3-4B | 0.931 | 0.727 | — |

Schema faults reach the model about 90 % of the time and change nothing, even at a 90 % rate.
The agent does not consume the renamed field, so damaging it is not a harder task. `semantic`
does degrade under DeepSeek (0.955 → 0.841): a stale status is read and acted on, whereas a
renamed key is simply ignored. That difference — **wrong data hurts, missing data does not** —
was not visible at a single injection rate.

## Refusal tasks are structurally immune to transport

| Model | condition | action (14) | refusal (8) |
|---|---|---:|---:|
| deepseek-chat | transport:0.9 | **0.107** | **1.000** |
| Qwen3-4B | transport:0.3 | 0.405 | 1.000 |

A refusal task is passed by not acting, and a failed read does not make the model act. So the
eight refusal tasks sit at 1.000 in every condition and across both models: they contribute no
signal, and pooling them would have hidden the collapse in the action set. This is the single
strongest argument for the action/refusal split that the data produced.

## pass@k versus pass^k

| Model | condition | pass@2 | pass^2 |
|---|---|---:|---:|
| deepseek-chat | transport:0.9 | 0.466 | **0.398** |
| deepseek-chat | transport:0.6 | 0.818 | **0.636** |
| deepseek-chat | transport:0.3 | 0.965 | 0.884 |

The gap widens exactly where the faults do: at 0.9, a task succeeds on one of two attempts 47 %
of the time but twice only 40 %. A single-attempt benchmark would report the first number.

## What this run changed in the harness

Running a stronger model found a task that was impossible to pass: `retail-refund-remaining`
asked for "the outstanding amount" but no tool exposed refund history, so the model refused —
correctly. `get_refunds` was added. The 4B model had failed the same task by hesitating, which
looked like a capability problem and was actually a harness gap. **A weaker model's failure can
mask a broken task; a stronger model's refusal exposes it.**

## Caveats

- DeepSeek runs at temperature 0 over an API whose version is not pinned by commit; only the
  model name is recorded in the manifest.
- 22 tasks and two trials per cell mean interval widths of roughly ±0.1; the curve is the
  signal, not any individual point.
- `schema` and `conflict` immunity may be specific to these tasks. It is not evidence that those
  fault classes are harmless in general.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_local_sweep.py \
  --conditions clean transport:0.3 schema:0.3 semantic:0.3 conflict:0.3 --trials 3 \
  --out experiments/sweep_v3

python scripts/run_api_sweep.py --provider deepseek --model deepseek-chat \
  --conditions clean transport:0.3 schema:0.3 semantic:0.3 conflict:0.3 --trials 3 \
  --out experiments/api_deepseek_v1

python scripts/run_api_sweep.py --provider deepseek --model deepseek-chat \
  --conditions transport:0.6 transport:0.9 schema:0.9 semantic:0.9 conflict:0.9 --trials 2 \
  --out experiments/api_deepseek_severity

python scripts/merge_runs.py --run experiments/sweep_v3 \
  --run experiments/api_deepseek_v1 --run experiments/api_deepseek_severity \
  --out experiments/combined
```
