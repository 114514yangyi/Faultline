# 架构说明（面试可用）

> 面试官通常这样开场：**"介绍一下你的 harness 架构。"**
> 这一页给你一条可以照着讲的线：六个组件 → 各自接口 → 一次运行的时序 → 怎么扩展 → 与主流 harness 的差别。

---

## 1. 六个组件

任何评测 harness 都可以拆成这六层。FaultLine 的实现与文件一一对应：

| # | 组件 | 职责 | 实现 |
|---|---|---|---|
| 1 | **模型适配层** Model adapter | 统一不同 provider 的调用、能力差异、token 记账 | `adapters/` |
| 2 | **任务源** Task source | 任务从哪来：内置目录 / JSONL 外部数据集 | `tasks/sources.py` |
| 3 | **执行器** Runner | agent 循环、工具调用、重试、沙箱、上下文预算 | `runner/loop.py` |
| 4 | **故障层** Fault injector | 在工具边界注入四类故障，可复现、可观测 | `faults/` |
| 5 | **判分器** Scorer | 终态断言 / 文本规则 / 组合 | `scorers/` |
| 6 | **调度与记录** Scheduler & recorder | 缓存、限流、并发、断点续跑、manifest、报告 | `runner/cache.py`、`runner/ratelimit.py`、`reporting/` |

外挂两个横切层：**统计层**（`stats/`）和**实验编排**（`sweep.py`）。

```
              ┌──────────────┐
  TaskSource ─► TaskSpec     │
              └──────┬───────┘
                     │ 42 tasks
                     ▼
  ┌──────────────────────────────────────────────┐
  │ sweep.run_sweep                              │
  │  conditions × retry_modes × tasks × trials   │
  │                                              │
  │   ┌────────────┐   ┌────────────┐            │
  │   │ cache      │──►│ rate limit │──► Adapter │
  │   └────────────┘   └────────────┘            │
  │        │                                     │
  │        ▼                                     │
  │   runner.run_episode                         │
  │     loop ──► tool ──► FaultInjector          │
  │       │                │                     │
  │       │            Sandbox(超时)             │
  │       │                │                     │
  │       ▼                ▼                     │
  │   ContextBudget    Environment(JSON 状态)    │
  │       │                │                     │
  │       └────► Scorer ◄──┘                     │
  │                │                             │
  │                ▼                             │
  │          EpisodeWriter(逐条落盘)             │
  └──────────────────────────────────────────────┘
                     │
        stats + reporting → REPORT.md / 图 / CSV
```

---

## 2. 组件接口与实现

### 2.1 模型适配层

```python
@dataclass(frozen=True)
class Capabilities:      # 能力差异必须显式声明
    tools: bool = True
    seed: bool = True
    streaming: bool = False
    max_context: int = 8192

class ModelAdapter(Protocol):
    name: str
    capabilities: Capabilities
    def complete(self, messages, tools) -> Completion: ...
```

| 实现 | 场景 | 说明 |
|---|---|---|
| `HFAdapter` | 本地 transformers | 用模型自己的 chat template 渲染 tools；torch 惰性导入，包本身无 GPU 依赖 |
| `OpenAIAdapter` | 任意 OpenAI 兼容端点（vLLM / DeepSeek / 智谱） | 统一 `base_url` + key；`supports_seed=False` 时不传 seed |
| `ScriptedAdapter` | 测试 | 固定响应序列，用来验证循环而不是模型 |

**为什么要能力声明**：不同 provider 在 seed、tools、上下文长度上不一样。不写下来，
就会在两个模型之间做了一次不公平的比较——而这正是 harness 最该防的错误。

### 2.2 任务源

```python
class TaskSource(Protocol):
    def load(self) -> list[TaskSpec]: ...
```

- `LocalCatalog(domain=None)`：内置 42 个任务。
- `JsonlTaskSource(path)`：一行一个任务，`checks` 用 `{op, path, value}` 声明。
  接入外部数据集只需写一个转换脚本，不改核心代码。

### 2.3 执行器

```python
run_episode(task, client, injector=..., retry=RetryPolicy(...),
            scorer=None, tool_timeout=0.0, context_budget=None)
```

循环内部四件事：

1. **上下文预算**：调用模型前，若超预算，先丢最旧的工具观测（保留最近的几条）。
2. **工具执行沙箱**：`ToolSandbox.run(execute, ...)`，超过 `tool_timeout` 抛 `ToolTimeout`，
   记成 `tool_timeouts`，不让一次挂死的工具拖垮整条 sweep。
3. **重试循环**：每次尝试重新 `injector.decide()`——瞬时故障重试可能成功，持续故障不会。
4. **判分**：交给 `scorer`，默认 `StateScorer`。

### 2.4 故障层

```python
class FaultInjector:
    classes, rate, seed, eligible_tools
    def decide(tool, call_index) -> FaultSpec | None
    def before(spec)  -> 抛 ToolTransportFault（仅 transport）
    def after(spec, tool, idx, observation) -> (mutated, InjectedFault)
```

两条不变量：transport 在执行前抛错（环境不前进）；内容类故障只改观测副本（ground truth 不变）。

### 2.5 判分器

```python
class Scorer(Protocol):
    def score(task, final_state, initial_state, messages) -> ScoreResult: ...
```

| 实现 | 判什么 | 用在哪 |
|---|---|---|
| `StateScorer` | 终态断言 | 默认，唯一能单独决定 success 的判分器 |
| `TextScorer` | 必需/禁止短语 | 拒绝类任务的"必须说明理由" |
| `AllOf` | 全部通过 | `scorer_for(task)` 在任务声明 `text_rules` 时自动组合 |

**为什么默认只有状态**：文本判分会把"我将为您退款"判成成功。状态判分不会。
文本规则是补充，不是替代。

### 2.6 调度与记录

| 能力 | 实现 | 关键设计 |
|---|---|---|
| 缓存 | `ResponseCache` | key = sha256(model+messages+schemas+解码参数)，命中不花请求 |
| 限流 | `RateLimiter` | 放在缓存**内层**，命中不消耗配额 |
| 并发 | `concurrency` 线程池 | 每条 episode 独立环境与种子，写盘在主线程 |
| 续跑 | `EpisodeWriter(resume=True)` | 按 `(task, trial, model, condition, retry)` 跳过 |
| 归因 | `RunManifest` | commit + dirty + seed + 条件 |

---

## 3. 一次运行的时序

```
1. 读配置 → SweepConfig（conditions / retry / trials / cache / concurrency / tool_timeout）
2. 展开矩阵：conditions × retry_modes × tasks × trials
3. 打开 EpisodeWriter(resume) → 已完成的 job 直接跳过
4. 对每个 job：
   a. make_injector(condition, seed, task, trial, eligible_tools=task.critical_tools)
   b. build_manifest(...) → 写入 episode 的 manifest
   c. client = adapter → (可选) Cache(RateLimit(adapter))
   d. run_episode(...) → 循环调用、注入、判分
   e. writer.write(episode)  ← 逐条 flush
5. 全部完成后：load_episodes → condition_table / kind_table / pass_k_table
6. plots + failure replay + REPORT.md + episodes.csv
```

每一步都可以单独测试：`sweep` 用 `client_factory` 注入脚本客户端，不需要 GPU 或 API。

---

## 4. 怎么扩展（面试高频）

| 你要加什么 | 改哪里 | 要不要动核心 |
|---|---|---|
| 一个新模型 | 实现 `complete()`（参考 `adapters/openai.py`），`build_adapter` 注册 | 否 |
| 一个新数据集 | 写一个 `TaskSource`，或转成 `JsonlTaskSource` 的格式 | 否 |
| 一种新判分方式 | 实现 `Scorer`，用 `AllOf` 组合 | 否 |
| 一类新故障 | `faults/taxonomy.py` 加 kind + `injector._mutate` 加分支 | 一处 |
| 一个新的重试策略 | `runner/loop.py` 的 `RetryPolicy` 与重试分支 | 一处 |
| 一批新任务 | `tasks/domains/*.py` 加 `TaskSpec`，或外部 JSONL | 否 |

这正是"harness 与 benchmark 的区别"：**benchmark 是题，harness 是让题、模型、判分、统计
互相可替换的那层胶水**。

---

## 5. 与主流 harness 的对照

| 维度 | lm-evaluation-harness | Inspect AI | FaultLine |
|---|---|---|---|
| 任务抽象 | YAML + few-shot | Task / Sample / Solver | `TaskSpec` + `TaskSource` |
| 模型接入 | provider 适配 | provider 适配 | `ModelAdapter` + 能力声明 |
| 多轮 agent | 弱 | 强（内置 agent） | 自研 loop，支持脚本化多轮 |
| 故障注入 | 无 | 无 | **四类 12 种，执行前/后分离** |
| 判分 | 指标聚合 | Scorer | 终态断言 + 文本规则 + 组合 |
| 统计 | 均值 | stderr | **配对 bootstrap / pass^k / retention** |
| 工程 | 批量推理 | 沙箱 | 缓存 / 限流 / 续跑 / 并发 / 清单 |

一句话：**前两者擅长"跑得多"，FaultLine 擅长"问得准"**——它回答"故障下还剩多少、
是不是每次都行、代价多少"，这些是它们不覆盖的。

---

## 6. 架构级取舍

| 决策 | 理由 | 代价 |
|---|---|---|
| 自研 loop 而不是接框架 | 故障要插在执行前/后两个位置 | 重试、记账、日志都要自己写 |
| 状态化环境而不是真实服务 | 可复现、可回放、故障可控 | 测不了真实网络与真实工具卡死 |
| 默认状态判分 | 抓"说做了没做" | 抓不到"做对了但推理错"（已记录） |
| 线程沙箱而不是进程隔离 | 实现成本低，够用 | Python 杀不掉线程，超时只是放弃等待 |
| 缓存 + 限流分层 | 命中不消耗配额 | 缓存目录要清理 |

---

## 7. 已知缺口（主动说，比被问出来好）

1. 沙箱是**软超时**：线程被放弃而不是被杀死；硬隔离需要子进程。
2. 没有 **LLM 用户模拟器**：两个多轮任务是脚本化的，测不了跨轮修复。
3. 故障率**未按线上日志标定**。
4. 任务 42 个，区间约 ±0.1，只够分辨大效应。
5. `TextScorer` 已实现但默认关闭，打开会改变基线，需要重跑。

---

## 8. 面试官可能怎么问 → 看哪里

| 问题 | 答案位置 |
|---|---|
| 介绍一下架构 | 本文 §1、§2 |
| 怎么支持不同模型 / 不同 provider | §2.1 + `adapters/` |
| 怎么接一个新数据集 | §2.2 + `tasks/sources.py` |
| 工具挂了怎么办 | §2.3 沙箱 + `runner/sandbox.py` |
| 上下文超了怎么办 | §2.3 + `runner/context.py` |
| 判分怎么做的、为什么不用 LLM 裁判 | §2.5 + `scorers/` |
| 怎么保证可复现 | §2.6 + `reporting/manifest.py` |
| 怎么扩展一类故障 | §4 + `faults/injector.py` |
| 和 Inspect AI 的区别 | §5 |
| 最大的技术债 | §7 |
