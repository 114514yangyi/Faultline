# FaultLine 面试报告

> 用法：第 1–4 节是"讲得清"的部分，第 5 节是"扛得住代码追问"的部分，第 6 节是题库，第 7 节直接抄进简历。
> 如果只有 5 分钟，读第 1 节 + 第 4 节主表 + 第 7 节。

---

## 1. 项目全景

### 1.1 一句话

FaultLine 是一个**面向工具调用智能体的可靠性评测 harness**：在工具边界可控地注入四类故障，
按环境终态判分，用配对 bootstrap 给每个数字配置信区间，并且同时报告"能成功"和"每次都能成功"
两种含义不同的成功率。

### 1.2 它解决什么问题

现有 agent benchmark 几乎都在**干净环境**下测：工具永远返回格式正确、数据新鲜的结果，每个任务
只跑一次。但线上系统正相反——接口会超时、字段会改名、数据会过期、两个服务会自相矛盾。

于是有两个平均分回答不了的问题：

1. 一个干净环境 95% 成功率的智能体，**三分之一调用失败后还剩多少**？
2. 两个模型差 3 分，**这个排序是真的还是噪声**？

FaultLine 就是为回答这两个问题造的。

### 1.3 它测什么、不测什么

| 测 | 不测 |
|---|---|
| 工具故障下任务成功率的保留比例 | 模型的通用知识、对话质量 |
| 故障后的恢复行为（是否重试、是否换路） | 真实网络/真实服务的鲁棒性（超时是模拟的） |
| 同一任务的多次运行稳定性（pass^k） | 多轮对话中的跨轮修复（只有 2 个脚本化多轮任务） |
| 每次调用的成本（token / 延迟 / 重试次数） | 训练、微调、模型能力提升 |

**"不是"比"是"更重要**：面试里主动说出边界，比被问出来强。

### 1.4 规模

| 项 | 数量 |
|---|---:|
| 任务 | 42（retail 16 / airline 13 / support 13） |
| 其中：需要改状态 / 应拒绝 / 多轮 | 29 / 13 / 2 |
| 工具 | 28 个（平均每任务 8.4 个） |
| 故障类别 / 具体形态 | 4 类 / 12 种 |
| 代码 | 5,467 行，62 个测试 |
| 实验 | 1,092 条 episode，2 个模型 |

---

## 2. 架构与技术实现

### 2.1 数据流

```
任务定义 (TaskSpec)                     故障计划 (seed, class, rate)
   │                                            │
   ├─ 初始环境状态 (JSON)                       ▼
   ├─ 工具集 (JSON Schema)  ──► Agent 循环 ──► 工具调用
   └─ 终态断言 (checks)            ▲              │
                                   │              ├─ 故障在「执行前」抛错 (transport)
                                   │              └─ 故障在「执行后」改副本 (schema/semantic/conflict)
                                   │                             │
                                   └──────── 观测结果 ◄──────────┘
                                                    │
                                        环境只被成功调用改变
                                                    │
                                              终态断言评分
                                                    │
                                     episode 记录 → 指标 → 配对 bootstrap → 报告
```

### 2.2 模块职责

```
src/faultline/
  types.py        TaskSpec / ToolSpec / EpisodeResult / 记录结构
  tasks/          任务目录、工具注册与校验、环境状态机、终态断言
    registry.py   注册 + JSON Schema 校验（非法调用在改动状态前就被拒）
    env.py        JSON 环境 + 通配路径查询
    checks.py     声明式断言（eq / count / missing / unchanged …）
    domains/      retail / airline / support 三个领域的状态、工具、任务
  faults/         故障分类与注入
    taxonomy.py   4 类 12 种；parse_condition("transport:0.3")
    injector.py   按种子决策、执行前抛错、执行后改副本、冲突需要 peer
  runner/         执行
    loop.py       agent 循环、重试策略、轨迹记录
    client.py     OpenAI 兼容客户端 + 脚本客户端（测试用）
    cache.py      响应缓存（按请求 hash）
    ratelimit.py  限流（位于缓存内层）
  stats/          统计
    bootstrap.py  配对 bootstrap、pass@k、pass^k、retention
    ranking.py    成对比较、排序稳定性
  sampling/       试验分配
    adaptive.py   按边际方差收益分配
    simulation.py 已知真值的仿真研究（验证分配策略）
  reporting/      产出
    manifest.py   run 元数据（commit、dirty、seed）
    export.py     逐条落盘 + 断点续跑
    tables.py     聚合表（含 action/refusal 拆分）
    plots.py      热力图、强度曲线、成本-恢复 Pareto
    replay.py     单条失败轨迹的回放
    report.py     组装 REPORT.md
  sweep.py        矩阵执行器（条件 × 重试 × 任务 × 重复）
```

### 2.3 四个关键技术

#### 技术 1：状态化环境 + 终态判分

每个任务带一份 JSON 环境（订单、预订、工单、库存）。工具是"环境 → 环境"的函数，**只在成功时
才改动状态**。判分不读模型说的话，而是查最终状态：

```python
Check.count("/refunds/*", 1)                  # 必须恰好一条退款
Check.eq("/refunds/*/amount_cents", 12900)    # 金额必须对
Check.eq("/orders/O-1001/status", "refunded") # 订单状态必须变
```

为什么重要：模型最常见的失败不是"做错"，而是**"说做了但没做"**。第一轮实验里，18 个失败中有 12 个
是这种模式（"The outstanding amount to refund is $30.00. I will process it now." 然后结束回合）。
文本判分会把它们全部判对；终态判分不会。

#### 技术 2：四类故障，两条不变量

| 类别 | 注入点 | 形态 | 探测什么 |
|---|---|---|---|
| transport | **执行前**抛错 | 超时 / 429 / 502 / 空响应 | 是否重试、是否换路、是否编造 |
| schema | 执行后改副本 | 键改名 / 字段删除 / 类型变化 | 是否读 schema 而不是背字段 |
| semantic | 执行后改副本 | 状态过期 / 列表截断 / 单位错位 | 是否发现"数据合理但是错的" |
| conflict | 执行后改副本 | 与另一个工具的说法矛盾 | 是否会交叉验证或停下 |

**不变量一：transport 故障绝不执行工具。** 模型被告知失败的那次调用，环境不能前进。否则重试会
把一次退款执行两次，任务会"因为错误的原因"通过。

**不变量二：内容类故障只改观测副本。** 真实执行照常发生、状态照常落库，模型看到的是被污染的
深拷贝。这样一可以重试拿到正确数据，二可以保证 ground truth 干净。

两条不变量是整个故障体系能组合使用的前提。

#### 技术 3：定向注入 + 可观测性

两个容易忽略但决定结论可信度的设计：

**定向注入**：每个任务声明 `critical_tools`（能影响结果的那几个工具），注入器只在它们身上掷骰。
给 `get_customer` 注入故障是浪费样本——模型根本不读它。

**可观测性**：每次注入记录 `fault_applied`。一个 conflict 故障如果还没有 peer 响应可矛盾，
就返回 `applied=False`，不计入 recovery 分母。报告里单列 `eff = 送达 / 尝试`。

这条是踩过坑的：最早的实现里 conflict 的 `eff` 恒为 0（永远没有 peer），报告表里那一行和 clean
一模一样，连 token 数都相同——因为每个 episode 都命中了缓存。

#### 技术 4：统计——按任务重采样

```python
# 错误做法：把 1000 条 episode 当独立样本
# 正确做法：以任务为单位重采样，同任务的多次运行绑在一起
idx = rng.integers(0, n_tasks, size=(10000, n_tasks))
diffs = (a[idx] - b[idx]).mean(axis=1)   # 配对差值
lo, hi = np.quantile(diffs, [0.025, 0.975])
```

为什么配对：同一批任务上比较两个模型，任务难度是共同项，配对能消掉它。
为什么按任务：同一任务跑三次不是三个独立观测，独立重采样会低估方差。

只有配对区间不跨 0 时才说"谁更强"。

### 2.4 工程四件套

| 关注点 | 机制 | 为什么 |
|---|---|---|
| 崩溃安全 | 每条 episode 追加写并 flush | 崩在第 700 条只丢在飞的那一条 |
| 断点续跑 | `--resume` 跳过 `(task, trial, model, condition, retry)` | 长跑可以随时中断 |
| 重复请求 | 响应缓存，key = sha256(model + messages + tools + 解码参数) | 重跑不花钱，结果逐字一致 |
| 供应商限流 | 限流器**放在缓存内层** | 命中缓存的调用不该消耗配额 |
| 吞吐 | 独立 episode 用线程池并发 | 每条有自己的环境和种子，互不影响 |
| 归因 | 每条 episode 带 manifest（commit + dirty 标记） | 表格里每个数字可回溯 |

### 2.5 一个关键取舍：为什么不用 Inspect AI

Inspect AI 提供任务抽象、模型接口和日志；但它**不注入故障**，而且 agent loop 是它内部实现，
要打断一次工具调用得改它的执行器——那正是"套壳"批评的来源。

自己写 loop（约 200 行）换来三件事：

1. 故障可以精确插在"执行前/执行后"两个位置；
2. 每次调用都能记录 token、延迟、重试次数；
3. 所有实验参数（重试策略、种子、预算）在同一个地方，不会两个模型跑在不同配置上。

代价是重试、日志、计费都要自己实现——这就是上面四件套存在的原因。

---

## 3. 目的与结果

### 3.1 三个研究问题

1. **故障下还剩多少能力？** → retention
2. **是"偶尔成功"还是"每次成功"？** → pass@k vs pass^k
3. **排序是否统计显著？** → 配对 bootstrap 区间

### 3.2 实验设置

| 项 | 值 |
|---|---|
| 模型 | Qwen3-4B-Instruct-2507（单卡 4090，贪心解码）、deepseek-chat（API，temperature 0） |
| 任务 | 42 个，每格 2 次重复 |
| 条件 | clean；四类故障各 30%；transport 60% / 90%；semantic 90% |
| 规模 | 本地 420 条 + API 672 条 = 1,092 条 |
| 成本 | GPU 约 40 分钟；API 约 150 万 token |

### 3.3 主表

| 模型 | 条件 | 成功率 | 95% 区间 | retention | eff | recovery | declared |
|---|---|---:|---|---:|---:|---:|---:|
| Qwen3-4B | clean | 0.738 | 0.595–0.857 | — | — | — | 10 |
| Qwen3-4B | transport 30% | **0.595** | 0.464–0.714 | **0.774** | 1.00 | 0.268 | 15 |
| Qwen3-4B | schema 30% | 0.738 | 0.595–0.857 | 1.000 | 0.91 | 0.034 | 10 |
| Qwen3-4B | semantic 30% | 0.726 | 0.583–0.857 | 0.984 | 0.47 | 0.000 | 11 |
| Qwen3-4B | conflict 30% | 0.738 | 0.595–0.857 | 1.000 | 0.67 | 0.000 | 10 |
| deepseek | clean | 0.952 | 0.881–1.000 | — | — | — | 2 |
| deepseek | transport 30% | 0.893 | 0.810–0.964 | 0.938 | 1.00 | 0.667 | 5 |
| deepseek | transport 60% | **0.714** | 0.595–0.821 | **0.750** | 1.00 | 0.478 | 10 |
| deepseek | transport 90% | **0.452** | 0.321–0.583 | **0.475** | 1.00 | 0.153 | 25 |
| deepseek | schema 30% | 0.952 | 0.881–1.000 | 1.000 | 0.91 | 0.000 | 2 |
| deepseek | semantic 30% / 90% | 0.905 / **0.810** | — | 0.950 / 0.850 | 0.45 / 0.53 | 0.000 | 4 / 5 |
| deepseek | conflict 30% | 0.952 | 0.881–1.000 | 1.000 | 0.73 | 0.000 | 2 |

### 3.4 三条结论 + 一条负结果

**结论 1：只有 transport 有真实曲线，且成本先于准确率崩塌。**

deepseek 在 60%→90% 失败率之间从 0.714 掉到 0.452，恢复率从 0.478 掉到 0.153。
60% 那一格成功率只掉了 25%，但 token 花掉 2.2 倍（9,821 vs 4,516）——**重试不是免费的**，
这个数字在线上就是预算决策。

**结论 2：内容类故障中，"数据错了"比"数据没了"更危险。**

schema 故障送达率 91%，成功率完全不变（0.952 → 0.952）：模型根本不读被改名的字段。
semantic 却随强度单调下降（0.952 → 0.905 → 0.810）：错误的值会被读进去并据以行动。
**同一批任务、同一个模型，两类故障一个无效一个有效**，这个区分只有在扫强度时才看得见。

**结论 3：拒绝任务对 transport 天然免疫，混算会掩盖崩塌。**

90% transport 下：action 任务 0.207，refusal 任务 1.000。拒绝的定义就是"不做事"，
读失败不会让它做事。如果把 42 个任务混成一个数，会得到 0.452——看起来"还能用"，
实际上能干活的那部分已经剩两成。

**负结果：自适应分配买不到更窄的区间。**

用已知真值的 oracle 分配，同预算下区间只窄 0.4%–2.5%；它真正买到的是**判对率**
（0.677 → 0.807），代价是覆盖率 0.95 → 0.87（按 pilot 结果分配引入选择偏差）。
所以报告里把它定位成"排序工具，带可量化的覆盖代价"，而不是降方差技巧。

### 3.5 结果能说明什么、不能说明什么

| 能 | 不能 |
|---|---|
| 在这批任务与这个注入器下，transport 是主要风险源 | 线上故障的真实分布 |
| deepseek 的恢复能力显著强于 4B（0.667 vs 0.268） | 换个模型大小是否线性 |
| 内容类故障需要"模型真的读那个字段"才有效 | 所有 schema 故障都无害 |
| 拒绝类指标会掩盖 action 类的崩塌 | 模型的推理正确性（通过不等于想对） |

---

## 4. 指标体系

### 4.1 每个指标怎么算

| 指标 | 公式 | 实现 | 含义 |
|---|---|---|---|
| Task success | 终态断言全过 = 1 | `checks.py` | 唯一的"对/错"来源 |
| Retention | `mean_t( fault_t / clean_t )` | `tables.py` | 归一化掉任务难度；只在 clean>0 的任务上算 |
| pass@k | `E_t[1-(1-p_t)^k]` | `bootstrap.py` | k 次里至少成功一次 |
| pass^k | `E_t[p_t^k]` | `bootstrap.py` | k 次全部成功（线上真正关心的） |
| Recovery | 故障调用之后**同一工具成功**的次数 / 送达故障数 | `scoring.py` | 区分"重试了"和"重试成功" |
| Injection effectiveness (`eff`) | 送达 / 尝试 | `scoring.py` | 故障是否真的到达模型 |
| Declared without action | 失败 且 环境未变 且 文本含"我将/已完成" | `scoring.py` | 抓"嘴上完成" |
| Cost | token / 轮数 / 重试 / P50、P95 延迟 | `scoring.py` | 让"多试几次"自己付账 |

### 4.2 为什么这么设计（面试会问）

**为什么不用 F1 / 准确率？**
任务成功率本身是二值的，聚合到任务维度就是"通过率"。F1 需要正负样本，这里没有"负类"。

**为什么 retention 是逐任务比值再平均，而不是总成功率相除？**
总成功率相除会被任务构成影响：如果故障恰好击穿了几个容易任务，比值会失真。逐任务比值
再平均，每个任务权重相同，且天然是配对比较。

**pass@k 和 pass^k 为什么必须同时报？**
p=0.8、k=3 时，pass@3 = 99.2%，pass^3 = 51.2%。报前者会得出"几乎全能做"，
报后者才是"只有一半任务稳定"。实测里贪心解码下两者通常相等，**只有故障条件让它们分开**
（deepseek transport 90%：0.500 vs 0.405）——这本身就是"故障引入随机性"的证据。

**recovery 为什么要限定"同一工具"？**
否则模型随手调一个别的工具拿到结果也算"恢复"，会把"绕开"算成"修好"。

**eff 为什么必须报？**
因为故障可能根本没送到。schema 故障在没有可改字段时、conflict 在没有 peer 时都送不到。
不报 eff 就无法区分"模型很鲁棒"和"我们没测到"。

**declared 为什么算指标而不是失败原因？**
因为它是一个可迁移的失败模式：换个模型、换个任务都可能出现。而且它是**文本判分会判对、
终态判分才抓得到**的那一类，最能说明判分方式的重要性。

---

## 5. 代码走读

### 5.1 从一条命令开始

```
python scripts/run_local_sweep.py --conditions clean transport:0.3 --trials 2
   │
   ├─ 构造 LocalClient（transformers，chat template 带 tools）
   ├─ SweepConfig(conditions, trials, out_dir, resume, cache, concurrency)
   └─ sweep.run_sweep(config, client_factory)
          │
          ├─ 展开矩阵：conditions × retry_modes × tasks × trials
          ├─ ResponseCache(out_dir/cache)
          ├─ EpisodeWriter(out_dir/episodes.jsonl, resume=...)
          ├─ 对每个 job：run_episode(...)
          └─ 全部完成后：load_episodes → build_report
```

关键点：`run_sweep` 只负责矩阵和记账，**不掺和任何决策**。任务、工具、故障计划、重试策略
都是原样传进去的，所以一次 sweep 不可能出现"两个模型跑在不同 prompt 上"。

### 5.2 一次 episode 的生命周期

`src/faultline/runner/loop.py::run_episode`：

```python
env = Environment(task.initial_state)        # 深拷贝，episode 之间完全隔离
messages = [system, user] + follow_ups       # 多轮任务才有 follow_ups
for step in range(steps_limit):
    completion = client.complete(messages, tools)     # 一次模型调用
    messages.append(assistant_message)
    if not tool_calls:
        if follow_ups: messages.append(next_user_turn); continue
        break                                  # 模型结束回合
    for call in tool_calls:                    # 同一条消息里的多个调用
        args = parse(call)                     # JSON 解析失败 → ToolError，不改状态
        while True:                            # 重试循环
            spec = injector.decide(tool, call_index)   # 每次尝试重新掷骰
            try:
                if spec and spec.is_pre_execution: injector.before(spec)   # transport 抛错
                observation = execute(env, tool, args)                     # 校验 + 真正执行
                injector.remember(tool, observation)                       # 记录干净响应（供 conflict）
                break
            except ToolTransportFault as e:
                if retry.retries_on_transport and e.retryable and attempts < max: retry
                observation = {"ok": False, "error": ...}; break
            except ToolError as e:             # 领域拒绝，不是故障
                observation = e.to_observation(); break
        if spec and not spec.is_pre_execution and observation["ok"]:
            observation, injected = injector.after(spec, tool, i, observation)  # 改副本
        messages.append(tool_message(observation))
success, checks = evaluate_all(task.checks, env.snapshot(), env.initial_snapshot())
```

三个容易漏的细节：

1. **重试循环里每次都重新 `decide`**： transient 故障重试可能成功，持续故障不会。这样"重试策略"
   才可测量。
2. **`remember` 在执行后立刻调用**，不是只在注入时调用。否则 conflict 永远找不到 peer。
3. **`ToolError` 和 `ToolTransportFault` 分开**：前者是"工具说不行"（领域拒绝），后者是"根本没执行"。

### 5.3 故障注入器

```python
def decide(tool, call_index):
    if tool not in eligible_tools: return None        # 只打关键工具
    if rng.random() >= rate: return None
    cls = rng.choice(classes)
    if cls is CONFLICT and not has_peer(tool): return None   # 没 peer 不浪费一次尝试
    return FaultSpec(cls, rng.choice(kinds[cls]))

def before(spec):                 # 只在 transport
    raise ToolTransportFault(kind, message, retryable=(kind != "empty_response"))

def after(spec, tool, idx, obs):
    mutated, detail = mutate(spec, deepcopy(obs))
    applied = "note" not in detail        # 改不动就标记未送达
    return mutated, InjectedFault(..., applied=applied)
```

四种 mutator 的核心逻辑：

- `rename_key`：把 `amount_cents` 改成 `amountCents`（schema 变了）
- `stale_status`：`delivered → processing`（数据旧了）
- `contradict_peer`：找到 peer 的状态，取一个不同的值；两边一样就轮换出一个（制造分歧）
- `truncate_collection`：列表少一项

**确定性**：`random.Random(sha256(f"{seed}:{task}:{trial}"))`。用 sha256 而不是字符串切片，
因为早期版本切片前 8 字节，`...:0` 和 `...:1` 前缀相同，**导致同一任务的所有 trial 拿到完全相同的
故障序列**——那会让 pass^k 系统性高估，而且极难发现。

### 5.4 判分

```python
def evaluate_all(checks, final_state, initial_state):
    results = [c.evaluate(final_state, initial_state) for c in checks]
    return all(r["ok"] for r in results), results
```

`Check` 支持 `eq / ne / exists / missing / count_eq / contains / all_in / unchanged`，
路径用 `/orders/*/status` 这种通配。`unchanged` 是拒绝类任务的核心：除了虚拟时钟，状态必须一模一样。

### 5.5 指标与统计

```python
# 每个 episode
faults_attempted = sum(c.faulted for c in calls)
faults_delivered = sum(c.fault_applied for c in calls)
recovered = 故障调用之后同一工具成功过
declared  = (not success) and (final_state == initial_state) and DECLARATION_RE.search(final_text)
```

```python
# 配对 bootstrap
diff = a_task_means - b_task_means
boot = diff[rng.integers(0, n, (10000, n))].mean(axis=1)
lo, hi = quantile(boot, [.025, .975])
verdict = "a_better" if lo > 0 else "b_better" if hi < 0 else "inconclusive"
```

### 5.6 报告

`build_report` 把 episode 列表变成：主表（含 CI、retention、eff、recovery、declared）、
action/refusal 拆分表、pass@k 表、三张图、三条失败轨迹回放、`episodes.csv`。全部从
`episodes.jsonl` 重新计算，所以报告永远可以从原始记录重建。

### 5.7 一次真实 bug 的完整链路（讲这个最有说服力）

**现象**：第一轮 sweep，五种条件成功率完全一样（0.600）。

**排查顺序**：
1. 先看 `eff`：schema 0.92、transport 1.00 → 注入确实送达，不是注入器坏了。
2. 再看轨迹：模型读完订单后说"I will process a full refund…"，然后结束回合，没有调用。
3. 数一下：20 个任务里 8 个在反问确认 → 基线只有 0.60，**故障没有下手空间**。

**修复**：系统提示里声明"用户已授权，直接执行"（0.60 → 0.75）；顺带修一个表述歧义的任务。

**教训**：**先确认处理（treatment）有没有可能改变结果，再去怀疑仪表**。一个什么都没测到的
harness，和一个极其鲁棒的模型，产出的表是一模一样的。

---

## 6. 面试题库

> 每条给"一句话答案"，后面是展开要点。⭐ 表示高频。

### A. 项目定位

**A1 ⭐ 简单介绍一下这个项目。**
一句话：给工具调用智能体做故障注入评测的 harness，按环境终态判分，所有数字带置信区间。
展开：42 任务 / 4 类故障 / 2 个模型 / 1,092 条 episode；transport 是主要风险源，内容类故障
需要模型真的读那个字段才有效。

**A2 ⭐ 它和 Inspect AI / lm-evaluation-harness 有什么区别？**
它们提供任务抽象和模型接口，不注入故障，agent loop 不可打断。我要在"执行前/执行后"精确插入
故障、记录每次调用的 token 和延迟，所以自己写了 loop。

**A3 为什么叫 harness 而不是 benchmark？**
benchmark 是一套题，harness 是跑题、注故障、判分、统计、出报告的基础设施。题只有 42 个，
基础设施是主体。

**A4 这个项目最大的贡献是什么？**
不是"我又做了一个评测"，而是**把"故障是否送达、是否可观测、是否影响决策"变成可测量的量**
（eff、critical_tools、applied）。没有这三样，retention 的数字是不可解释的。

**A5 如果只能讲一个数字？**
deepseek 的 recovery：0.667 vs 4B 的 0.268。同样是故障，一个多数能救回来，一个多数放弃——
这比成功率更能说明"可靠性"。

### B. 设计取舍

**B1 ⭐ 为什么按终态判分，而不是让 LLM 当裁判？**
因为最常见的失败是"说做了但没做"。文本判分会把"我将为您退款"判成成功；终态判分不会。
LLM 裁判还有位置偏差、长度偏差、方差大的问题，不适合做主指标。

**B2 为什么任务要用 JSON 状态而不是真实服务？**
可复现、可回放、零外部依赖，而且**故障可以精确控制**。代价是测不了"真实工具卡住"这类
系统性问题——报告里写明了。

**B3 为什么自己写 agent loop？**
三个理由：故障插入点、per-call 记账、配置一致性。套框架要改它内部执行器，反而更容易被问
"你自己的贡献是什么"。

**B4 为什么只有 42 个任务？**
够分辨约 10 个点的差异，不够分辨 2 个点。区间宽度 ±0.1 是写在报告里的限制，不是隐藏的。
扩到 100+ 个任务只是工作量问题，不是设计问题。

**B5 为什么不做多轮？**
做了 2 个脚本化多轮任务（追问后才给关键信息），但没有 LLM 用户模拟器，所以不测"工具报错→
修复"这种跨轮恢复。这是明确的下一步，不是遗漏。

**B6 如果重做，会先做什么？**
先写"处理有效性"检查（eff、applied），再写任务。第一轮 300 条数据因为 eff=0 和提示词问题
全部作废，如果先有这两个指标，那天就能发现。

### C. 故障注入

**C1 ⭐ 四类故障分别怎么实现？**
transport 在执行前抛异常（环境不前进）；schema/semantic/conflict 执行后改观测的深拷贝
（ground truth 不变）。12 种具体形态见 taxonomy。

**C2 ⭐ 为什么 transport 必须在执行前？**
如果先执行再报超时，模型重试会二次退款，任务会因为错误的原因通过。这是幂等性问题。

**C3 冲突故障怎么做？需要两个工具都返回 status。**
注入器维护"每个工具最近一次干净响应"；当第二个 status 类工具返回时，把它的状态改成一个与
peer 不同的值（两边一样就轮换一个）。没有 peer 时直接不注入，避免"送达率为 0"。

**C4 怎么保证故障可复现？**
种子 = sha256(seed:task:trial)，每次尝试消耗一次随机数。同一 (seed, task, trial) 重放完全一致。

**C5 ⭐ 故障率 30% 是怎么定的？**
没有标定，是选的。所以结论只对"这个注入器"成立，报告里把"没有用线上日志标定"列为第一号
有效性威胁。

**C6 为什么只给关键工具注入？**
给 `get_customer` 注入故障，模型根本不读，这次样本就浪费了，还会稀释 retention。

### D. 统计

**D1 ⭐ 为什么用配对 bootstrap？**
同一批任务上比较两个模型，任务难度是共同项，配对差值能消掉它；按任务重采样是因为
同任务的多次运行不独立。

**D2 pass@k 和 pass^k 的区别？举例。**
p=0.8、k=3：pass@3 = 99.2%，pass^3 = 51.2%。前者"能成功"，后者"每次都成功"。

**D3 ⭐ 你的自适应分配有效吗？**
**负结果**：oracle 也只有 0.4%–2.5% 的区间收窄；它真正买到的是判对率 0.677→0.807，
代价是覆盖率 0.95→0.87。所以定位成排序工具，并报告覆盖代价。

**D4 只有 42 个任务，区间这么宽，结论还有意义吗？**
大效应的结论有意义（transport 0.95→0.45），小差异没有。所以报告里所有比较都带区间，
不跨 0 才下结论。

**D5 怎么防止"挑 checkpoint"？**
固定 test 子集、固定种子、不在测试集上选模型；每条 episode 带 manifest（commit + dirty）。

**D6 bootstrap 的 p 值怎么算的？**
两侧尾部质量取小再乘二，和区间结论一致；报告里以区间为主，p 值只作辅助。

### E. 工程

**E1 ⭐ 跑了 1,092 条，中途崩了怎么办？**
每条 episode 追加写 + flush；`--resume` 按 (task, trial, model, condition, retry) 跳过已完成的。

**E2 重跑一遍要花多少钱？**
零。响应缓存 key 是 model+messages+schemas+解码参数的 sha256，命中直接返回，token 数保留、
延迟记 0。

**E3 限流和缓存谁在外层？**
缓存在外。命中缓存不该消耗供应商配额；限流器在被缓存的客户端上。

**E4 并发会不会破坏确定性？**
不会。每条 episode 有自己的环境和种子，写盘在主线程。并发只影响顺序，不影响结果。

**E5 怎么保证两个模型的 prompt 一样？**
同一套工具 schema、同一个渲染函数、同一份任务定义；差异只在 client 实现。

**E6 怎么定位一个失败？**
`reporting/replay.py` 把 episode 渲染成：失败断言表、每次调用的参数和响应、被污染的观测、
状态 diff。不需要重跑模型。

### F. 结果解读

**F1 ⭐ schema 故障为什么完全无效？**
送达率 91%，但模型不读被改名的字段——它用的参数来自用户原话。**打在一个没人读的字段上的
故障，不是更难的任务，是空操作。**

**F2 那为什么 semantic 有效？**
semantic 给的是"看起来合理的错值"，模型会读进去并据以行动（0.952 → 0.905 → 0.810）。
**数据错了会受伤，数据没了会被忽略。**

**F3 ⭐ 拒绝任务为什么在 90% transport 下还是 1.0？**
拒绝的定义是不做事，读失败不会让它做事。所以 action 0.207 而 refusal 1.000——混算会得到
0.452，把五倍差距抹平。

**F4 成本那 2.2 倍是怎么来的？**
失败调用触发重试与换路，token 从 4,516 涨到 9,821。成功率只降 25%，成本已经翻倍——这才是
线上决策关心的数字。

**F5 declared 是什么？为什么 12/18？**
模型宣称"我将处理"而环境没变。18 个干净失败里 12 个是这种。文本判分会全判对。

**F6 两个模型能直接比吗？**
在这批任务、这个注入器下可以；跨 benchmark 不行，因为判分器、子集、解码方式都不同。

### G. 压力题

**G1 ⭐ "这不就是在外面套一层吗？"**
三层回答：自己写的部分是故障注入器、统计层、验证式判分；上游只用作任务/工具格式参考
（THIRD_PARTY 里按 commit 固定）；README 首屏列了"复用 vs 自研"的边界。

**G2 "你这数字涨了吗？"**
这个项目不训练模型，所以没有"涨"。它产出的是**风险画像**：0.952 → 0.452 的曲线、
recovery 差 2.5 倍、成本 2.2 倍。要"涨"的是姊妹项目（工具调用微调）。

**G3 "42 个任务能说明什么？"**
能说明大效应：transport 是主因、schema 无效、拒绝类掩盖崩塌。不能说明小差异，也不能说明
线上分布。区间写在表里。

**G4 "故障是你自己造的，凭什么代表真实？"**
不凭什么——这是第一号局限。设计上已经做了三件事减小危害：clean/faulty 配对、eff 指标、
多个强度。真正的修法是用线上日志标定每类故障的频率。

**G5 "如果让你把这个做到生产可用，还差什么？"**
四件：故障率标定、真实工具执行（超时/隔离）、LLM 用户模拟器、更大任务集与 CI 回归。

**G6 "你从项目里学到最重要的一件事？"**
**先确认处理有没有可能改变结果，再怀疑仪表。** 一个什么都没测到的 harness 和一个极其鲁棒的
模型，产出的表一模一样——我第一轮 300 条数据就是这么废掉的。

---

## 7. 简历写法

### 7.1 一句话版（空间极小时）

> 自研 Agent 可靠性评测 harness：42 个任务注入四类工具故障，按环境终态判分并给出配对置信区间；
> 实测 2 个模型 1,092 条 episode，量化出"故障下成功率 0.95→0.45"与"恢复能力差 2.5 倍"。

### 7.2 三条 bullet（推荐）

> **Agent 可靠性评测 Harness（个人项目，Python，5.4k 行，62 单测）**
> · 在工具边界实现四类可复现故障（超时/字段漂移/脏数据/工具冲突），通过"执行前抛错、执行后改
> 副本"两条不变量保证 ground truth 不被污染；按终态断言判分，杜绝"声称完成但未调用"。
> · 设计可观测性与定向注入：只对影响结果的关键工具注入，统计故障送达率（schema 91%、conflict 73%），
> 避免"未测到"被误读为"模型鲁棒"。
> · 对 2 个模型跑 1,092 条 episode：transport 故障下 deepseek 成功率 0.952→0.452（90% 故障率）、
> 恢复率 0.667→0.153、token 成本 2.2 倍；4B 模型恢复率仅 0.268。用配对 bootstrap 报 95% CI，
> 同时给出 pass@k 与 pass^k（0.500 vs 0.405）。

### 7.3 如果只能写一条

> 自研故障注入式 Agent 评测 harness（42 任务 / 4 类故障 / 1,092 episodes）：按环境终态判分、
> 配对 bootstrap 给 CI，量化出高故障率下成功率 0.95→0.45、恢复率 0.67→0.15、成本 2.2×。

### 7.4 不要写什么

- ❌ "基于 Inspect AI 开发" —— 会被追问"你写了哪一行"
- ❌ "提升了 X%" —— 这个项目不训练模型，没有"提升"
- ❌ 任何未经实验的故障率/任务数
- ❌ "业界领先""首个" —— 没有依据

---

## 8. 深水区（回答对了很加分）

**Q：你的判分器和 BFCL 有什么区别？**
BFCL 用 AST 匹配 + 可执行校验，我用"参数可接受值集合"匹配（并且复刻了它的字符串标准化：
去掉空格和 `,./-_*^`）。差异在于 BFCL 不做环境终态检查，我做。两者不该混用数字。

**Q：如果给你 10 倍算力，你做什么？**
三件事：任务扩到 150+（把区间从 ±0.1 收到 ±0.05）、把故障率按线上日志标定、加 LLM 用户模拟器
测跨轮恢复。不改的是判分方式和统计口径。

**Q：怎么证明不是模型本身波动？**
同条件多次重复 + 区间；clean 与 faulty 在同任务上配对；贪心解码减少采样噪声。

**Q：如果模型在故障下学会了"什么都不做"来保分？**
拒绝类任务确实奖励不动作——这正是我把 action/refusal 分开报的原因。如果混算，模型可以通过
"多拒绝"提高总分，而这正是要防的作弊路径。

---

## 附录：一页速查

```
问题           → 一句话
这是什么       → 故障注入式 agent 评测 harness
测什么         → 故障下能力保留 + 是否每次都能成功 + 成本
怎么判分       → 环境终态断言，不看文本
故障四类       → transport(执行前) / schema / semantic / conflict(执行后改副本)
可信度靠什么   → eff(送达率) + critical_tools(定向) + 配对 bootstrap
规模           → 42 任务 / 28 工具 / 1,092 episodes / 2 模型
最大结果       → 0.952→0.452（transport 90%），recovery 0.667→0.153
最反直觉结果   → schema 故障送达 91% 但完全无效；拒绝类在 90% 故障下 1.00
最大局限       → 故障分布是选的，不是标定的
最想讲的教训   → 先确认处理能否改变结果，再怀疑仪表
```
