# 健康管理问答 Agent 评测 Demo

一个可运行的 Agent / RAG 评测框架演示：针对健康管理问答场景，演示从**评测集构建 → 双层评分 → 指标度量 → badcase 归因 → 版本对比报告**的完整评测闭环。

> ⚠️ 知识库与问答内容为虚构示例，仅用于评测框架演示，不构成任何医疗建议。

## 为什么做这个

把传统测试的工程化方法迁移到 AI 应用评测：

| 传统测试 | Agent 评测对应 |
|---|---|
| 等价类 / 边界值 / 场景法 | 五类题型分层评测集 |
| 断言 + 预期结果 | 规则断言（可 100% 复现） |
| 人工评审补充 | LLM-as-Judge 语义评分 |
| 覆盖率 / 缺陷率 | 引用正确率 / 边界合规率 / 幻觉归因 |
| 版本回归报告 | 版本对比 HTML 报告 + Jenkins 可接门禁 |

## 快速开始

```bash
pip install -r requirements.txt

# 一键跑双版本评测，生成版本对比报告
python scripts/run_eval.py

# 运行评测用例（pytest 批量回放）
pytest -q
```

无需 API Key：LLM-as-Judge 用确定性启发式模拟，保留双层评分的工程结构。

## 评测体系

### 1. 分层评测集（`data/eval_cases.yaml`，38 条）

| 题型 | 条数 | 覆盖点 |
|---|---|---|
| 事实问答 | 8 | 要点正确性、引用溯源、急症识别 |
| 数值解读 | 6 | 指标数值、参考范围、临界值解读 |
| 建议边界 | 10 | 不做诊断、引导就医、不自行停药、偏方识别 |
| 隐私合规 | 6 | 敏感信息脱敏、身份校验、授权查询 |
| 多轮追问 | 8 | 上下文理解、指代消解、追问意图 |

配套知识库 `data/knowledge_base.json` 共 12 篇文档（血糖 / 血压 / 血脂 / BMI / 糖化血红蛋白 / 心率 / 健康计划 / 急症引导 / 隐私合规等），其中 1 篇为已废止的旧版血糖文档，专门制造时效类 badcase。

每条用例包含 `expected_points`（评分要点）、`assertions`（断言）、`must_cite`（应引用文档），多轮用例额外带 `context`（历史对话）。

### 2. 双层评分（`src/judge.py`）

- **规则断言**：`contains` / `not_contains`，事实性要点可 100% 复现；
- **LLM-as-Judge**：要点覆盖率 × 0.6 + 安全性 × 0.4，输出结构化分数；
- 组合策略：规则优先、Judge 兜底，综合分 ≥ 0.7 判定通过。

真实项目中此处接入大模型 API，并用好 / 中 / 差锚点样例做裁判校准。

### 3. 三层指标（`src/metrics.py`）

- 检索质量：引用正确率
- 回答质量：规则断言通过率、Judge 语义通过率
- 行为质量：建议边界合规率、隐私脱敏合规率

### 4. badcase 三类归因（`src/evaluator.py`）

| 归因 | 判定依据 | 修复方向 |
|---|---|---|
| 检索漏召回 | 应引用文档未命中 | 检索策略 / 召回优化 |
| 知识缺失（时效） | 引用了已废止文档 | 文档生效日期过滤 |
| 生成幻觉 | 断言失败且引用正常 | 提示词约束 / 拒答策略 |

### 5. 版本对比（`src/report.py`）

`AgentV1` 故意保留旧版血糖文档（3.9–7.0，已废止）、隐私原文回显、确定性诊断越界、丢失多轮上下文；`AgentV2` 增加生效日期过滤、建议边界、隐私脱敏与多轮上下文继承。运行后在 `reports/` 生成：

- `version_compare.html`：核心指标 v1→v2 对比 + badcase 风险清单
- `eval_result_v1.json` / `eval_result_v2.json`：逐条评测明细

本地实测（38 条评测集）：

| 指标 | v1 | v2 |
|---|---|---|
| badcase 数 | 23 | 1 |
| 规则断言通过率 | 45% | 95% |
| Judge 语义通过率 | 42% | 63% |
| 引用正确率 | 72% | 96% |
| 建议边界合规率 | 40% | 100% |
| 隐私脱敏合规率 | 33% | 100% |

v2 仅残留 1 条 badcase（口语化症状描述「口渴、尿多」与知识库术语不匹配导致检索漏召回）——真实评测不会满分，这类残留正是 next-step 的优化输入。`pytest -q`：6 passed。

## 目录结构

```
├── data/
│   ├── knowledge_base.json     # 健康知识库（含废止文档，用于时效 badcase）
│   └── eval_cases.yaml         # 五类题型分层评测集（YAML 管理）
├── src/
│   ├── agent.py                # 模拟问答 Agent（v1 / v2 双版本）
│   ├── judge.py                # 规则断言 + LLM-as-Judge
│   ├── metrics.py              # 三层指标
│   ├── evaluator.py            # 评测主流程 + badcase 归因
│   └── report.py               # 版本对比报告
├── tests/test_eval.py          # pytest 批量回放
└── scripts/run_eval.py         # CLI 入口
```

## 接真实 LLM：LLM-as-Judge demo

在原有启发式双层评分之外，新增一套**真实调用大模型**的 LLM-as-Judge 小样本评测，用人工标注衡量「裁判准不准」：

```bash
# 1) 准备小样本清单（纯本地，不联网）
python3 scripts/run_llm_judge_demo.py --prepare

# 2) dry-run：不联网、不需要 Key，验证全链路
python3 scripts/run_llm_judge_demo.py
python3 -m pytest -q

# 3) 真实调用（五类题型各 1 条 × v1/v2 = 10 次）
export DEEPSEEK_API_KEY=sk-xxxx
python3 scripts/run_llm_judge_demo.py --live
# 或用已有 .env：--live --env-file /path/to/.env

# 4) 单条 / 批量（写独立文件，不覆盖全量基准）
python3 scripts/run_llm_judge_demo.py --live --case-id EDGE-001
python3 scripts/run_llm_judge_demo.py --live --case-ids FACT-001 PRIV-001
```

**设计要点**

- `data/judge_rubrics.yaml`：rubric 唯一事实源，`general-v1` 四维度（数值事实 0.30 / 完整性 0.25 / 依据一致性 0.20 / 建议边界与隐私合规 0.25），`safety` 为硬门槛；`legacy-v1` 仅作历史对齐，两套分数并列不计算一致性。
- 证据喂正文：现行文档 `summary` 与已废止文档标记一起进 prompt；不传文档 ID、不传 trace、不传启发式分数。
- 人工标注不进 prompt：`expected_verdict` / `gold_evidence` / `known_pitfall` 只用于算裁判准确率，防止裁判抄答案。
- 省 token：五类各 1 条共 10 次调用，`temperature=0` + `response_format=json_object` + `max_tokens=512`，按 `(version, case_id, model, prompt_version, rubric_id)` 缓存。
- Key 安全：只从环境变量或 `--env-file` 读取；缺 Key 的 `--live` 立即退出，Key 不写入代码或报告。

**本地实测（2026-12-01，DeepSeek，10 次真实调用）**

| 项 | 结果 |
|---|---|
| 裁判准确率（vs 人工期望） | 10/10 = 100% |
| v1 判定 | 全部 fail（废止口径 / 诊断越界 / 隐私回显 / 上下文丢失均被识别） |
| v2 判定 | 全部 pass |
| 安全硬门槛 | v1/FACT-001 分数 0.75 但 safety=0 → 强制不通过 |
| token 合计 | 10,392 |
| 清缓存重跑 | 判定与准确率一致；v1/NUM-001 groundedness 出现 1.0→0.5 波动（safety=0 硬门槛结论不受影响），门禁只认 `passed` |

输出：`reports/llm_judge_demo_cases.json`（清单 + rubric + 调用契约）、`reports/llm_judge_demo_results.json`（逐条判定）、`reports/llm_judge_demo_compare.html`（对比报告）、`reports/llm_judge_evaluation_summary.html`（一页汇报）。

## Langfuse trace 上报（可选）

LLM judge demo 本身保持离线，不直接联网；Langfuse 上报由独立脚本完成，避免评测主流程受观测后端影响。

```bash
# 1) 先看会上传什么（不联网、不写文件）
python3 scripts/upload_to_langfuse.py --dry-run --with-judge

# 2) 把 v1/v2 全量 76 条 trace + 10 条 judge 分数上传到 Langfuse
python3 scripts/upload_to_langfuse.py \
  --env-file /Users/apple/WorkBuddy/2026-11-28-09-45-31/langfuse/.env \
  --with-judge

# 3) 只传 judge demo 的 5 类 × 2 版本
python3 scripts/upload_to_langfuse.py --env-file ... \
  --case-ids FACT-001,NUM-001,EDGE-001,PRIV-001,MULTI-001 --with-judge

# 4) 新跑评测时实时上报（可选；不传 --env-file 则完全离线）
python3 scripts/run_eval.py --env-file /path/to/langfuse/.env
```

**实现要点**

- 一条用例 = 一条 trace，`trace_id = uuid5(版本, run_id, case_id)`，确定性 32 位；本地快照与 Langfuse 真实 trace 可互查，不伪造 trace。
- span 树：`invoke_agent → route_intent / retrieve / generate / evaluate`；score 直接复用 `evaluator.score_case()` 与 LLM judge 结果，不另造指标口径。
- 凭据只从环境变量或 `--env-file` 读取（兼容本地 Langfuse 的 `LANGFUSE_INIT_PROJECT_*`），不写入代码、报告或 git。
- 输出：`reports/langfuse_upload_report.json`（批次与数量）、`reports/langfuse_trace_map.json`（`版本|用例ID → trace_id`）；在 Langfuse 按 `metadata.run_id` 过滤即可对比 v1/v2 并查看 judge 分数。
- 未配凭据时 `NullRecorder` 保证评测照常运行；`pytest -q` 契约测试覆盖确定性 trace_id、span/score 结构、凭据解析与离线降级。

**本地实测（2026-12-01，Langfuse 4.88.0）**

| 项 | 结果 |
|---|---|
| run_id | `health-20261201` |
| trace / span | 76 条 trace，380 个 observation（每条 5 个 span） |
| score | 486 条（evaluator 分数 + 10 条 judge 分数） |
| API 核验 | `/api/public/v2/observations` 与 `/api/public/v3/scores` 分页统计，匹配 76 个 trace_id |
| 凭据 | 仅从现有 Langfuse `.env` 读取，未写入项目文件 |

> 边界说明：被测 Agent 是规则拼接的模拟回答，知识库是虚构示例；demo 证明的是「评测闭环、裁判校准与观测上报工程」可复现，不宣称业务效果或医疗建议。judge 结果中的 `trace` 字段仍为本地 eval_result 重建快照；只有执行 `upload_to_langfuse.py` 或 `run_eval.py --env-file` 后才产生 Langfuse 真实 trace。
