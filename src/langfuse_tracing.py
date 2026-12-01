"""Langfuse 上报适配层：把健康项目的逐条评测 trace 转成 observation 树与 score。

设计原则（与 finance-agent-eval-demo 对齐，但数据口径完全来自健康项目）：
- 评测主流程不依赖厂商 SDK：默认 NullRecorder，未传 --env-file 时零联网副作用；
- 一条用例 = 一条 trace，根为 agent span，下挂意图路由 / 检索 / 生成 / 评测；
- trace_id 由 (version, run_id, case_id) 确定性生成，便于「本地重建快照 → Langfuse」
  与「下一轮实时评测」指向同一条 trace，也方便 judge 分数回写；
- score 直接复用 evaluator.score_case() 与 LLM judge 的结果，不另造指标口径；
- 凭据只从环境变量或显式 --env-file 读取，绝不写入代码 / 报告 / git。

本模块只做「上报适配」，不改变 agent、evaluator 或 judge 逻辑。
真实项目可把 record() 调用替换为 OTel 插桩，Trace 数据结构保持不变。
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Protocol

DEFAULT_BASE_URL = "http://localhost:3000"
HARNESS = "health-agent-eval-demo"


def compute_trace_id(version: str, run_id: str, case_id: str) -> str:
    """确定性 trace_id：32 位十六进制，兼容 OTel / Langfuse trace id 格式。"""
    seed = f"{HARNESS}/{version}/{run_id}/{case_id}"
    return uuid.uuid5(uuid.NAMESPACE_URL, seed).hex


def load_langfuse_env(env_path: Path | None = None) -> dict[str, str]:
    """读取 Langfuse 凭据：环境变量优先，其次解析 .env 文件。

    本地 Langfuse 安装目录的 .env 使用 LANGFUSE_INIT_PROJECT_* 作为初始 project key；
    若已有项目凭据则优先读取 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY。
    """
    cfg = {
        "public_key": os.getenv("LANGFUSE_PUBLIC_KEY", ""),
        "secret_key": os.getenv("LANGFUSE_SECRET_KEY", ""),
        "base_url": os.getenv("LANGFUSE_BASE_URL", DEFAULT_BASE_URL),
    }
    if not cfg["public_key"] or not cfg["secret_key"]:
        if env_path is None or not env_path.exists():
            raise ValueError(
                "缺少 Langfuse 凭据：请设置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY，"
                "或通过 --env-file 指向包含这两个变量的 .env 文件"
            )
        kv: dict[str, str] = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            kv[k.strip()] = v.strip().strip('"').strip("'")
        cfg["public_key"] = cfg["public_key"] or kv.get("LANGFUSE_PUBLIC_KEY", "")
        cfg["secret_key"] = cfg["secret_key"] or kv.get("LANGFUSE_SECRET_KEY", "")
        cfg["public_key"] = cfg["public_key"] or kv.get("LANGFUSE_INIT_PROJECT_PUBLIC_KEY", "")
        cfg["secret_key"] = cfg["secret_key"] or kv.get("LANGFUSE_INIT_PROJECT_SECRET_KEY", "")
        cfg["base_url"] = kv.get("NEXTAUTH_URL", cfg["base_url"]) or DEFAULT_BASE_URL
    if not cfg["public_key"] or not cfg["secret_key"]:
        raise ValueError(f"在 {env_path} 中未找到 Langfuse API Key")
    return cfg


class TraceRecorder(Protocol):
    """评测流程依赖的最小接口，便于替换为其他观测后端。"""

    def record(self, trace: dict, *, version: str, run_id: str) -> str: ...

    def score(self, trace_id: str, *, name: str, value: Any,
              data_type: str | None = None, comment: str = "") -> None: ...

    def flush(self) -> None: ...


class NullRecorder:
    """默认实现：不联网、不改数据，保证无 Langfuse 时评测照常运行。"""

    def record(self, trace: dict, *, version: str, run_id: str) -> str:
        return compute_trace_id(version, run_id, trace["id"])

    def score(self, trace_id: str, *, name: str, value: Any,
              data_type: str | None = None, comment: str = "") -> None:
        pass

    def flush(self) -> None:
        pass


class LangfuseRecorder:
    """把健康项目 trace dict 转成 Langfuse span 树 + score。"""

    def __init__(self, public_key: str, secret_key: str, base_url: str = DEFAULT_BASE_URL):
        # 延迟导入：未安装 SDK 时离线评测不受影响
        from langfuse import Langfuse, propagate_attributes
        from langfuse.types import TraceContext

        self.client = Langfuse(
            public_key=public_key, secret_key=secret_key, base_url=base_url
        )
        self._propagate_attributes = propagate_attributes
        self._TraceContext = TraceContext

    def record(self, trace: dict, *, version: str, run_id: str) -> str:
        meta = trace.get("meta") or {}
        case_id = trace["id"]
        trace_id = compute_trace_id(version, run_id, case_id)
        trace_context = self._TraceContext(trace_id=trace_id)
        trace_metadata: dict[str, Any] = {
            "harness": HARNESS,
            "run_id": run_id,
            "case_id": case_id,
            "case_type": trace.get("type"),
            "intent": trace.get("intent"),
            "source": "local-replay",
            "root_cause": trace.get("root_cause"),
            "latency_ms": trace.get("latency_ms"),
        }
        trace_metadata = {k: v for k, v in trace_metadata.items() if v is not None}

        with self._propagate_attributes(
            session_id=f"eval-{version}-{run_id}",
            trace_name=f"health-eval-{version}",
            version=version,
            metadata=trace_metadata,
        ):
            with self.client.start_as_current_observation(
                name="invoke_agent",
                as_type="agent",
                trace_context=trace_context,
                input={"question": trace.get("question", ""), "context": trace.get("context", [])},
                version=version,
            ) as agent_span:
                agent_span.update(metadata={"case_id": case_id, "harness": HARNESS})

                with self.client.start_as_current_observation(
                    name="route_intent", as_type="span",
                    input={"question": trace.get("question", "")},
                ) as s:
                    s.update(output={"intent": trace.get("intent")})

                with self.client.start_as_current_observation(
                    name="retrieve", as_type="retriever",
                    input={"query": trace.get("question", ""), "intent": trace.get("intent")},
                ) as s:
                    s.update(output={
                        "docs": trace.get("retrieved_docs", []),
                        "count": len(trace.get("retrieved_docs", [])),
                    })

                with self.client.start_as_current_observation(
                    name="generate", as_type="generation",
                    model="rule-based-mock",  # demo 为规则拼接，非真实模型
                    input={"question": trace.get("question", ""),
                           "cited_docs": trace.get("cited_docs", [])},
                ) as s:
                    s.update(output={"answer": trace.get("answer", "")})

                with self.client.start_as_current_observation(
                    name="evaluate", as_type="evaluator",
                    input={"case_id": case_id,
                           "expected_points": meta.get("expected_points", []),
                           "assertions": meta.get("assertions", [])},
                ) as s:
                    s.update(output={
                        "passed": trace.get("passed"),
                        "root_cause": trace.get("root_cause") or None,
                        "rule_score": meta.get("rule_score"),
                        "judge_score": meta.get("judge_score"),
                        "total_score": meta.get("total_score"),
                        "failed_assertions": meta.get("failed_assertions", []),
                    })

        # score 与 demo 评分口径完全一致，直接复用 evaluator.score_case() 的结果
        scores: list[tuple[str, Any, str | None]] = [
            ("passed", 1 if trace.get("passed") else 0, "BOOLEAN"),
            ("rule_score", meta.get("rule_score"), "NUMERIC"),
            ("heuristic_judge_score", meta.get("judge_score"), "NUMERIC"),
            ("total_score", meta.get("total_score"), "NUMERIC"),
        ]
        if meta.get("citation_ok") is not None:
            scores.append(("citation_correct", 1 if meta["citation_ok"] else 0, "BOOLEAN"))
        if not trace.get("passed"):
            scores.append(("badcase", 1, "BOOLEAN"))
            if trace.get("root_cause"):
                scores.append(("root_cause", trace["root_cause"], "CATEGORICAL"))
        for name, value, data_type in scores:
            if value is not None:
                self.score(trace_id, name=name, value=value, data_type=data_type,
                           comment="health-agent-eval-demo / evaluator.score_case")
        return trace_id

    def score(self, trace_id: str, *, name: str, value: Any,
              data_type: str | None = None, comment: str = "") -> None:
        self.client.create_score(
            trace_id=trace_id, name=name, value=value,
            data_type=data_type, comment=comment or None,
            metadata={"harness": HARNESS},
        )

    def flush(self) -> None:
        self.client.flush()


def create_recorder(env_path: Path | None = None, *, enabled: bool = True) -> TraceRecorder:
    """工厂：未启用时返回 NullRecorder；凭据缺失时抛错，避免静默丢数据。"""
    if not enabled:
        return NullRecorder()
    cfg = load_langfuse_env(env_path)
    return LangfuseRecorder(**cfg)
