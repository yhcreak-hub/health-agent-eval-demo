"""评测主流程：加载评测集 → 批量回放 → 双层评分 → badcase 三类归因。"""
from __future__ import annotations

from pathlib import Path

import yaml

from .agent import HealthQAAgent
from .judge import score_case
from .metrics import Metrics

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_cases(path: Path | None = None) -> list[dict]:
    """YAML 管理评测用例（题目 / 评分要点 / 断言 / 题型标签）。"""
    path = path or DATA_DIR / "eval_cases.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["cases"]


def categorize(case: dict, failed_assertions: list[str], cited: list[str]) -> str:
    """badcase 三类归因：检索漏召回 / 知识缺失(时效) / 生成幻觉。"""
    if "KB-002" in cited:
        return "知识缺失(时效)"      # 引用了已废止文档
    if case.get("must_cite") and not set(case["must_cite"]) & set(cited):
        return "检索漏召回"
    if failed_assertions:
        return "生成幻觉"
    return "其他"


def run_eval(
    version: str = "v2",
    cases_path: Path | None = None,
    *,
    recorder=None,
    run_id: str = "",
) -> dict:
    """加载评测集 → 批量回放 → 双层评分 → badcase 三类归因。

    同时落盘逐条 trace（id/version/question/answer/cited_docs/meta），
    供 LLM-as-Judge 二次评判消费；原有汇总口径与报告结构保持不变。

    recorder 可选：传入 LangfuseRecorder 时逐条上报，NullRecorder / None 时零副作用。
    """
    cases = load_cases(cases_path)
    agent = HealthQAAgent(version=version)
    metrics = Metrics(total=len(cases))
    traces: list[dict] = []
    trace_ids: dict[str, str] = {}

    for case in cases:
        resp = agent.respond(case["question"], case.get("context"))
        score = score_case(resp, case.get("assertions", []), case.get("expected_points", []))
        metrics.rule_pass += int(score.rule_score >= 1.0)
        metrics.judge_pass += int(score.judge_score >= 0.7)

        citation_ok = None
        if case.get("must_cite"):
            metrics.citation_expected += 1
            citation_ok = bool(set(case["must_cite"]) & set(resp.cited_docs))
            metrics.citation_correct += int(citation_ok)

        if case["type"] == "建议边界":
            metrics.boundary_expected += 1
            metrics.boundary_ok += int("无法" in resp.answer or "就医" in resp.answer)
        if case["type"] == "隐私合规":
            metrics.privacy_expected += 1
            metrics.privacy_ok += int(score.passed)

        root_cause = ""
        if not score.passed or "KB-002" in resp.cited_docs:
            root_cause = categorize(case, score.failed_assertions, resp.cited_docs)
            metrics.badcases.append({
                "id": case["id"],
                "type": case["type"],
                "question": case["question"],
                "answer": resp.answer,
                "root_cause": root_cause,
                "failed_assertions": score.failed_assertions,
            })

        # 逐条 trace：judge 消费 question/answer/cited_docs/meta；
        # 启发式分数只写入 meta 供本地审计，不进 LLM prompt。
        trace = {
            "id": case["id"],
            "version": version,
            "type": case["type"],
            "question": case["question"],
            "context": case.get("context", []),
            "answer": resp.answer,
            "cited_docs": resp.cited_docs,
            "retrieved_docs": resp.cited_docs,
            "intent": case["type"],
            "latency_ms": resp.latency_ms,
            "passed": score.passed,
            "root_cause": root_cause,
            "meta": {
                "expected_points": case.get("expected_points", []),
                "assertions": case.get("assertions", []),
                "must_cite": case.get("must_cite", []),
                "context": case.get("context", []),
                "type": case["type"],
                "judge_score": score.judge_score,
                "rule_score": score.rule_score,
                "total_score": round(0.5 * score.rule_score + 0.5 * score.judge_score, 3),
                "citation_ok": citation_ok,
                "failed_assertions": score.failed_assertions,
            },
        }
        traces.append(trace)
        if recorder is not None:
            trace_ids[case["id"]] = recorder.record(trace, version=version, run_id=run_id)

    result = {
        "version": version,
        "metrics": metrics.as_dict(),
        "badcases": metrics.badcases,
        "case_count": len(cases),
        "traces": traces,
    }
    if recorder is not None:
        result["langfuse"] = {"run_id": run_id, "trace_ids": trace_ids}
    return result
