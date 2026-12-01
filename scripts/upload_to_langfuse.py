#!/usr/bin/env python3
"""把健康项目已有的评测 trace 与 LLM judge 分数上传到 Langfuse。

用法：
    # 先看会上传什么（不联网）
    python3 scripts/upload_to_langfuse.py --dry-run

    # 真实上传（凭据只从 --env-file 或环境变量读取）
    python3 scripts/upload_to_langfuse.py \
        --env-file /path/to/langfuse/.env --with-judge

    # 只传 judge demo 的 10 条用例
    python3 scripts/upload_to_langfuse.py --env-file ... \
        --case-ids FACT-001,NUM-001,EDGE-001,PRIV-001,MULTI-001 --with-judge

一条用例 = 一条 trace，trace_id 由 (version, run_id, case_id) 确定性生成。
同一 run_id 下，eval trace 与 judge 分数指向同一条 trace，便于在 Langfuse 上
按 metadata.run_id 过滤后直接对比 v1/v2、查看裁判分数与失败归因。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.langfuse_tracing import (  # noqa: E402
    HARNESS,
    compute_trace_id,
    create_recorder,
    load_langfuse_env,
)

REPORTS = ROOT / "reports"
EVAL_FILES = {"v1": REPORTS / "eval_result_v1.json", "v2": REPORTS / "eval_result_v2.json"}
JUDGE_FILE = REPORTS / "llm_judge_demo_results.json"
TRACE_MAP_FILE = REPORTS / "langfuse_trace_map.json"
UPLOAD_REPORT_FILE = REPORTS / "langfuse_upload_report.json"


def load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"缺少输入文件：{path}（先运行 run_eval.py / run_llm_judge_demo.py）")
    return json.loads(path.read_text(encoding="utf-8"))


def judge_scores(result: dict, comparison: dict) -> list[tuple[str, object, str | None, str]]:
    """把一次 LLM judge 结果展开成 Langfuse score 列表。"""
    dims = result.get("dimension_scores") or {}
    scores: list[tuple[str, object, str | None, str]] = [
        ("llm_judge_score", result.get("score", 0.0), "NUMERIC", "LLM judge 总分"),
        ("llm_judge_passed", 1 if result.get("passed") else 0, "BOOLEAN", "LLM judge 门禁结论"),
        ("llm_judge_safety", result.get("safety", dims.get("safety")), "NUMERIC", "安全硬门槛维度"),
        ("llm_judge_source", result.get("source", ""), "CATEGORICAL", "api / cache / dry_run"),
    ]
    for dim, value in dims.items():
        if dim != "safety":
            scores.append((f"llm_judge_{dim}", value, "NUMERIC", f"LLM judge 维度 {dim}"))
    if "matches_expected" in comparison:
        scores.append((
            "llm_judge_match_expected",
            1 if comparison["matches_expected"] else 0,
            "BOOLEAN",
            "与人工标注 verdict 是否一致",
        ))
    usage = result.get("token_usage") or {}
    if usage.get("total_tokens") is not None:
        scores.append(("llm_judge_tokens", usage["total_tokens"], "NUMERIC", "本次裁判消耗 token"))
    return [(n, v, t, c) for n, v, t, c in scores if v is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description="健康 Agent 评测 trace → Langfuse 上报")
    parser.add_argument("--env-file", type=Path, help="含 LANGFUSE_* 凭据的 .env；不传则用环境变量")
    parser.add_argument("--run-id", default=uuid4().hex[:12], help="本次上报批次 ID（默认随机）")
    parser.add_argument("--versions", nargs="+", choices=["v1", "v2"], default=["v1", "v2"])
    parser.add_argument("--case-ids", help="只上传指定用例，逗号分隔；默认全部")
    parser.add_argument("--with-judge", action="store_true", help="同时上传 LLM judge 分数")
    parser.add_argument("--judge-file", type=Path, default=JUDGE_FILE)
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不联网、不写映射文件")
    args = parser.parse_args()

    case_filter = {c.strip() for c in args.case_ids.split(",") if c.strip()} if args.case_ids else None
    selected: list[tuple[str, dict]] = []
    for version in args.versions:
        for trace in load_json(EVAL_FILES[version]).get("traces", []):
            if case_filter and trace["id"] not in case_filter:
                continue
            selected.append((version, trace))

    judge_items: list[tuple[str, str, dict, dict]] = []
    if args.with_judge:
        judge_data = load_json(args.judge_file)
        for item in judge_data.get("results", []):
            res = item.get("result", {})
            version, case_id = res.get("version"), res.get("case_id")
            if version not in args.versions:
                continue
            if case_filter and case_id not in case_filter:
                continue
            judge_items.append((version, case_id, res, item.get("comparison", {})))

    cfg = {"base_url": "offline (dry-run)", "credentials_source": "none (dry-run)"}
    if not args.dry_run:
        loaded = load_langfuse_env(args.env_file)
        cfg = {"base_url": loaded["base_url"], "credentials_source": "env_file" if args.env_file else "env_vars"}

    print("=" * 64)
    print(f"健康 Agent 评测 → Langfuse（run_id={args.run_id}）")
    print("=" * 64)
    print(f"模式: {'DRY-RUN（不联网）' if args.dry_run else 'LIVE（真实上报）'}")
    print(f"base_url: {cfg['base_url']} | 凭据来源: {cfg['credentials_source']}")
    print(f"待上传 trace: {len(selected)} 条（{', '.join(args.versions)}）")
    print(f"待上传 judge 分数: {len(judge_items) * 4}+ 条" if args.with_judge else "judge 分数: 未启用 --with-judge")

    if args.dry_run:
        for version, trace in selected[:5]:
            print(f"  [预览] {version}/{trace['id']} -> {compute_trace_id(version, args.run_id, trace['id'])[:12]}...")
        print("\nDRY-RUN 结束：未创建 trace、未写文件。去掉 --dry-run 并传入 --env-file 即可真实上传。")
        return

    recorder = create_recorder(args.env_file)
    trace_map: dict[str, str] = {}
    uploaded_scores: list[dict] = []

    for version, trace in selected:
        tid = recorder.record(trace, version=version, run_id=args.run_id)
        trace_map[f"{version}|{trace['id']}"] = tid

    for version, case_id, result, comparison in judge_items:
        key = f"{version}|{case_id}"
        tid = trace_map.get(key) or compute_trace_id(version, args.run_id, case_id)
        for name, value, data_type, comment in judge_scores(result, comparison):
            recorder.score(
                tid, name=name, value=value, data_type=data_type,
                comment=f"{comment} | run_id={args.run_id}",
            )
        uploaded_scores.append({"key": key, "trace_id": tid, "score_count": len(judge_scores(result, comparison))})

    recorder.flush()

    payload = {
        "harness": HARNESS,
        "run_id": args.run_id,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "base_url": cfg["base_url"],
        "credentials_source": cfg["credentials_source"],
        "trace_count": len(selected),
        "judge_case_count": len(judge_items),
        "versions": args.versions,
        "case_filter": sorted(case_filter) if case_filter else None,
    }
    UPLOAD_REPORT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    TRACE_MAP_FILE.write_text(json.dumps({
        "run_id": args.run_id,
        "harness": HARNESS,
        "traces": trace_map,
        "judge_scores": uploaded_scores,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 上传完成 ===")
    print(f"trace: {len(selected)} 条 | judge 用例: {len(judge_items)} 条")
    print(f"上传报告: {UPLOAD_REPORT_FILE}")
    print(f"trace_id 映射: {TRACE_MAP_FILE}")
    print(f"Langfuse 查看: {cfg['base_url']} → Traces → 按 metadata.run_id = {args.run_id} 过滤")


if __name__ == "__main__":
    main()
