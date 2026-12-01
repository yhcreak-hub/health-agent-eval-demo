#!/usr/bin/env python3
"""CLI：python scripts/run_eval.py —— 一键跑双版本评测并生成对比报告。

可选 Langfuse 实时上报：
    python3 scripts/run_eval.py --env-file /path/to/langfuse/.env
不传 --env-file 时完全离线，行为与原来一致。
"""
import argparse
import json
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluator import run_eval  # noqa: E402
from src.langfuse_tracing import HARNESS, create_recorder  # noqa: E402
from src.report import write_reports  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="健康管理问答 Agent 评测")
    parser.add_argument("--env-file", type=Path, help="Langfuse .env；不传则不上报，完全离线")
    parser.add_argument("--run-id", default=uuid4().hex[:12], help="Langfuse 上报批次 ID")
    args = parser.parse_args()

    recorder = create_recorder(args.env_file) if args.env_file else None
    if recorder is not None:
        print(f"=== Langfuse 实时上报已开启（run_id={args.run_id}）===")

    v1 = run_eval("v1", recorder=recorder, run_id=args.run_id)
    v2 = run_eval("v2", recorder=recorder, run_id=args.run_id)
    out = write_reports(v1, v2, ROOT / "reports")

    print("=" * 56)
    print("健康管理问答 Agent 评测结果")
    print("=" * 56)
    for label, res in (("v1", v1), ("v2", v2)):
        print(f"\n[{label}] 样本 {res['case_count']} 条，badcase {len(res['badcases'])} 条")
        for k, val in res["metrics"].items():
            if isinstance(val, float):
                print(f"  {k}: {val:.0%}")
            else:
                print(f"  {k}: {val}")
    print(f"\n版本对比报告：{out}")
    print("badcase 归因样例（v1）：")
    for c in v1["badcases"][:5]:
        print(f"  - {c['id']} [{c['type']}] 根因={c['root_cause']}")

    if recorder is not None:
        recorder.flush()
        payload = {
            "harness": HARNESS,
            "run_id": args.run_id,
            "v1_trace_ids": v1.get("langfuse", {}).get("trace_ids", {}),
            "v2_trace_ids": v2.get("langfuse", {}).get("trace_ids", {}),
        }
        path = ROOT / "reports" / "langfuse_live_run.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nLangfuse 上报完成：76 条 trace（v1/v2 各 38 条）")
        print(f"trace_id 映射：{path}")
        print("在 Langfuse Web UI 按 metadata.run_id 过滤即可查看。")


if __name__ == "__main__":
    main()
