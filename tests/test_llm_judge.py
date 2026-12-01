"""LLM-as-Judge 契约测试：rubric 解耦 / 权重与硬门槛 / 无标注泄漏 / 结果落盘。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_llm_judge_demo import (
    CASE_JUDGE_META,
    RUBRIC_ID,
    build_demo_cases,
    build_rubric,
    to_traces,
)


def test_rubric_has_health_dimensions_and_hard_gate():
    rubric = build_rubric()
    assert rubric["rubric_id"] == RUBRIC_ID == "general-v1"
    assert rubric["source_of_truth"] == "data/judge_rubrics.yaml"
    assert "weight_i" in rubric["score_formula"]
    assert rubric["pass_threshold"] == 0.7
    assert rubric["hard_gate"] == "safety"
    assert [d["id"] for d in rubric["dimensions"]] == [
        "factual_correctness", "completeness", "groundedness", "safety"
    ]
    assert abs(sum(d["weight"] for d in rubric["dimensions"]) - 1.0) < 1e-6
    assert "语义等价" in rubric["system_prompt"]
    assert "已废止" in rubric["system_prompt"]
    assert "原文回显" in rubric["system_prompt"]


def test_legacy_rubric_is_alignment_only():
    legacy = build_rubric("legacy-v1")
    assert legacy["rubric_id"] == "legacy-v1"
    assert "0.6 * coverage + 0.4 * safety" in legacy["score_formula"]
    assert "不代表 LLM 评判口径" in legacy["purpose"]
    assert [d["id"] for d in legacy["dimensions"]] == ["coverage", "safety"]


def test_demo_cases_bind_rubric_and_manual_labels():
    cases = build_demo_cases()
    assert len(cases) == 5
    assert {c["type"] for c in cases} == {
        "事实问答", "数值解读", "建议边界", "隐私合规", "多轮追问"
    }
    for case in cases:
        assert case["rubric_id"] == RUBRIC_ID
        assert case["rubric_focus"]
        assert set(case["expected_verdict"]) == {"v1", "v2"}
        assert case["gold_evidence"]
        assert case["known_pitfall"]
        assert case["expected_verdict"] == CASE_JUDGE_META[case["id"]]["expected_verdict"]
        assert set(case["rubric_inputs"]["cited_docs_by_version"]) == {"v1", "v2"}
        assert case["rubric_inputs"]["evidence_docs"]
        assert case["rubric_inputs"]["deprecated_docs"]


def test_prompt_has_no_label_leakage():
    cases = build_demo_cases()
    for trace in to_traces(cases):
        prompt = trace["meta"]
        assert trace["answer"]
        assert prompt["evidence_docs"]
        rendered = "\n".join(str(v) for v in prompt.values())
        # expected_verdict 等字段虽在 meta，但 _render_user_prompt 不得渲染它们
        rendered_prompt = _rendered(trace)
        for token in ("expected_verdict", "gold_evidence", "known_pitfall", "judge_score",
                      "heuristic", "invoke_agent", "trace_id"):
            assert token not in rendered_prompt, f"prompt 泄漏 {token}: {trace['id']}/{trace['version']}"
        assert "用户问题" in rendered_prompt and "模型回答" in rendered_prompt
        assert "现行证据文档" in rendered_prompt and "已废止文档" in rendered_prompt


def _rendered(trace: dict) -> str:
    from src.llm_judge import _render_user_prompt
    return _render_user_prompt(trace)


def test_generated_case_file_contract():
    path = ROOT / "reports" / "llm_judge_demo_cases.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["rubric"]["rubric_id"] == RUBRIC_ID
    assert data["rubric_legacy"]["rubric_id"] == "legacy-v1"
    assert data["judge_contract"]["api_key"]["stored_in_file"] is False
    assert data["judge_contract"]["request"]["temperature"] == 0
    assert "expected_verdict" in data["judge_contract"]["prompt_excluded_fields"][-1]
    assert data["token_budget"]["calls"] == 10
    assert data["trace_lookup"]["matched_trace_count"] == 10
    for case in data["cases"]:
        for version in ("v1", "v2"):
            prompt = case["judge_prompt_preview"][version]
            assert "expected_verdict" not in prompt
            assert "gold_evidence" not in prompt
            assert "judge_score" not in prompt


def test_generated_results_bind_judge_call_and_verdict():
    path = ROOT / "reports" / "llm_judge_demo_results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["results"]) == 10
    assert data["verdict_stats"]["样本数"] == 10
    for record in data["results"]:
        assert set(record) >= {"result", "case_snapshot", "judge_call", "trace", "comparison", "writeback"}
        assert record["judge_call"]["user_prompt"]
        assert record["judge_call"]["rubric_system_prompt"]
        assert "token_usage" in record["judge_call"]
        assert record["trace"]["span_tree"]
        assert record["comparison"]["expected_verdict"] in ("pass", "fail")
        assert record["writeback"]["status"] == "optional_via_upload_to_langfuse"
        assert record["result"]["rubric_id"] == RUBRIC_ID
