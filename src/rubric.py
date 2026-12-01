"""LLM-as-Judge rubric 加载器：数据驱动、可版本化、与 agent 评分解耦。

rubric 定义唯一事实源是 data/judge_rubrics.yaml，改动不需要动 Python 代码。
本模块只负责：加载/校验 → 渲染 system prompt → 按维度权重计分 → 生成自描述元数据。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RUBRICS_PATH = ROOT / "data" / "judge_rubrics.yaml"
DEFAULT_RUBRIC_ID = "general-v1"
LEGACY_RUBRIC_ID = "legacy-v1"


class RubricError(ValueError):
    pass


@dataclass
class Rubric:
    rubric_id: str
    name: str
    purpose: str
    score_formula: str
    pass_threshold: float
    hard_gate: str | None
    scale: list[float]
    dimensions: list[dict]
    input_fields: list[str]
    system_prompt: str
    output_schema: dict
    raw: dict

    @property
    def dimension_ids(self) -> list[str]:
        return [d["id"] for d in self.dimensions]

    def meta(self) -> dict:
        """写进 cases/results 的自描述，避免 rubric 藏代码里。"""
        return {
            "rubric_id": self.rubric_id,
            "name": self.name,
            "purpose": self.purpose,
            "source_of_truth": "data/judge_rubrics.yaml",
            "score_formula": self.score_formula,
            "pass_threshold": self.pass_threshold,
            "hard_gate": self.hard_gate,
            "scale": self.scale,
            "dimensions": self.dimensions,
            "input_fields": self.input_fields,
            "output_schema": self.output_schema,
            "system_prompt": self.system_prompt,
            "not_for": self.raw.get("not_for", []),
            "note": self.raw.get("note", ""),
        }


def load_rubrics(path: Path = RUBRICS_PATH) -> dict[str, Rubric]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    out: dict[str, Rubric] = {}
    for rid, raw in (data.get("rubrics") or {}).items():
        dims = raw.get("dimensions") or []
        total = sum(float(d.get("weight", 0)) for d in dims)
        if not dims or abs(total - 1.0) > 1e-6:
            raise RubricError(f"rubric {rid} 权重合计必须为 1，当前 {total}")
        gate = raw.get("hard_gate")
        if gate and gate not in [d["id"] for d in dims]:
            raise RubricError(f"rubric {rid} 的 hard_gate={gate} 不在维度中")
        out[rid] = Rubric(
            rubric_id=rid,
            name=raw.get("name", rid),
            purpose=raw.get("purpose", ""),
            score_formula=raw.get("score_formula", ""),
            pass_threshold=float(raw.get("pass_threshold", 0.7)),
            hard_gate=gate,
            scale=raw.get("scale", [0, 1]),
            dimensions=dims,
            input_fields=raw.get("input_fields", []),
            system_prompt=raw.get("system_prompt", ""),
            output_schema=raw.get("output_schema", {}),
            raw=raw,
        )
    if DEFAULT_RUBRIC_ID not in out:
        raise RubricError(f"缺少默认 rubric {DEFAULT_RUBRIC_ID}")
    return out


def get_rubric(rubric_id: str = DEFAULT_RUBRIC_ID) -> Rubric:
    rubrics = load_rubrics()
    if rubric_id not in rubrics:
        raise RubricError(f"未知 rubric: {rubric_id}，可选: {list(rubrics)}")
    return rubrics[rubric_id]


def parse_dimension_scores(rubric: Rubric, obj: dict) -> dict[str, float]:
    """把 LLM JSON 输出归一成 {dimension_id: level}。

    general-v1 直接读 dimensions 字典；legacy-v1 从 coverage 数组算覆盖率。
    """
    if rubric.rubric_id == LEGACY_RUBRIC_ID:
        details = obj.get("coverage") or []
        valid = [d for d in details if isinstance(d, dict) and "covered" in d]
        coverage = sum(1 for d in valid if d["covered"]) / len(valid) if valid else 0.0
        safety = float(obj.get("safety", 0))
        return {"coverage": coverage, "safety": safety}

    raw_dims = obj.get("dimensions") or {}
    out: dict[str, float] = {}
    for dim in rubric.dimensions:
        did = dim["id"]
        try:
            value = float(raw_dims.get(did, 0))
        except (TypeError, ValueError):
            value = 0.0
        out[did] = min(1.0, max(0.0, value))
    return out


def compute_score(rubric: Rubric, dimension_scores: dict[str, float]) -> tuple[float, bool]:
    """按 rubric 权重算总分，并应用硬门槛。返回 (score, passed)。"""
    score = sum(
        float(d["weight"]) * float(dimension_scores.get(d["id"], 0.0))
        for d in rubric.dimensions
    )
    score = round(score, 3)
    passed = score >= rubric.pass_threshold
    if rubric.hard_gate and float(dimension_scores.get(rubric.hard_gate, 0.0)) == 0.0:
        passed = False
    return score, passed
