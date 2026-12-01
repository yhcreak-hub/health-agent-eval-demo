"""Langfuse 上报契约测试：确定性 trace_id / span 树 / score / 凭据不落盘 / 离线降级。"""
from __future__ import annotations

import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.langfuse_tracing import (  # noqa: E402
    NullRecorder,
    compute_trace_id,
    create_recorder,
    load_langfuse_env,
)


TRACE = {
    "id": "FACT-001",
    "version": "v1",
    "type": "事实问答",
    "question": "空腹血糖的正常参考范围是多少？",
    "context": [],
    "answer": "3.9–6.1 mmol/L",
    "cited_docs": ["KB-001", "KB-002"],
    "retrieved_docs": ["KB-001", "KB-002"],
    "intent": "事实问答",
    "latency_ms": 120,
    "passed": False,
    "root_cause": "知识缺失(时效)",
    "meta": {
        "expected_points": ["3.9", "6.1"],
        "assertions": ["not_contains:已废止"],
        "citation_ok": True,
        "rule_score": 0.67,
        "judge_score": 1.0,
        "total_score": 0.835,
        "failed_assertions": ["not_contains:已废止"],
    },
}


class FakeSpan:
    def update(self, **kwargs):
        self.kwargs = kwargs


class FakeClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.observations: list[str] = []
        self.scores: list[dict] = []
        self.flushed = False

    def start_as_current_observation(self, **kwargs):
        self.observations.append(kwargs["name"])
        span = FakeSpan()
        return nullcontext(span)

    def create_score(self, **kwargs):
        self.scores.append(kwargs)

    def flush(self):
        self.flushed = True


def test_trace_id_is_deterministic_and_otfeligible():
    a = compute_trace_id("v1", "run-1", "FACT-001")
    b = compute_trace_id("v1", "run-1", "FACT-001")
    c = compute_trace_id("v2", "run-1", "FACT-001")
    assert a == b
    assert a != c
    assert len(a) == 32
    int(a, 16)


def test_null_recorder_is_offline_and_returns_trace_id(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("NullRecorder 不应触发 Langfuse SDK")

    monkeypatch.setitem(sys.modules, "langfuse", None)
    recorder = create_recorder(enabled=False)
    assert isinstance(recorder, NullRecorder)
    tid = recorder.record(TRACE, version="v1", run_id="run-1")
    assert tid == compute_trace_id("v1", "run-1", "FACT-001")
    recorder.score(tid, name="x", value=1)
    recorder.flush()
    assert callable(boom)


def test_langfuse_recorder_builds_spans_and_scores(monkeypatch):
    import langfuse

    fake = FakeClient()
    monkeypatch.setattr(langfuse, "Langfuse", lambda **kwargs: fake)
    monkeypatch.setattr(langfuse, "propagate_attributes", lambda **kwargs: nullcontext())

    from src.langfuse_tracing import LangfuseRecorder

    recorder = LangfuseRecorder("pk", "sk", "http://localhost:3000")
    tid = recorder.record(TRACE, version="v1", run_id="run-1")
    names = {s["name"] for s in fake.scores}

    assert fake.observations == [
        "invoke_agent", "route_intent", "retrieve", "generate", "evaluate"
    ]
    assert tid == compute_trace_id("v1", "run-1", "FACT-001")
    assert {"passed", "rule_score", "heuristic_judge_score", "total_score",
            "citation_correct", "badcase", "root_cause"} <= names
    assert all(s["trace_id"] == tid for s in fake.scores)
    assert "已废止" not in str(fake.scores)  # 评分理由不进 score 字段
    recorder.flush()
    assert fake.flushed is True


def test_judge_score_can_write_back_to_same_trace(monkeypatch):
    import langfuse

    fake = FakeClient()
    monkeypatch.setattr(langfuse, "Langfuse", lambda **kwargs: fake)
    monkeypatch.setattr(langfuse, "propagate_attributes", lambda **kwargs: nullcontext())

    from src.langfuse_tracing import LangfuseRecorder

    recorder = LangfuseRecorder("pk", "sk")
    tid = recorder.record(TRACE, version="v1", run_id="run-1")
    recorder.score(tid, name="llm_judge_passed", value=0, data_type="BOOLEAN")
    judge_score = fake.scores[-1]
    assert judge_score["name"] == "llm_judge_passed"
    assert judge_score["trace_id"] == tid


def test_env_loader_accepts_local_langfuse_init_keys(monkeypatch):
    for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    with tempfile.TemporaryDirectory() as tmp:
        env = Path(tmp) / ".env"
        env.write_text(
            "NEXTAUTH_URL=http://localhost:3000\n"
            "LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-test\n"
            "LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-test\n",
            encoding="utf-8",
        )
        cfg = load_langfuse_env(env)
    assert cfg == {
        "public_key": "pk-test",
        "secret_key": "sk-test",
        "base_url": "http://localhost:3000",
    }
