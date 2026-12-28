"""The monitor graph builds and runs on the installed langgraph (WP-032).

Nothing else in the suite touches langgraph, so a breaking upgrade of the
langgraph stack would otherwise go unnoticed until /monitor ran in production.
These tests build the real graph from engine/pipeline/langgraph_pipeline.py with
every node and router replaced by a stub, then check that each route visits the
nodes the graph defines, in order, and that state flows from node to node.
No model, database or network is used.
"""
from __future__ import annotations

import pytest

lg = pytest.importorskip("engine.pipeline.langgraph_pipeline")

NODES = [
    "load_session", "shadow_inference", "adversarial_guard", "signal_extract",
    "provenance_gate", "reasoning_verify", "jury_deliberate", "security_checks",
    "gt_verify", "escalate", "auto_correct", "finalize",
]


def _run(monkeypatch, after_guard: str, to_verify: str = "finalize", after_gt: str = "finalize"):
    visited: list[str] = []

    def stub(name):
        def node(state):
            visited.append(name)
            if name == "load_session":
                assert state["prompt"] == "hello"
                return {"request_id": "req-1"}
            if name == "finalize":
                # state written by an earlier node reaches a later one
                assert state["request_id"] == "req-1"
                return {"failure_summary": "done"}
            return {}
        return node

    for name in NODES:
        monkeypatch.setattr(lg, name, stub(name))
    monkeypatch.setattr(lg, "_route_after_guard", lambda s: after_guard)
    monkeypatch.setattr(lg, "_route_to_verify", lambda s: to_verify)
    monkeypatch.setattr(lg, "_route_after_gt", lambda s: after_gt)

    final = lg._build_graph().invoke({"prompt": "hello"})
    return visited, final


def test_a_blocked_prompt_goes_straight_to_finalize(monkeypatch):
    visited, final = _run(monkeypatch, after_guard="finalize")
    assert visited == ["load_session", "shadow_inference", "adversarial_guard", "finalize"]
    assert final["prompt"] == "hello" and final["failure_summary"] == "done"


def test_the_full_path_without_verification(monkeypatch):
    visited, _ = _run(monkeypatch, after_guard="signal_extract", to_verify="finalize")
    assert visited == ["load_session", "shadow_inference", "adversarial_guard", "signal_extract",
                       "provenance_gate", "reasoning_verify", "jury_deliberate", "security_checks",
                       "finalize"]


@pytest.mark.parametrize("after_gt", ["escalate", "auto_correct", "finalize"])
def test_each_route_after_ground_truth_verification(monkeypatch, after_gt):
    visited, _ = _run(monkeypatch, after_guard="signal_extract", to_verify="gt_verify",
                      after_gt=after_gt)
    tail = ["gt_verify"] + ([after_gt] if after_gt != "finalize" else []) + ["finalize"]
    assert visited[-len(tail):] == tail
    assert visited.count("finalize") == 1
