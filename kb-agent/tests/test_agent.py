import pytest

from agent.errors import DecisionError
from agent.loop import run_agent
from agent.validator import validate_decision


class FakeTools:
    def search_knowledge(self, query, tag=None):
        return '<fragment source="[[Суп#Інгредієнти]]">картопля</fragment>'

    def read_note(self, path):
        return '<note source="[[Суп]]">повна нотатка</note>'


def test_validator_rejects_unknown_action():
    with pytest.raises(DecisionError, match="unknown action"):
        validate_decision({"action": "delete_note", "arguments": {}})


def test_validator_rejects_extra_argument():
    with pytest.raises(DecisionError, match="unexpected arguments"):
        validate_decision({"action": "read_note", "arguments": {"path": "Суп.md", "root": "/"}})


def test_agent_search_then_finish():
    decisions = iter([
        {"action": "search_knowledge", "arguments": {"query": "суп"}},
        {"action": "finish", "arguments": {"answer": "Суп містить картоплю [[Суп#Інгредієнти]]."}},
    ])
    state = run_agent("Питання", decide=lambda *args: next(decisions), tools=FakeTools(), verbose=False)
    assert state.stop_reason == "finish"
    assert len(state.observations) == 1
    assert "fragment" in state.observations[0]


def test_agent_requires_search_before_finish():
    decisions = iter([
        {"action": "finish", "arguments": {"answer": "unsupported"}},
        {"action": "search_knowledge", "arguments": {"query": "суп"}},
        {"action": "finish", "arguments": {"answer": "Є дані [[Суп#Інгредієнти]]."}},
    ])
    state = run_agent("Питання", decide=lambda *args: next(decisions), tools=FakeTools(), verbose=False)
    assert state.stop_reason == "finish"
    assert "finish requires" in state.trace[0]["observation"]
    assert state.trace[1]["action"] == "search_knowledge"


def test_agent_stops_at_max_steps():
    state = run_agent(
        "Питання", max_steps=2,
        decide=lambda *args: {"action": "search_knowledge", "arguments": {"query": "суп"}},
        tools=FakeTools(), verbose=False,
    )
    assert state.stop_reason == "max_steps"
    assert state.step == 2
