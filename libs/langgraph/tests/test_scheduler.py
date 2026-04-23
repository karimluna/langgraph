import asyncio
import dataclasses
import operator
from typing import Annotated
from unittest.mock import MagicMock

import pytest
from typing_extensions import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.pregel.scheduler import (
    NodePriorityScheduler,
    PriorityScheduler,
    SchedulerContext,
    SchedulerPolicy,
)


def _make_task(name: str) -> MagicMock:
    t = MagicMock()
    t.name = name
    t.id = name
    return t


def _ctx(*names: str, step: int = 0) -> SchedulerContext:
    return SchedulerContext(step=step, tasks=[_make_task(n) for n in names])


class TestSchedulerContext:
    def test_frozen(self):
        ctx = _ctx("a", "b")
        with pytest.raises(dataclasses.FrozenInstanceError):
            ctx.step = 99

    def test_metadata_defaults_empty(self):
        ctx = _ctx("a")
        assert ctx.metadata == {}

    def test_graph_id_optional(self):
        ctx = _ctx("a")
        assert ctx.graph_id is None


class TestSchedulerProtocol:
    def test_node_priority_scheduler_satisfies_protocol(self):
        s = NodePriorityScheduler(priorities={})
        assert isinstance(s, SchedulerPolicy)

    def test_priority_scheduler_satisfies_protocol(self):
        s = PriorityScheduler(key=lambda t: t.name)
        assert isinstance(s, SchedulerPolicy)

    def test_arbitrary_class_satisfies_protocol(self):
        class Custom:
            def prioritize(self, ctx):
                return ctx.tasks

        assert isinstance(Custom(), SchedulerPolicy)

    def test_missing_method_fails_protocol(self):
        class Bad:
            pass

        assert not isinstance(Bad(), SchedulerPolicy)


class TestNodePriorityScheduler:
    def test_known_nodes_sorted_ascending(self):
        s = NodePriorityScheduler(priorities={"b": 1, "a": 0})
        result = s.prioritize(_ctx("b", "a"))
        assert [t.name for t in result] == ["a", "b"]

    def test_unknown_node_gets_default(self):
        s = NodePriorityScheduler(priorities={"llm": -10}, default_priority=5)
        result = s.prioritize(_ctx("other", "llm"))
        assert result[0].name == "llm"

    def test_single_task_unchanged(self):
        s = NodePriorityScheduler(priorities={})
        result = s.prioritize(_ctx("x"))
        assert result[0].name == "x"

    def test_empty_tasks_unchanged(self):
        s = NodePriorityScheduler(priorities={})
        ctx = SchedulerContext(step=0, tasks=[])
        assert s.prioritize(ctx) == []

    def test_result_is_permutation(self):
        s = NodePriorityScheduler(priorities={"c": 3, "a": 1, "b": 2})
        ctx = _ctx("b", "c", "a")
        result = s.prioritize(ctx)
        assert {t.name for t in result} == {"a", "b", "c"}
        assert len(result) == 3


class TestPriorityScheduler:
    def test_key_applied(self):
        s = PriorityScheduler(key=lambda t: t.name)
        result = s.prioritize(_ctx("c", "a", "b"))
        assert [t.name for t in result] == ["a", "b", "c"]

    def test_reverse(self):
        s = PriorityScheduler(key=lambda t: t.name, reverse=True)
        result = s.prioritize(_ctx("a", "b", "c"))
        assert result[0].name == "c"


class State(TypedDict):
    log: Annotated[list[str], operator.add]


def _make_logging_graph():
    """Graph with two parallel branches off START."""

    def fast(s):
        return {"log": ["fast"]}

    def slow(s):
        return {"log": ["slow"]}

    b = StateGraph(State)
    b.add_node("fast", fast)
    b.add_node("slow", slow)
    b.add_edge(START, "fast")
    b.add_edge(START, "slow")
    b.add_edge("fast", END)
    b.add_edge("slow", END)
    return b


class TestIntegration:
    def test_no_policy_graph_runs_correctly(self):
        g = _make_logging_graph().compile()
        out = g.invoke({"log": []})
        assert set(out["log"]) == {"fast", "slow"}

    def test_policy_called_once_per_superstep(self):
        call_count = []

        class Counter:
            def prioritize(self, ctx):
                call_count.append(ctx.step)
                return ctx.tasks

        g = _make_logging_graph().compile(scheduler_policy=Counter())
        g.invoke({"log": []})
        assert len(call_count) >= 1
        assert 0 in call_count

    def test_policy_output_is_permutation(self):
        s = NodePriorityScheduler(priorities={"slow": 0, "fast": 1})
        g = _make_logging_graph().compile(scheduler_policy=s)
        out = g.invoke({"log": []})
        assert set(out["log"]) == {"fast", "slow"}

    def test_output_unchanged_with_identity_policy(self):
        class Identity:
            def prioritize(self, ctx):
                return ctx.tasks

        g_no_policy = _make_logging_graph().compile()
        g_identity = _make_logging_graph().compile(scheduler_policy=Identity())
        assert set(g_no_policy.invoke({"log": []})["log"]) == set(
            g_identity.invoke({"log": []})["log"]
        )

    def test_async_loop_applies_policy(self):
        called = []

        class Spy:
            def prioritize(self, ctx):
                called.append(ctx.step)
                return ctx.tasks

        g = _make_logging_graph().compile(scheduler_policy=Spy())
        asyncio.run(g.ainvoke({"log": []}))
        assert len(called) >= 1

    def test_context_step_increments(self):
        steps_seen = []

        class StepLogger:
            def prioritize(self, ctx):
                steps_seen.append(ctx.step)
                return ctx.tasks

        b = StateGraph(State)
        b.add_node("a", lambda s: {"log": ["a"]})
        b.add_node("b", lambda s: {"log": ["b"]})
        b.add_edge(START, "a")
        b.add_edge("a", "b")
        b.add_edge("b", END)
        g = b.compile(scheduler_policy=StepLogger())
        g.invoke({"log": []})
        assert steps_seen == list(range(len(steps_seen)))
