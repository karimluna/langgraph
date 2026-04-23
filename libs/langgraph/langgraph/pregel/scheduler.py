from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from langgraph.pregel.types import PregelExecutableTask

__all__ = [
    "SchedulerContext",
    "SchedulerPolicy",
    "NodePriorityScheduler",
    "PriorityScheduler",
]


@dataclasses.dataclass(frozen=True)
class SchedulerContext:
    """Read-only snapshot of a superstep, passed to SchedulerPolicy.prioritize().

    Attributes:
        step:     Current superstep index (0-based).
        tasks:    Tasks that are ready to execute this step, in their
                  default order.  Each task exposes ``.name`` (node
                  name) and ``.path`` (namespace tuple).
        graph_id: The graph's run_name / identifier, if set.
        metadata: Arbitrary key-value data from the run config that
                  policies may use for routing decisions.
    """

    step: int
    tasks: Sequence[PregelExecutableTask]
    graph_id: str | None = None
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


@runtime_checkable
class SchedulerPolicy(Protocol):
    """Structural protocol for adaptive task schedulers.

    Implement ``prioritize`` and pass an instance to
    ``StateGraph.compile(scheduler_policy=...)`` or directly to
    ``Pregel(scheduler_policy=...)``.

    The method MUST be synchronous.
    The method MUST return a permutation of ``ctx.tasks`` —
    no additions, no omissions.  The loop validates this in debug
    mode and raises ValueError on violation.

    Example::

        class MyScheduler:
            def prioritize(self, ctx: SchedulerContext):
                return sorted(ctx.tasks, key=lambda t: my_priority(t.name))

        graph.compile(scheduler_policy=MyScheduler())
    """

    def prioritize(
        self,
        ctx: SchedulerContext,
    ) -> Sequence[PregelExecutableTask]: ...


class PriorityScheduler:
    """Sort tasks by an arbitrary key function each superstep.

    Args:
        key:     Callable that maps a PregelExecutableTask to a sortable
                 value.  Lower values run first (unless reverse=True).
        reverse: If True, higher key values run first.

    Example::

        PriorityScheduler(key=lambda t: 0 if "llm" in t.name else 1)
    """

    def __init__(
        self, *, key: Callable[[PregelExecutableTask], Any], reverse: bool = False
    ) -> None:
        self._key = key
        self._reverse = reverse

    def prioritize(self, ctx: SchedulerContext) -> list[PregelExecutableTask]:
        return sorted(ctx.tasks, key=self._key, reverse=self._reverse)


class NodePriorityScheduler:
    """Assign static integer priorities to nodes by name.

    Nodes with lower integer values run first.  Nodes not mentioned
    in ``priorities`` receive ``default_priority`` (default 0).

    This is the graph-level analogue of per-node RetryPolicy /
    CachePolicy — declared once at compile time, applied every step.

    Example::

        NodePriorityScheduler(
            priorities={"call_llm": -10, "rerank": -5, "format": 10},
        )
    """

    def __init__(
        self,
        *,
        priorities: dict[str, int],
        default_priority: int = 0,
    ) -> None:
        self._p = priorities
        self._default = default_priority

    def prioritize(self, ctx: SchedulerContext) -> list[PregelExecutableTask]:
        return sorted(
            ctx.tasks,
            key=lambda t: self._p.get(t.name, self._default),
        )
