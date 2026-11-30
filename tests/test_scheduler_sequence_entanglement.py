"""Tests for ordering entanglement along chains of edges."""

from __future__ import annotations

import pytest

from graphqomb.common import Axis, AxisMeasBasis, Sign
from graphqomb.graphstate import GraphState
from graphqomb.scheduler import Scheduler


def _star(num_leaves: int) -> tuple[Scheduler, int, list[int]]:
    """Scheduler of a star graph without measurement dependencies, and its center and leaves."""
    graph = GraphState()
    center = graph.add_node()
    leaves = [graph.add_node() for _ in range(num_leaves)]
    for node in (center, *leaves):
        graph.assign_meas_basis(node, AxisMeasBasis(Axis.X, Sign.PLUS))
    for leaf in leaves:
        graph.add_edge(center, leaf)
    return Scheduler(graph, {}), center, leaves


def _times(scheduler: Scheduler, edges: list[tuple[int, int]]) -> list[int | None]:
    by_edge = {frozenset(edge): time for edge, time in scheduler.entangle_time.items()}
    return [by_edge[frozenset(edge)] for edge in edges]


def test_sequence_entanglement_puts_a_chain_in_increasing_slices() -> None:
    scheduler, center, leaves = _star(4)
    nodes = [center, *leaves]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 1))
    chain = [(center, leaves[index]) for index in (2, 0, 3, 1)]

    scheduler.sequence_entanglement([chain])

    assert _times(scheduler, chain) == [0, 1, 2, 3]
    assert scheduler.prepare_time == dict.fromkeys(nodes, 0)
    assert scheduler.measure_time == dict.fromkeys(nodes, 4)
    scheduler.validate_schedule()


def test_sequence_entanglement_accepts_either_edge_orientation() -> None:
    scheduler, center, leaves = _star(3)
    nodes = [center, *leaves]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 1))
    chain = [(leaves[1], center), (center, leaves[2]), (leaves[0], center)]

    scheduler.sequence_entanglement([chain])

    assert _times(scheduler, chain) == [0, 1, 2]


def test_sequence_entanglement_is_idempotent() -> None:
    scheduler, center, leaves = _star(4)
    nodes = [center, *leaves]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 1))
    chain = [(center, leaf) for leaf in reversed(leaves)]
    scheduler.sequence_entanglement([chain])
    first = (dict(scheduler.prepare_time), dict(scheduler.measure_time), dict(scheduler.entangle_time))

    scheduler.sequence_entanglement([chain])

    assert (scheduler.prepare_time, scheduler.measure_time, scheduler.entangle_time) == first


def test_sequence_entanglement_keeps_times_that_already_follow_the_chain() -> None:
    scheduler, center, leaves = _star(3)
    nodes = [center, *leaves]
    chain = [(center, leaf) for leaf in leaves]
    entangle_time = dict(zip(chain, (2, 5, 7), strict=True))
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 9), entangle_time)

    scheduler.sequence_entanglement([chain])

    assert _times(scheduler, chain) == [2, 5, 7]
    assert scheduler.measure_time == dict.fromkeys(nodes, 9)


def test_sequence_entanglement_keeps_the_slice_of_edges_outside_the_chains() -> None:
    scheduler, center, leaves = _star(4)
    nodes = [center, *leaves]
    hand_set = [(center, leaves[2]), (center, leaves[3])]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 4), {hand_set[0]: 2, hand_set[1]: 3})
    chain = [(center, leaves[1]), (center, leaves[0])]

    scheduler.sequence_entanglement([chain])

    # Slice 0 is split in two; the later slices move by one and keep their contents.
    assert _times(scheduler, chain) == [0, 1]
    assert _times(scheduler, hand_set) == [3, 4]
    assert scheduler.measure_time == dict.fromkeys(nodes, 5)
    scheduler.validate_schedule()


def test_sequence_entanglement_orders_chains_that_share_an_edge() -> None:
    scheduler, center, leaves = _star(4)
    nodes = [center, *leaves]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 1))
    first, second, third, fourth = ((center, leaf) for leaf in leaves)

    # first < second < third, and first < fourth.
    scheduler.sequence_entanglement([[first, second], [second, third], [first, fourth]])

    assert _times(scheduler, [first, second, third, fourth]) == [0, 1, 2, 1]
    scheduler.validate_schedule()


def test_sequence_entanglement_moves_an_edge_before_the_measurement_a_later_edge_needs() -> None:
    scheduler, center, (early, late) = _star(2)
    prepare = {center: 0, early: 0, late: 0}
    measure = {early: 2, late: 5, center: 6}
    scheduler.manual_schedule(prepare, measure, {(center, late): 3, (center, early): 0})

    scheduler.sequence_entanglement([[(center, late), (center, early)]])

    # The late edge has to precede the early one, which ends before slice 2.
    assert _times(scheduler, [(center, late), (center, early)]) == [1, 2]
    assert scheduler.prepare_time == prepare
    assert scheduler.measure_time == {early: 3, late: 6, center: 7}
    scheduler.validate_schedule()


def test_sequence_entanglement_does_not_prepare_a_node_earlier_unless_asked() -> None:
    scheduler, center, (early, late) = _star(2)
    prepare = {center: 0, early: 0, late: 3}
    measure = {early: 2, late: 5, center: 6}
    scheduler.manual_schedule(prepare, measure)
    before = (dict(scheduler.prepare_time), dict(scheduler.measure_time), dict(scheduler.entangle_time))
    chain = [(center, late), (center, early)]

    with pytest.raises(ValueError, match=rf"node {late} is prepared at time slice 3.*prepare_earlier=True"):
        scheduler.sequence_entanglement([chain])
    assert (scheduler.prepare_time, scheduler.measure_time, scheduler.entangle_time) == before

    scheduler.sequence_entanglement([chain], prepare_earlier=True)

    assert _times(scheduler, chain) == [1, 2]
    assert scheduler.prepare_time == {center: 0, early: 0, late: 1}
    assert scheduler.measure_time == {early: 3, late: 6, center: 7}
    scheduler.validate_schedule()


def test_sequence_entanglement_rejects_chains_that_order_edges_in_a_cycle() -> None:
    scheduler, center, leaves = _star(2)
    nodes = [center, *leaves]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 1))
    first, second = ((center, leaf) for leaf in leaves)

    with pytest.raises(ValueError, match="cycle"):
        scheduler.sequence_entanglement([[first, second], [second, first]])
    with pytest.raises(ValueError, match="cycle"):
        scheduler.sequence_entanglement([[first, second, first]])


def test_sequence_entanglement_rejects_an_edge_that_is_not_in_the_graph() -> None:
    scheduler, center, leaves = _star(2)
    nodes = [center, *leaves]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 1))

    with pytest.raises(ValueError, match="not an edge of the graph"):
        scheduler.sequence_entanglement([[(center, leaves[0]), (leaves[0], leaves[1])]])


def test_sequence_entanglement_rejects_one_chain_passed_in_place_of_the_chains() -> None:
    scheduler, center, leaves = _star(2)
    nodes = [center, *leaves]
    scheduler.manual_schedule(dict.fromkeys(nodes, 0), dict.fromkeys(nodes, 1))
    chain = [(center, leaves[0]), (center, leaves[1])]
    before = (scheduler.prepare_time, scheduler.measure_time, scheduler.entangle_time)

    with pytest.raises(ValueError, match=r"pass \[chain\]"):
        scheduler.sequence_entanglement(chain)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    assert (scheduler.prepare_time, scheduler.measure_time, scheduler.entangle_time) == before

    scheduler.sequence_entanglement([chain])
    assert _times(scheduler, chain) == [0, 1]


def test_sequence_entanglement_requires_a_valid_schedule() -> None:
    scheduler, center, leaves = _star(2)

    with pytest.raises(ValueError, match="no preparation time scheduled"):
        scheduler.sequence_entanglement([[(center, leaves[0]), (center, leaves[1])]])
