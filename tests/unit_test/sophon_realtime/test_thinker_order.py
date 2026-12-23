# SPDX-License-Identifier: Apache-2.0
"""The Sophon-Realtime thinker's admission order: the turn question first, the speaker's clause second, the thought last."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.managers.schedule_policy import AddReqResult

from sglang_omni.models.sophon_realtime import thinker_scheduler
from sglang_omni.models.sophon_realtime.thinker_scheduler import (
    SPEAKER,
    THOUGHT,
    TURN_QUESTION,
    SophonThinkerScheduler,
    request_rank,
    thought_waits,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler


def request(is_turn_question=False, opens_reply=False):
    return SimpleNamespace(
        omni_data=SimpleNamespace(
            is_turn_question=is_turn_question, opens_reply=opens_reply
        )
    )


def test_the_turn_question_ranks_first_and_the_thought_last() -> None:
    assert request_rank(request(is_turn_question=True)) == TURN_QUESTION
    assert request_rank(request(opens_reply=True)) == SPEAKER
    assert request_rank(request()) == THOUGHT
    assert request_rank(SimpleNamespace()) == THOUGHT


def test_the_thought_waits_for_the_others_but_not_longer_than_its_yield() -> None:
    now = [10.0]
    thought = request()
    question = request(is_turn_question=True)

    def clock():
        return now[0]

    assert thought_waits(thought, [question], 0.35, clock)
    now[0] += 0.2
    assert thought_waits(thought, [question], 0.35, clock)
    # Nothing goes before it: it goes in.
    assert not thought_waits(thought, [request()], 0.35, clock)
    now[0] += 0.2
    # Past its yield it goes in whatever waits.
    assert not thought_waits(thought, [question], 0.35, clock)
    # Off, or not a thought: never held.
    assert not thought_waits(request(), [question], 0.0, clock)
    assert not thought_waits(question, [request(opens_reply=True)], 0.35, clock)


class RecordingAdder:
    def __init__(self) -> None:
        self.running_batch: SimpleNamespace = SimpleNamespace(
            reqs=[request(is_turn_question=True)]
        )
        self.admitted: list[SimpleNamespace] = []

    def add_one_req(
        self,
        req: SimpleNamespace,
        has_chunked_req: bool,
        truncation_align_size: int | None,
    ) -> AddReqResult:
        assert not has_chunked_req and truncation_align_size == 16
        self.admitted.append(req)
        return AddReqResult.CONTINUE


def make_scheduler(
    monkeypatch: pytest.MonkeyPatch, tp_size: int, is_entry_rank: bool
) -> SophonThinkerScheduler:
    monkeypatch.setattr(
        OmniScheduler, "get_prefill_adder_class", lambda self: RecordingAdder
    )
    scheduler = object.__new__(SophonThinkerScheduler)
    scheduler.tp_size = tp_size
    scheduler.is_entry_rank = is_entry_rank
    scheduler.tp_group = SimpleNamespace(first_rank=4)
    scheduler.tp_cpu_group = "cpu"
    scheduler.waiting_queue = []
    scheduler.adder_classes = {}
    scheduler.thought_yield_s = 0.5
    return scheduler


def test_tp_admission_uses_one_entry_timestamp_per_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Straddling the deadline on two ranks could produce different prefill batches."""
    times = Mock(side_effect=[50.0, 50.499, 50.5])
    monkeypatch.setattr(thinker_scheduler, "time", SimpleNamespace(monotonic=times))
    stamps: list[float] = []

    def broadcast(
        is_entry_rank: bool, stamp: torch.Tensor, src: int, group: str
    ) -> None:
        assert (src, group) == (4, "cpu")
        if is_entry_rank:
            stamps.append(stamp.item())
        else:
            stamp.fill_(stamps[-1])

    sync = Mock()
    monkeypatch.setattr(thinker_scheduler.dist, "broadcast", sync)
    ranks = [
        make_scheduler(monkeypatch, tp_size=4, is_entry_rank=is_entry_rank)
        for is_entry_rank in (True, False)
    ]
    thoughts = [[request(), request()] for _ in ranks]
    for should_run in (False, False, True):
        for scheduler, requests in zip(ranks, thoughts, strict=True):
            sync.side_effect = partial(broadcast, scheduler.is_entry_rank)
            batch = scheduler.get_prefill_adder_class()()
            first = request(opens_reply=True)
            for candidate in [first, *requests]:
                assert batch.add_one_req(candidate, False, 16) == AddReqResult.CONTINUE
            assert batch.admitted == ([first, *requests] if should_run else [first])
    assert times.call_count == 3
    assert sync.call_count == 6


def test_skip_broadcast_for_single_rank_first_clause_and_disabled_yield(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sync = Mock()
    monkeypatch.setattr(thinker_scheduler.dist, "broadcast", sync)
    single = make_scheduler(monkeypatch, tp_size=1, is_entry_rank=True)
    batch = single.get_prefill_adder_class()()
    batch.add_one_req(request(), False, 16)
    assert batch.admitted == []
    multi = make_scheduler(monkeypatch, tp_size=4, is_entry_rank=False)
    batch = multi.get_prefill_adder_class()()
    first = request(opens_reply=True)
    batch.add_one_req(first, False, 16)
    assert batch.admitted == [first]
    multi.thought_yield_s = 0
    assert multi.get_prefill_adder_class() is RecordingAdder
    sync.assert_not_called()


def test_priority_is_scoped_to_one_pass_and_handles_running_preemption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler = make_scheduler(monkeypatch, tp_size=1, is_entry_rank=True)
    monkeypatch.setattr(
        thinker_scheduler, "time", SimpleNamespace(monotonic=lambda: 10.0)
    )
    adder = scheduler.get_prefill_adder_class()
    waiting = [request(), request(opens_reply=True)]
    scheduler.waiting_queue = waiting
    first = adder()
    first.running_batch.reqs.clear()
    first.add_one_req(waiting[0], False, 16)
    assert first.admitted == []
    waiting.pop()
    second = adder()
    second.add_one_req(waiting[0], False, 16)
    assert second.admitted == []
    second.running_batch.reqs.clear()
    second.add_one_req(waiting[0], False, 16)
    assert second.admitted == waiting
