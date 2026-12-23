# SPDX-License-Identifier: Apache-2.0
"""The thinker's scheduler when one weight answers the turn question, speaks and thinks (Sophon-Realtime v2).

When the user stops speaking, three requests reach the thinker together: the turn question, the speaker's first clause and the thought. Admitted at once they share one long prefill, and the turn question that decides when the reply may speak waits for the whole of it. With thought_yield_s > 0 the waiting requests are admitted in that order, and the thought's prefill waits, at most thought_yield_s, while a turn question or the reply's first clause is waiting or running; so the reply speaks first and the thought follows. Later clauses do not hold the thought back.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from itertools import chain, islice

import torch
import torch.distributed as dist
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from typing_extensions import Unpack

from sglang_omni.scheduling.omni_scheduler import OmniScheduler, OmniSchedulerArguments

TURN_QUESTION, SPEAKER, THOUGHT = 0, 1, 2


def request_rank(request: object) -> int:
    """TURN_QUESTION, SPEAKER (the first clause of a reply) or THOUGHT (every other request, later clauses included)."""
    data = getattr(request, "omni_data", None)
    if data is None:
        return THOUGHT
    elif getattr(data, "is_turn_question", False):
        return TURN_QUESTION
    elif getattr(data, "opens_reply", False):
        return SPEAKER
    else:
        return THOUGHT


def thought_waits(
    request: object,
    others: Iterable[object],
    yield_s: float,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """The thought's prefill waits while a turn question or a reply's first clause is among others, for at most yield_s after it was first offered."""
    if yield_s <= 0 or request_rank(request) != THOUGHT:
        return False
    else:
        pass
    now = clock()
    first_offered = getattr(request, "sophon_first_offered", None)
    if first_offered is None:
        request.sophon_first_offered = first_offered = now
    else:
        pass
    if now - first_offered >= yield_s:
        return False
    else:
        return any(request_rank(other) < THOUGHT for other in others)


class SophonThinkerScheduler(OmniScheduler):
    """OmniScheduler with the thinker's admission order (see the module docstring)."""

    def __init__(
        self,
        *args: object,
        thought_yield_s: float = 0.0,
        **kwargs: Unpack[OmniSchedulerArguments],
    ) -> None:
        super().__init__(*args, **kwargs)
        self.thought_yield_s = thought_yield_s
        self.adder_classes: dict[type[PrefillAdder], type[PrefillAdder]] = {}

    def get_new_batch_prefill(self, running_batch):
        if self.thought_yield_s > 0 and len(self.waiting_queue) > 1:
            # A stable sort: arrival order within each rank. The first-come policy of a cache-less thinker keeps this order.
            queue = self.waiting_queue
            queue.reorder(
                sorted(queue.items(), key=lambda item: request_rank(queue.req_of(item)))
            )
        else:
            pass
        return super().get_new_batch_prefill(running_batch)

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        base = super().get_prefill_adder_class()
        if self.thought_yield_s <= 0:
            return base
        elif base not in self.adder_classes:
            scheduler = self
            stamp = (
                torch.empty((), dtype=torch.float64, device="cpu")
                if self.tp_size > 1
                else None
            )

            class ThoughtYieldingAdder(base):
                # note (NEMOyota): Separate clocks can put TP ranks on opposite sides of the yield deadline.
                offered_at_s: float | None = None
                waiting_priority: tuple[Req, ...] | None = None

                def admission_time_s(self) -> float:
                    if stamp is None:
                        return time.monotonic()
                    elif self.offered_at_s is None:
                        if scheduler.is_entry_rank:
                            stamp.fill_(time.monotonic())
                        else:
                            pass
                        dist.broadcast(
                            stamp,
                            src=scheduler.tp_group.first_rank,
                            group=scheduler.tp_cpu_group,
                        )
                        self.offered_at_s = stamp.item()
                    else:
                        pass
                    return self.offered_at_s

                def add_one_req(
                    self,
                    req: Req,
                    has_chunked_req: bool,
                    truncation_align_size: int | None,
                ) -> AddReqResult:
                    if request_rank(req) == THOUGHT:
                        # note (NEMOyota): The waiting queue stays fixed during a pass, but preemption can shrink the running batch.
                        if self.waiting_priority is None:
                            priority = (
                                other
                                for other in scheduler.waiting_queue
                                if request_rank(other) < THOUGHT
                            )
                            self.waiting_priority = tuple(islice(priority, 1))
                        else:
                            pass
                        running = (
                            self.running_batch.reqs
                            if self.running_batch is not None
                            else ()
                        )
                        if thought_waits(
                            req,
                            chain(self.waiting_priority, running),
                            scheduler.thought_yield_s,
                            self.admission_time_s,
                        ):
                            return AddReqResult.CONTINUE
                        else:
                            pass
                    else:
                        pass
                    return super().add_one_req(
                        req, has_chunked_req, truncation_align_size
                    )

            self.adder_classes[base] = ThoughtYieldingAdder
        else:
            pass
        return self.adder_classes[base]
