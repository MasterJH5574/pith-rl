"""
GenerateState is a process-wide singleton, but asyncio primitives bind to one event loop.

The fully-async rollout worker generates on an event loop in its own thread while evaluation
(slime.rollout.sglang_rollout.generate_rollout) runs on the global async loop, both through the
same GenerateState. With one shared semaphore, the first loop to wait on a full semaphore binds it,
and the next wait of the other loop raises "is bound to a different event loop". Each loop now gets its
own semaphore and pacer.
"""

import asyncio
import sys
import threading
import types

import pytest

try:
    import sglang_router  # noqa: F401
except ImportError:
    _router_stub = types.ModuleType("sglang_router")
    _router_stub.__version__ = "0.2.3"
    sys.modules["sglang_router"] = _router_stub

sglang_rollout = pytest.importorskip("slime.rollout.sglang_rollout")


def _state(concurrency):
    state = object.__new__(sglang_rollout.GenerateState)
    state.concurrency = concurrency
    state._loop_primitives = {}
    return state


async def _contend(state, tasks, peak):
    active = 0

    async def one():
        nonlocal active
        async with state.semaphore:
            await state.generation_pacer.wait()
            active += 1
            peak.append(active)
            await asyncio.sleep(0.01)
            active -= 1

    await asyncio.gather(*(one() for _ in range(tasks)))


def test_two_event_loops_share_one_generate_state():
    """
    Both loops wait on a full semaphore, and each stays within its own limit.
    """
    state = _state(concurrency=2)
    errors, peaks = [], {0: [], 1: []}

    def run(index):
        try:
            asyncio.run(_contend(state, tasks=16, peak=peaks[index]))
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert not errors, errors
    assert all(len(p) == 16 and max(p) == 2 for p in peaks.values())
    assert len(state._loop_primitives) == 2


def test_one_loop_reuses_its_primitives():
    state = _state(concurrency=3)

    async def get():
        return state.semaphore, state.generation_pacer, state.semaphore

    first, pacer, again = asyncio.run(get())
    assert first is again and isinstance(pacer, sglang_rollout.AsyncPacer)


def test_http_client_per_event_loop(monkeypatch):
    """
    httpx pools bind asyncio primitives to one loop, so each loop gets its own client.
    """
    from slime.utils import http_utils

    sentinel = object()
    monkeypatch.setattr(http_utils, "_http_client", sentinel)
    monkeypatch.setattr(http_utils, "_loop_clients", {})
    monkeypatch.setattr(http_utils, "_new_client", lambda concurrency: object())
    results = {}

    def run(index):
        async def get():
            return http_utils._client(), http_utils._client()

        results[index] = asyncio.run(get())

    for index in range(2):
        thread = threading.Thread(target=run, args=(index,))
        thread.start()
        thread.join(timeout=30)

    (a, a_again), (b, b_again) = results[0], results[1]
    assert a is sentinel and a_again is a
    assert b is not sentinel and b_again is b
