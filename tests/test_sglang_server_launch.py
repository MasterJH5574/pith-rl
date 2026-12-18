"""
SGLang server startup must end, not hang, when the server cannot come up.

1. A launch_server that raises after starting a non-daemon child (SGLang's detokenizer) used to block
   in multiprocessing's exit handler before the traceback was printed. The server process now exits.
2. _wait_server_healthy gives up at its deadline while the server process is alive but never healthy.
"""

import multiprocessing
import sys
import time
import types

import pytest

engine_module = pytest.importorskip("slime.backends.sglang_utils.sglang_engine")


def _forever():
    while True:
        time.sleep(1)


def _failing_launch_server(server_args):
    multiprocessing.Process(target=_forever).start()
    raise RuntimeError("Rank 0 scheduler died during initialization (exit code: 127).")


def _server_main(parent_pid):
    fake = types.ModuleType("sglang.srt.entrypoints.http_server")
    fake.launch_server = _failing_launch_server
    sys.modules["sglang.srt.entrypoints.http_server"] = fake
    engine_module._launch_server(None, parent_pid)


def test_failed_launch_exits_with_its_children():
    import os

    import psutil

    process = multiprocessing.get_context("spawn").Process(target=_server_main, args=(os.getpid(),))
    process.start()
    process.join(60)
    try:
        assert not process.is_alive(), "server process hung after launch_server raised"
        assert process.exitcode == 1
    finally:
        if process.is_alive():
            for child in psutil.Process(process.pid).children(recursive=True):
                child.kill()
            process.kill()


def test_wait_server_healthy_times_out(monkeypatch):
    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, *args, **kwargs):
            raise engine_module.requests.ConnectionError("refused")

    monkeypatch.setattr(engine_module.requests, "Session", _Session)
    monkeypatch.setattr(engine_module.time, "sleep", lambda seconds: None)
    with pytest.raises(TimeoutError):
        engine_module._wait_server_healthy("http://h:1", "key", is_process_alive=lambda: True, timeout=0.05)
