"""Process-based parallelism: one :class:`~pym64.Emulator` per worker process.

The Mupen64Plus core is a per-process singleton, so parallel emulation means
several processes. The efficient pattern is to ship *whole tasks* (a
picklable function that receives the worker's emulator) rather than making
many small remote calls::

    def evaluate(emu, state, candidates):
        out = []
        for c in candidates:
            emu.load_state(state)
            emu.set_input(c)
            emu.advance_poll()
            out.append(emu.rdram.hash())
        return out

    with EmulatorPool(8, rom) as pool:
        results = pool.map(evaluate, [(state, chunk) for chunk in chunks])

Functions must be importable by the workers (module-level, not lambdas),
because workers use the ``spawn`` start method.
"""
from __future__ import annotations

import multiprocessing as mp
import queue
import threading
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Iterable, Optional, Sequence


class RemoteError(RuntimeError):
    """An exception raised inside a worker; the message carries the remote traceback."""


def _worker_main(conn, rom, emu_kwargs, init):
    import logging

    from .emulator import Emulator

    logging.basicConfig(level=logging.WARNING)
    emu = None
    try:
        emu = Emulator(rom, **(emu_kwargs or {}))
        if init is not None:
            init(emu)
        conn.send(("ok", None))
    except BaseException:
        conn.send(("err", traceback.format_exc()))
        return
    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break
            kind = msg[0]
            if kind == "close":
                break
            try:
                if kind == "call":
                    _, name, args, kwargs = msg
                    res = getattr(emu, name)(*args, **kwargs)
                elif kind == "run":
                    _, fn, args, kwargs = msg
                    res = fn(emu, *args, **kwargs)
                elif kind == "getattr":
                    res = getattr(emu, msg[1])
                else:
                    raise ValueError(f"unknown message {kind!r}")
                conn.send(("ok", res))
            except BaseException:
                conn.send(("err", traceback.format_exc()))
    finally:
        if emu is not None:
            emu.close()
        conn.close()


class EmulatorProcess:
    """An :class:`~pym64.Emulator` living in a child process.

    ``proc.call("advance_poll", 3)`` / ``proc.advance_poll(3)`` proxy method
    calls; ``proc.run(fn, *args)`` runs ``fn(emu, *args)`` remotely. Results and
    arguments are pickled (a :class:`~pym64.SaveState` is ~17 MB raw; use
    ``SaveState.to_bytes(compress=1)`` if you move many of them).
    """

    def __init__(self, rom, *, init: Optional[Callable] = None, start_timeout: float = 120.0,
                 **emu_kwargs):
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker_main, args=(child, str(rom), emu_kwargs, init),
                                 daemon=True)
        self._proc.start()
        child.close()
        self._lock = threading.Lock()
        if not self._conn.poll(start_timeout):
            self._proc.kill()
            raise RemoteError("worker did not start in time")
        status, payload = self._conn.recv()
        if status != "ok":
            self._proc.join(5)
            raise RemoteError(payload)

    def _request(self, msg) -> Any:
        with self._lock:
            self._conn.send(msg)
            status, payload = self._conn.recv()
        if status != "ok":
            raise RemoteError(payload)
        return payload

    def call(self, name: str, *args, **kwargs) -> Any:
        return self._request(("call", name, args, kwargs))

    def run(self, fn: Callable, *args, **kwargs) -> Any:
        return self._request(("run", fn, args, kwargs))

    def get(self, attr: str) -> Any:
        return self._request(("getattr", attr))

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: self.call(name, *a, **k)

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid

    def close(self, timeout: float = 30.0) -> None:
        if self._proc.is_alive():
            try:
                with self._lock:
                    self._conn.send(("close",))
            except (BrokenPipeError, OSError):
                pass
            self._proc.join(timeout)
            if self._proc.is_alive():
                self._proc.kill()
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class EmulatorPool:
    """``n`` :class:`EmulatorProcess` workers with a simple task API.

    * ``pool.submit(fn, *args)`` -> ``Future`` (runs ``fn(emu, *args)`` on the next free worker)
    * ``pool.submit_to(i, fn, *args)`` -> ``Future`` pinned to worker ``i`` (node affinity:
      a worker keeps its own savestates between tasks, e.g. in a module-level dict)
    * ``pool.map(fn, arg_tuples)`` -> list of results, in order
    * ``pool.broadcast(fn, *args)`` -> one result per worker
    """

    def __init__(self, n: int, rom, *, init: Optional[Callable] = None, **emu_kwargs):
        self.workers: list[EmulatorProcess] = []
        try:
            # start in parallel: core start-up is ~0.3-1 s each
            with ThreadPoolExecutor(n) as ex:
                futs = [ex.submit(EmulatorProcess, rom, init=init, **emu_kwargs) for _ in range(n)]
                for f in futs:
                    self.workers.append(f.result())
        except BaseException:
            self.close()
            raise
        self._free: "queue.Queue[int]" = queue.Queue()
        for i in range(n):
            self._free.put(i)
        self._ex = ThreadPoolExecutor(max_workers=2 * n)

    def __len__(self) -> int:
        return len(self.workers)

    def _run_any(self, fn, args, kwargs):
        i = self._free.get()
        try:
            return self.workers[i].run(fn, *args, **kwargs)
        finally:
            self._free.put(i)

    def submit(self, fn: Callable, *args, **kwargs) -> Future:
        return self._ex.submit(self._run_any, fn, args, kwargs)

    def submit_to(self, worker: int, fn: Callable, *args, **kwargs) -> Future:
        return self._ex.submit(self.workers[worker].run, fn, *args, **kwargs)

    def map(self, fn: Callable, arg_tuples: Iterable[Sequence]) -> list:
        futs = [self.submit(fn, *(a if isinstance(a, tuple) else (a,))) for a in arg_tuples]
        return [f.result() for f in futs]

    def broadcast(self, fn: Callable, *args, **kwargs) -> list:
        futs = [self.submit_to(i, fn, *args, **kwargs) for i in range(len(self.workers))]
        return [f.result() for f in futs]

    def close(self) -> None:
        ex = getattr(self, "_ex", None)
        if ex is not None:
            ex.shutdown(wait=True)
        for w in self.workers:
            w.close()
        self.workers = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
