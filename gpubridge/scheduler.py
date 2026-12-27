"""Split a bake by predicted finish time. Only coordinator threads may wait."""

import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .gpu import RAYS_PER_DISPATCH, TILE, Result
from .protocol import WIRE_BYTES, ProtocolError

LINK_FAILURES = (OSError, EOFError, TimeoutError)


@dataclass
class Model:
    # Times in milliseconds per texel, except the fixed round trip.
    local: float
    remote: float
    rtt: float
    transfer: float

    def split(self, size, force=False):
        # Balance (N - k)*local = rtt + k*(remote + transfer).
        scale = max(1e-12, self.local + self.remote + self.transfer)
        predicted = round((size * self.local - self.rtt) / scale)
        minimum = min(1024, max(1, size // 16))
        if not force and predicted < minimum:
            return 0
        return min(size - minimum, max(minimum, predicted))

    def observe(self, local, remote, roundtrip):
        def update(old, measured):
            return 0.75 * old + 0.25 * measured

        if local:
            self.local = update(self.local, local.service_ms / (len(local.data) // 4))
        if remote:
            n = len(remote.data) // 4
            self.remote = update(self.remote, remote.service_ms / n)
            extra = max(0, roundtrip - remote.service_ms - self.rtt)
            self.transfer = update(self.transfer, extra / n)


@dataclass
class Bake:
    data: bytes
    stats: dict


def detail(result: Result | None):
    if result is None:
        return None
    return {
        "texels": len(result.data) // 4,
        "service_ms": result.service_ms,
        "gpu_ms": result.gpu_ms,
        "dispatches": result.dispatches,
    }


class Engine:
    """Blocking coordinator for the CLI or a background thread. One scene per engine."""

    def __init__(self, scene, local, remote=None):
        self.scene, self.local, self.remote = scene, local, remote
        self.model = None
        self.unavailable = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-ssh")
        self.probes = {}

    def disconnect(self, exc):
        self.unavailable = type(exc).__name__
        if self.remote is not None:
            self.remote.close()
            self.remote = None

    def calibrate(self, *, allow_fallback=False):
        s = self.scene
        n = min(s.size, TILE, RAYS_PER_DISPATCH // s.rays)
        local_rate = 0
        if self.local is not None:
            self.local.run(s, 0, min(64, n))
            local_rate = statistics.median(self.local.run(s, 0, n).service_ms for _ in range(2)) / n
        if self.remote is None:
            return
        try:
            self.remote.run(s, 0, min(64, n))
            remote_rate = (
                statistics.median(self.remote.run(s, 0, n)[0].service_ms for _ in range(2)) / n
            )
            empty = [self.remote.probe() for _ in range(5)]
            full = [self.remote.probe(s.size * WIRE_BYTES) for _ in range(3)]
            self.probes = {"empty_ms": empty, "payload_ms": full, "bytes": s.size * WIRE_BYTES}
            rtt = statistics.median(empty)
            transfer = max(0, statistics.median(full) - rtt) / s.size
            self.model = Model(local_rate, remote_rate, rtt, transfer)
        except LINK_FAILURES as exc:
            self.disconnect(exc)
            if not allow_fallback or self.local is None:
                raise

    def bake(self, mode="auto"):
        if mode not in {"local", "remote", "both", "auto"}:
            raise ValueError("unexpected execution mode")
        if mode != "remote" and self.local is None:
            raise RuntimeError("local GPU required")
        s = self.scene
        count = 0
        if mode == "remote":
            if self.remote is None:
                raise ConnectionError("remote-only run requires an available worker")
            count = s.size
        elif mode in ("auto", "both") and self.remote is not None:
            if self.model is None:
                raise RuntimeError("calibrate before a distributed job")
            count = self.model.split(s.size, force=mode == "both")

        before = time.perf_counter()
        first = s.size - count
        local = remote = wall = None
        fallback = self.unavailable if mode in ("both", "auto") else None
        if count:
            pending = self.pool.submit(self.remote.run, s, first, count)
        if first:
            local = self.local.run(s, 0, first)
        if count:
            try:
                remote, wall = pending.result()
                if len(remote.data) != count * 4:
                    raise ProtocolError("wrong result length")
            except LINK_FAILURES as exc:
                self.disconnect(exc)
                if mode == "remote":
                    raise
                fallback = self.unavailable
                # Preserve finished local work. Recompute just the missing suffix.
                tail = self.local.run(s, first, count)
                gpu_ms = (
                    local.gpu_ms + tail.gpu_ms if None not in (local.gpu_ms, tail.gpu_ms) else None
                )
                local = Result(
                    local.data + tail.data,
                    local.service_ms + tail.service_ms,
                    gpu_ms,
                    local.dispatches + tail.dispatches,
                )
                remote = wall = None
        data = (local.data if local else b"") + (remote.data if remote else b"")
        elapsed = (time.perf_counter() - before) * 1000
        if self.model:
            self.model.observe(local, remote, wall)
        services = sum(r.service_ms for r in (local, remote) if r)
        gpu_times = [r.gpu_ms for r in (local, remote) if r]
        overlap = None
        if len(gpu_times) == 2 and None not in gpu_times:
            overlap = max(0, sum(gpu_times) - elapsed)
        return Bake(
            data,
            {
                "mode": mode,
                "wall_ms": elapsed,
                "local": detail(local),
                "remote": detail(remote),
                "requested_remote_texels": count,
                "fallback": fallback,
                "remote_roundtrip_ms": wall,
                "transport_ms": wall - remote.service_ms if remote else None,
                "payload_bytes": count * WIRE_BYTES if remote else 0,
                "service_overlap_lower_bound_ms": max(0, services - elapsed),
                "gpu_overlap_lower_bound_ms": overlap,
                "million_rays_per_s": s.rays * s.size / (elapsed * 1000),
            },
        )

    def close(self):
        self.pool.shutdown(wait=True)
        if self.remote is not None:
            self.remote.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def connect(scene, local, factory, *, allow_fallback=False):
    """Call on a coordinator thread. Authentication failures never downgrade SSH."""
    engine = Engine(scene, local)
    try:
        if factory:
            try:
                engine.remote = factory()
            except LINK_FAILURES as exc:
                if not allow_fallback or local is None:
                    raise
                engine.disconnect(exc)
        engine.calibrate(allow_fallback=allow_fallback)
        return engine
    except BaseException:
        engine.close()
        raise
