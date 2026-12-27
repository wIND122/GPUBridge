"""Replay coordinator. Waiting and GPU fences belong on this background path only."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from statistics import median

import wgpu

from .voxel_wire import ms
from .voxels import VOLUME, LightCache, required

DEFAULT_MODES = ("local", "remote", "both", "auto", "remote-full")
FORCED = ("split50", "split75", "bulk", "bulk-delta")
MODES = DEFAULT_MODES + FORCED + ("remote-delta",)


def imposed(mode, n, columns):
    """Fixed fraction of target columns, excluding the additional halo."""
    if n < 2 or (mode in ("bulk", "bulk-delta") and n * 2 < columns):
        return 0
    return min(n - 1, max(1, (n * (3 if mode == "split75" else 2) + 2) // 4))


@dataclass
class Cost:
    local: float
    remote: float
    rtt: float
    transfer: float
    targets_only: bool = False

    def units(self, width, ids):
        # Visibility rays touch border geometry but never solve border targets.
        return len(ids) if self.targets_only else len(required(width, ids))

    def unit_time(self, work):
        count = len(work.data) // VOLUME if self.targets_only else work.active
        return work.service_ms / count

    def choose(self, width, targets, force=False):
        """Price the extra neighbor work as well as the return path."""
        n = len(targets)
        if n < 2:
            return 0
        baseline = self.local * self.units(width, targets)
        first = 1 if self.targets_only and not force else 3
        candidates = {max(1, min(n - 1, round(n * f / 12))) for f in range(first, 10)}

        def price(k):
            local_ms = self.local * self.units(width, targets[:-k])
            remote_ms = self.rtt + self.remote * self.units(width, targets[-k:]) + k * self.transfer
            return max(local_ms, remote_ms), abs(remote_ms - local_ms), k

        cost, _, chosen = min(price(k) for k in candidates)
        return chosen if force or cost < 0.9 * baseline else 0

    def observe(self, local, reply, n):
        if local:
            self.local = 0.75 * self.local + 0.25 * self.unit_time(local)
        if reply:
            self.remote = 0.75 * self.remote + 0.25 * self.unit_time(reply.work)
            overhead = max(0, reply.stats["total_remote_ms"] - reply.work.service_ms - self.rtt)
            self.transfer = 0.75 * self.transfer + 0.25 * overhead / n


def calibrate(world, gpu, remote):
    # This prefix and its neighbors are discarded before every timed replay.
    ids = list(range(min(32, len(world.columns))))
    gpu.run(world.columns, ids)
    local = [gpu.run(world.columns, ids) for _ in range(3)]
    cost = Cost(0, 0, 0, 0, targets_only=gpu.traces_targets_only)
    cost.local = median(cost.unit_time(x) for x in local)
    if remote is None:
        return cost
    remote.run(world, ids)
    rtt = median(remote.probe() for _ in range(5))
    samples = [remote.run(world, ids, full=True) for _ in range(3)]
    cost.remote = median(cost.unit_time(x.work) for x in samples)
    extra = median(max(0, x.stats["total_remote_ms"] - x.work.service_ms - rtt) for x in samples)
    cost.rtt = rtt
    cost.transfer = extra / len(ids)
    return cost


class Atlas:
    """A device-resident packed light cache on the client, including remote-only trials."""

    def __init__(self, gpu):
        self.queue = gpu.dev.queue
        usage = wgpu.BufferUsage
        self.storage = gpu.dev.create_buffer(
            size=VOLUME * gpu.width**2, usage=usage.COPY_SRC | usage.COPY_DST | usage.STORAGE
        )

    def publish(self, cache, dirty):
        if not dirty:
            return 0.0
        start = time.perf_counter()
        i = 0
        while i < len(dirty):
            j = i + 1
            while j < len(dirty) and dirty[j] == dirty[j - 1] + 1:
                j += 1
            data = b"".join(cache.entries[k][1] for k in dirty[i:j])
            self.queue.write_buffer(self.storage, dirty[i] * VOLUME, data)
            i = j
        self.queue.submit([])
        self.queue.on_submitted_work_done_sync()
        return ms(start)

    def read(self):
        return bytes(self.queue.read_buffer(self.storage))


def details(work, ids, stale):
    if not work:
        return None
    return {
        "columns": len(ids),
        "active": work.active,
        "stale": stale,
        "geometry_gpu_bytes": work.uploaded,
        "geometry_enqueue_ms": work.upload_ms,
        "service_ms": work.service_ms,
        "gpu_ms": work.gpu_ms,
    }


class Replay:
    """One cache per linear world history. The caller owns the GPU and SSH session."""

    def __init__(self, mode, world, gpu, remote, cost, pool, atlas):
        if mode not in MODES or (remote is None and mode not in ("local", "auto")):
            raise ValueError("mode requires an available worker")
        self.world = world
        self.mode = mode
        self.gpu = gpu
        self.remote = remote
        self.pool = pool
        self.atlas = atlas
        self.cost = replace(cost)
        self.cache = LightCache()
        self.gpu.reset()
        if self.remote:
            self.remote.reset()

    def batch(self, targets, during):
        start = time.perf_counter()
        snapshot = self.world
        n = 0
        if self.mode in ("remote", "remote-full", "remote-delta"):
            n = len(targets)
        elif self.mode in FORCED:
            n = imposed(self.mode, len(targets), snapshot.width**2)
        elif self.mode in ("both", "auto") and self.remote:
            n = self.cost.choose(snapshot.width, targets, self.mode == "both")
        local_ids, remote_ids = targets[: len(targets) - n], targets[len(targets) - n :]
        local = reply = None
        lost = None
        submitted = threading.Event() if during else None
        if remote_ids:
            worker = self.pool.submit(
                self.remote.run,
                snapshot,
                remote_ids,
                submitted,
                self.mode == "remote-full",
                self.mode in ("remote-delta", "bulk-delta"),
            )
        if local_ids:
            client = self.pool.submit(
                self.gpu.run, snapshot.columns, local_ids, None if n else submitted
            )
        outstanding = None
        if during:
            # Release a second edit after the bytes enter SSH or the local GPU is submitted.
            # Do not publish any result until its dependency versions have been checked.
            watch = worker if n else client
            if not submitted.wait(timeout=3) and not watch.done():
                raise TimeoutError("submission marker did not arrive")
            self.world = snapshot.edit(during)
            outstanding = not watch.done()
        if local_ids:
            local = client.result()
        if n:
            try:
                reply = worker.result()
            except (OSError, EOFError) as exc:
                if self.mode != "auto":
                    raise
                lost = type(exc).__name__
                self.remote.close()
                self.remote = None
        local_stale = self.cache.commit(snapshot, self.world, local_ids, local.data) if local else 0
        remote_stale = (
            self.cache.commit(snapshot, self.world, remote_ids, reply.work.data) if reply else 0
        )
        self.cost.observe(local, reply, n)
        elapsed = ms(start)
        overlap = None
        if local and reply and local.gpu_ms is not None and reply.work.gpu_ms is not None:
            overlap = max(0, local.gpu_ms + reply.work.gpu_ms - elapsed)
        return {
            "local": details(local, local_ids, local_stale),
            "remote": details(reply.work, remote_ids, remote_stale) if reply else None,
            "wire": reply.stats if reply else None,
            "gpu_overlap_lower_bound_ms": overlap,
            "service_overlap_lower_bound_ms": max(
                0, local.service_ms + reply.work.service_ms - elapsed
            )
            if local and reply
            else None,
            "fallback": lost,
            "edit_while_pending": outstanding,
            "batch_ms": elapsed,
            "stale": local_stale + remote_stale,
        }

    def event(self, event):
        start = time.perf_counter()
        self.world = event.apply(self.world)
        dirty = self.cache.misses(self.world)
        batches = []
        if dirty:
            batches.append(self.batch(dirty, event.during))
            remaining = self.cache.misses(self.world)
            if remaining:
                batches.append(self.batch(remaining, ()))
                if self.cache.misses(self.world):
                    raise RuntimeError("unresolved light cache entries")
                dirty = sorted(set(dirty).union(remaining))
        publish = self.atlas.publish(self.cache, dirty)
        return {
            "name": event.name,
            "dirty": len(dirty),
            "hits": len(self.world.columns) - len(dirty),
            "wall_ms": ms(start),
            "publish_ms": publish,
            "atlas_bytes": len(dirty) * VOLUME,
            "stale": sum(b["stale"] for b in batches),
            "batches": batches,
        }


class AsyncReplay:
    """Nonblocking single-producer interface. Schedule one event at a time."""

    def __init__(self, replay):
        self.replay = replay
        self.closed = False
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chunk-coordinator")
        self.future = None

    def submit(self, event):
        if self.closed or self.future is not None:
            return False
        self.future = self.pool.submit(self.replay.event, event)
        return True

    def poll(self):
        if self.future is None or not self.future.done():
            return None
        result, self.future = self.future, None
        return result.result()

    def close(self):
        self.closed = True
        self.pool.shutdown(wait=False, cancel_futures=True)
