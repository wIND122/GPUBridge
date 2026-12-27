"""Resident geometry on one GPU. Recompute target columns plus a one-column border."""

import struct
import time
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import wgpu

from .gpu import Device
from .voxels import VOLUME, check_width, required

SOURCE = Path(__file__).with_name("voxel.wgsl").read_text(encoding="utf-8")
KERNEL = sha256(SOURCE.encode()).hexdigest()


@dataclass
class Lighting:
    data: bytes
    service_ms: float
    gpu_ms: float | None
    active: int
    uploaded: int
    upload_ms: float


class LightingGPU(Device):
    source = SOURCE
    shader_id = KERNEL
    entries = ("seed_light", "spread", "pack_light")
    batch_size = None
    traces_targets_only = False

    def __init__(self, width, *, match="", software=False):
        self.width = check_width(width)
        super().__init__(match=match, software=software)
        dev = self.dev
        usage = wgpu.BufferUsage
        cells = width * width * VOLUME

        def buffer(size, flags):
            return dev.create_buffer(size=size, usage=flags)

        self.geometry = buffer(cells, usage.STORAGE | usage.COPY_DST)
        self.tasks = buffer((4 + 2 * width * width) * 4, usage.STORAGE | usage.COPY_DST)
        a, b = [buffer(4 * cells, usage.STORAGE) for _ in range(2)]
        self.output = buffer(cells, usage.STORAGE | usage.COPY_SRC)
        self.stage = buffer(16 + cells, usage.MAP_READ | usage.COPY_DST)
        self.writes = None
        if self.info["pass_timing"]:
            self.query = dev.create_query_set(type="timestamp", count=2)
            self.writes = {
                "query_set": self.query,
                "beginning_of_pass_write_index": 0,
                "end_of_pass_write_index": 1,
            }
            self.ticks = buffer(16, usage.QUERY_RESOLVE | usage.COPY_SRC)
        layout = dev.create_bind_group_layout(
            entries=[
                {
                    "binding": i,
                    "visibility": wgpu.ShaderStage.COMPUTE,
                    "buffer": {"type": "read-only-storage" if i < 2 else "storage"},
                }
                for i in range(5)
            ]
        )
        pipe_layout = dev.create_pipeline_layout(bind_group_layouts=[layout])
        shader = dev.create_shader_module(code=self.source)
        self.pipelines = [
            dev.create_compute_pipeline(
                layout=pipe_layout, compute={"module": shader, "entry_point": entry}
            )
            for entry in self.entries
        ]
        self.groups = [
            dev.create_bind_group(
                layout=layout,
                entries=[
                    {"binding": i, "resource": {"buffer": resource}}
                    for i, resource in enumerate(
                        (self.geometry, self.tasks, front, back, self.output)
                    )
                ],
            )
            for front, back in ((a, b), (b, a))
        ]
        self.reset()

    def reset(self):
        self.resident = {}

    def run(self, columns, targets, submitted=None):
        start = time.perf_counter()
        if (
            not targets
            or len(set(targets)) != len(targets)
            or not all(0 <= i < self.width**2 for i in targets)
        ):
            raise ValueError("invalid output columns")
        if not self.batch_size or len(targets) <= self.batch_size:
            return self._run(columns, targets, submitted)
        parts = [
            self._run(columns, targets[i : i + self.batch_size], submitted if i == 0 else None)
            for i in range(0, len(targets), self.batch_size)
        ]
        data = b"".join(p.data for p in parts)
        times = [p.gpu_ms for p in parts]
        return Lighting(
            data,
            (time.perf_counter() - start) * 1000,
            sum(times) if None not in times else None,
            len(required(self.width, targets)),
            sum(p.uploaded for p in parts),
            sum(p.upload_ms for p in parts),
        )

    def _run(self, columns, targets, submitted):
        start = time.perf_counter()
        ids = list(targets)
        selected = set(ids)
        ids.extend(i for i in required(self.width, targets) if i not in selected)
        flags = [0] * self.width**2
        queue = self.dev.queue
        uploaded = 0
        # Coalesce contiguous changed columns into one staging write.
        dirty = []
        for i in sorted(ids):
            flags[i] = 1
            if self.resident.get(i) is not columns[i]:
                dirty.append(i)
        for i in dirty:
            if len(columns[i].blocks) != VOLUME:
                raise ValueError("bad geometry length")
        pos = 0
        while pos < len(dirty):
            end = pos + 1
            while end < len(dirty) and dirty[end] == dirty[end - 1] + 1:
                end += 1
            data = b"".join(columns[i].blocks for i in dirty[pos:end])
            queue.write_buffer(self.geometry, dirty[pos] * VOLUME, data)
            uploaded += len(data)
            pos = end
        for i in dirty:
            self.resident[i] = columns[i]
        params = [self.width, len(ids), len(targets), 0, *ids, *flags]
        queue.write_buffer(self.tasks, 0, struct.pack(f"<{len(params)}I", *params))
        upload_ms = (time.perf_counter() - start) * 1000
        enc = self.dev.create_command_encoder()
        compute = enc.begin_compute_pass(timestamp_writes=self.writes)
        self.dispatch(compute, len(ids), len(targets))
        compute.end()
        if self.writes:
            enc.resolve_query_set(self.query, 0, 2, self.ticks, 0)
            enc.copy_buffer_to_buffer(self.ticks, 0, self.stage, 0, 16)
        n = len(targets) * VOLUME
        enc.copy_buffer_to_buffer(self.output, 0, self.stage, 16, n)
        queue.submit([enc.finish()])
        if submitted is not None:
            submitted.set()
        self.stage.map_sync(wgpu.MapMode.READ, 0, 16 + n)
        try:
            raw = bytes(self.stage.read_mapped(0, 16 + n))
        finally:
            self.stage.unmap()
        gpu_ms = None
        elapsed = (time.perf_counter() - start) * 1000
        if self.writes:
            begin, end = struct.unpack_from("<QQ", raw)
            if end > begin:
                gpu_ms = (end - begin) * self.period / 1e6
        if gpu_ms is not None and gpu_ms > elapsed:
            gpu_ms = None
        return Lighting(raw[16:], elapsed, gpu_ms, len(ids), uploaded, upload_ms)

    def dispatch(self, compute, active, targets):
        init, spread, pack = self.pipelines
        compute.set_pipeline(init)
        compute.set_bind_group(0, self.groups[0])
        compute.dispatch_workgroups(4, active)
        compute.set_pipeline(spread)
        for step in range(14):
            compute.set_bind_group(0, self.groups[step % 2])
            compute.dispatch_workgroups(VOLUME // 64, active)
        compute.set_pipeline(pack)
        compute.set_bind_group(0, self.groups[0])
        compute.dispatch_workgroups(VOLUME // 256, targets)
