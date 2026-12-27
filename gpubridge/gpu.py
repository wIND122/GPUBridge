"""A single-owner wgpu device with fixed-size, reusable dispatch resources."""

import struct
import sys
import time
from dataclasses import dataclass

import wgpu

from .scene import SHADER, Scene

TILE = 8192
RAYS_PER_DISPATCH = 16 * 1024 * 1024


@dataclass
class Result:
    data: bytes
    service_ms: float
    gpu_ms: float | None
    dispatches: int


def adapters(software=False):
    for adapter in wgpu.gpu.enumerate_adapters_sync():
        info = adapter.info
        if info["backend_type"] not in ("Vulkan", "Metal"):
            continue
        if info["adapter_type"] not in ("DiscreteGPU", "IntegratedGPU") and not (
            software and info["adapter_type"] == "CPU"
        ):
            continue
        limits = adapter.limits
        if (
            limits["max-compute-invocations-per-workgroup"] >= 64
            and limits["max-compute-workgroups-per-dimension"] >= TILE
            and limits["max-storage-buffer-binding-size"] >= TILE * 4
        ):
            yield adapter


def describe(adapter):
    info = adapter.info
    return {
        "device": info["device"],
        "backend": info["backend_type"],
        "kind": info["adapter_type"],
        "timestamps": "timestamp-query" in adapter.features,
        "max_workgroup": adapter.limits["max-compute-invocations-per-workgroup"],
        "max_storage": adapter.limits["max-storage-buffer-binding-size"],
    }


class Device:
    def __init__(self, *, match="", software=False):
        if sys.byteorder != "little":
            raise RuntimeError("only little-endian hosts are supported")
        choices = [a for a in adapters(software) if match.casefold() in a.info["device"].casefold()]
        if not choices:
            raise RuntimeError("no matching Metal/Vulkan GPU. Check drivers and device access")
        rank = {"DiscreteGPU": 2, "IntegratedGPU": 1, "CPU": 0}
        adapter = max(choices, key=lambda a: rank[a.info["adapter_type"]])
        self.info = describe(adapter)
        features = ["timestamp-query"] if self.info["timestamps"] else []
        self.dev = dev = adapter.request_device_sync(required_features=features)
        self.period = None
        if features:
            # wgpu-py 0.33 exposes the timestamp period through its bundled native ABI.
            try:
                from wgpu.backends.wgpu_native import _ffi

                period = _ffi.lib.wgpuQueueGetTimestampPeriod(dev.queue._internal)
                if period > 0:
                    self.period = period
            except (ImportError, AttributeError):
                pass
        self.info["period_ns"] = self.period
        # Some Metal intervals exceeded the full submission and readback wall
        # time. Report capability separately from usable measurement data.
        self.info["pass_timing"] = bool(self.period and self.info["backend"] != "Metal")


class GPU(Device):
    def __init__(self, *, match="", software=False):
        super().__init__(match=match, software=software)
        dev = self.dev
        shader = dev.create_shader_module(code=SHADER)
        self.pipeline = dev.create_compute_pipeline(
            layout="auto", compute={"module": shader, "entry_point": "main"}
        )
        usage = wgpu.BufferUsage
        self.params = dev.create_buffer(size=16, usage=usage.UNIFORM | usage.COPY_DST)
        self.output = dev.create_buffer(size=TILE * 4, usage=usage.STORAGE | usage.COPY_SRC)
        self.bind = dev.create_bind_group(
            layout=self.pipeline.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self.params}},
                {"binding": 1, "resource": {"buffer": self.output}},
            ],
        )
        self.writes = None
        if self.info["pass_timing"]:
            self.query = dev.create_query_set(type="timestamp", count=2)
            self.writes = {
                "query_set": self.query,
                "beginning_of_pass_write_index": 0,
                "end_of_pass_write_index": 1,
            }
            self.ticks = dev.create_buffer(size=16, usage=usage.QUERY_RESOLVE | usage.COPY_SRC)
        self.readback = dev.create_buffer(size=TILE * 4 + 16, usage=usage.COPY_DST | usage.MAP_READ)

    def dispatch(self, scene, start, count):
        dev = self.dev
        dev.queue.write_buffer(
            self.params, 0, struct.pack("<4I", start, scene.side, scene.rays, scene.seed)
        )
        encoder = dev.create_command_encoder()
        compute = encoder.begin_compute_pass(timestamp_writes=self.writes)
        compute.set_pipeline(self.pipeline)
        compute.set_bind_group(0, self.bind)
        compute.dispatch_workgroups(count)
        compute.end()
        if self.writes:
            encoder.resolve_query_set(self.query, 0, 2, self.ticks, 0)
            encoder.copy_buffer_to_buffer(self.ticks, 0, self.readback, 0, 16)
        encoder.copy_buffer_to_buffer(self.output, 0, self.readback, 16, count * 4)
        dev.queue.submit([encoder.finish()])
        self.readback.map_sync(wgpu.MapMode.READ, 0, 16 + count * 4)
        try:
            raw = bytes(self.readback.read_mapped(0, 16 + count * 4))
        finally:
            self.readback.unmap()
        elapsed = None
        if self.writes:
            begin, end = struct.unpack_from("<QQ", raw)
            if end > begin:
                elapsed = (end - begin) * self.period / 1e6
        return raw[16:], elapsed

    def run(self, scene: Scene, start: int, count: int) -> Result:
        scene.check(start, count)
        before = time.perf_counter()
        block = min(TILE, RAYS_PER_DISPATCH // scene.rays)
        parts, times = [], []
        for offset in range(0, count, block):
            data, elapsed = self.dispatch(scene, start + offset, min(block, count - offset))
            parts.append(data)
            times.append(elapsed)
        data = b"".join(parts)
        ms = (time.perf_counter() - before) * 1000
        gpu_ms = sum(times) if None not in times else None
        if gpu_ms is not None and gpu_ms > ms:
            gpu_ms = None
        return Result(data, ms, gpu_ms, len(parts))
