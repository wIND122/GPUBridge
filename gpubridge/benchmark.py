"""Balanced mode ordering and exact comparisons, outside the timed interval."""

import hashlib
import platform
import statistics
import time
from dataclasses import asdict

import wgpu

from .protocol import VERSION, WIRE_BYTES
from .scene import SHADER_ID, reference

COMPARE = ("local", "remote", "both")


def summary(rows):
    table = {}
    for mode in dict.fromkeys(row["mode"] for row in rows):
        samples = [r for r in rows if r["mode"] == mode]
        times = [r["wall_ms"] for r in samples]
        median = statistics.median(times)
        table[mode] = {
            "runs": len(times),
            "median_ms": median,
            "min_ms": min(times),
            "max_ms": max(times),
            "mad_ms": statistics.median(abs(t - median) for t in times),
            "million_rays_per_s": statistics.median(r["million_rays_per_s"] for r in samples),
            "fallbacks": sum(r["fallback"] is not None for r in samples),
            "median_remote_texels": statistics.median(
                r["remote"]["texels"] if r["remote"] else 0 for r in samples
            ),
        }
        for key in (
            "transport_ms",
            "remote_roundtrip_ms",
            "service_overlap_lower_bound_ms",
            "gpu_overlap_lower_bound_ms",
        ):
            values = [r[key] for r in samples if r[key] is not None]
            table[mode][key] = statistics.median(values) if values else None
        for side in ("local", "remote"):
            for key in ("service_ms", "gpu_ms"):
                values = [r[side][key] for r in samples if r[side] and r[side][key] is not None]
                table[mode][side + "_" + key] = statistics.median(values) if values else None
    for result in table.values():
        result["speedup_vs_local"] = (
            table["local"]["median_ms"] / result["median_ms"]
            if "local" in table and not result["fallbacks"]
            else None
        )
    if all(mode in table for mode in COMPARE) and not table["both"]["fallbacks"]:
        best = min(table[key]["median_ms"] for key in ("local", "remote"))
        table["both"]["speedup_vs_best_single"] = best / table["both"]["median_ms"]
    return table


def benchmark(engine, modes, repeats, *, progress=None):
    if not 1 <= repeats <= 30:
        raise ValueError("use 1 to 30 repetitions")
    s = engine.scene
    report = {
        "scene": asdict(s),
        "protocol": VERSION,
        "bytes_per_count": WIRE_BYTES,
        "shader_sha256": SHADER_ID,
        "wgpu": wgpu.__version__,
        "python": platform.python_version(),
        "local": engine.local.info if engine.local else None,
        "remote": engine.remote.info if engine.remote else None,
        "calibration": engine.probes,
        "initial_model": asdict(engine.model) if engine.model else None,
    }
    rows, expected = [], None
    for iteration in range(repeats):
        shift = iteration % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            result = engine.bake(mode)
            if len(result.data) != s.size * 4:
                raise RuntimeError("incomplete frame")
            if mode == "both" and (not result.stats["remote"] or not result.stats["local"]):
                raise RuntimeError("combined benchmark lost a worker. Discarding comparison")
            if expected is None:
                expected = result.data
            elif expected != result.data:
                index = next(i for i, (a, b) in enumerate(zip(expected, result.data)) if a != b)
                raise RuntimeError(f"{mode} disagrees with baseline at texel {index // 4}")
            rows.append(dict(iteration=iteration + 1, **result.stats))
            if progress:
                progress(rows[-1])
    start = time.perf_counter()
    pixels = memoryview(expected).cast("I")
    if max(pixels) > s.rays:
        raise RuntimeError("impossible visibility count")
    indices = sorted(
        {
            0,
            s.size - 1,
            s.size // 2,
            *(
                int.from_bytes(hashlib.sha256(f"{s.seed}-{i}".encode()).digest()[:4], "little")
                % s.size
                for i in range(8)
            ),
        }
    )
    for index in indices:
        if pixels[index] != reference(s, index):
            raise RuntimeError(f"CPU reference mismatch at texel {index}")
    report.update(
        rows=rows,
        summary=summary(rows),
        output_sha256=hashlib.sha256(expected).hexdigest(),
        reference_indices=indices,
        reference_ms=1000 * (time.perf_counter() - start),
        full_frame_comparisons=len(rows) - 1,
    )
    return report, expected


def pgm(scene, data):
    pixels = memoryview(data).cast("I")
    return f"P5\n{scene.side} {scene.side}\n255\n".encode() + bytes(
        round(x * 255 / scene.rays) for x in pixels
    )
