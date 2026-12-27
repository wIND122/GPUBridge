"""Run a synthetic chunk-lighting trace without game files or a game server."""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median

import wgpu

from . import visibility
from .remote import command
from .replay import DEFAULT_MODES, FORCED, MODES, Atlas, Replay, calibrate
from .voxel_gpu import LightingGPU
from .voxel_wire import VERSION, ChunkRemote, ms
from .voxels import HEIGHT, MAX_WIDTH, SIDE, VOLUME, oracle, terrain, trace


def totals(events):
    batches = [b for e in events for b in e["batches"]]
    wire = [b["wire"] for b in batches if b["wire"]]
    summary = {
        "wall_ms": sum(e["wall_ms"] for e in events),
        "publish_ms": sum(e["publish_ms"] for e in events),
        "events_over_50ms": sum(e["wall_ms"] > 50 for e in events),
        "dirty": sum(e["dirty"] for e in events),
        "hits": sum(e["hits"] for e in events),
        "stale": sum(e["stale"] for e in events),
        "pending_edits": sum(b["edit_while_pending"] is True for b in batches),
        "remote_calls": len(wire),
        "service_overlap_count": sum(
            (b.get("service_overlap_lower_bound_ms") or 0) > 0 for b in batches
        ),
        "fallbacks": sum(b["fallback"] is not None for b in batches),
        "overlap_count": sum((b["gpu_overlap_lower_bound_ms"] or 0) > 0 for b in batches),
    }
    # Count useful outputs only. Exclude stale copies, halo work and cache hits.
    summary["useful_mvoxels_s"] = summary["dirty"] * VOLUME / (1000 * summary["wall_ms"])
    for k in (
        "geometry_bytes",
        "geometry_raw_bytes",
        "light_bytes",
        "light_raw_bytes",
        "request_bytes",
        "response_bytes",
        "transport_ms",
        "worker_cpu_ms",
        "block_edits",
        "full_columns",
        "pack_ms",
        "unpack_ms",
    ):
        summary[k] = sum(w[k] for w in wire)
    for name in ("local", "remote"):
        work = [b[name] for b in batches if b[name]]
        for k in ("columns", "active", "stale", "service_ms", "geometry_gpu_bytes"):
            summary[name + "_" + k] = sum(r[k] for r in work)
        times = [r["gpu_ms"] for r in work]
        summary[name + "_gpu_ms"] = sum(times) if times and None not in times else None
    return summary


def summarize(rows):
    results = {}
    for mode in dict.fromkeys(r["mode"] for r in rows):
        samples = [row for row in rows if row["mode"] == mode]
        aggregated = {}
        for key in samples[0]["totals"]:
            values = [r["totals"][key] for r in samples]
            aggregated[key] = median(values) if None not in values else None
        values = [r["totals"]["wall_ms"] for r in samples]
        aggregated["min_ms"] = min(values)
        aggregated["max_ms"] = max(values)
        aggregated["mad_ms"] = median(abs(t - median(values)) for t in values)
        aggregated["events_ms"] = {
            event["name"]: median(r["events"][i]["wall_ms"] for r in samples)
            for i, event in enumerate(samples[0]["events"])
        }
        results[mode] = aggregated
    if "local" in results:
        local = {r["round"]: r["totals"]["wall_ms"] for r in rows if r["mode"] == "local"}
        for mode, summary in results.items():
            summary["speedup_vs_local"] = results["local"]["wall_ms"] / summary["wall_ms"]
            summary["paired_wins"] = sum(
                r["totals"]["wall_ms"] < local[r["round"]] for r in rows if r["mode"] == mode
            )
    return results


def benchmark(width, seed, repeats, modes, local, remote=None, progress=None):
    if not 1 <= repeats <= 12 or len(set(modes)) != len(modes) or not modes:
        raise ValueError("use distinct modes and 1 to 12 replays")
    if set(modes) - set(MODES) or not 4 <= width <= MAX_WIDTH:
        raise ValueError("unknown mode or invalid width")
    start = time.perf_counter()
    world = terrain(width, seed)
    events = trace(world, seed)
    sky = isinstance(local, visibility.VisibilityGPU)
    expected = visibility.oracle(world, events, local, seed) if sky else oracle(world, events)
    cpu_ms = ms(start)
    start = time.perf_counter()
    atlas = Atlas(local)
    cost = calibrate(world, local, remote)
    cal_ms = ms(start)
    rows = []
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="chunk-gpu") as pool:
        for index in range(repeats):
            offset = index % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                engine = Replay(mode, world, local, remote, cost, pool, atlas)
                records = []
                for event in events:
                    record = engine.event(event)
                    # Verify both the cache and resident client atlas outside the timer.
                    host = engine.cache.frame(engine.world)
                    if sha256(host).hexdigest() != expected[event.name] or atlas.read() != host:
                        raise RuntimeError(
                            f"{mode}/{event.name} disagrees with reference or device atlas"
                        )
                    if event.during and not record["stale"]:
                        raise RuntimeError("edit race did not invalidate any columns")
                    if event.name in ("unchanged", "settled") and record["batches"]:
                        raise RuntimeError("cache-hit event unexpectedly issued work")
                    records.append(record)
                summary = totals(records)
                if summary["fallbacks"]:
                    raise RuntimeError("worker lost during comparison, discarding timing")
                if mode in ("both", *FORCED) and not (
                    summary["remote_columns"] and summary["local_columns"]
                ):
                    raise RuntimeError("comparison did not use both GPUs")
                row = {"round": index + 1, "mode": mode, "totals": summary, "events": records}
                rows.append(row)
                if progress:
                    progress(row)
    return {
        "protocol": VERSION,
        "shader": local.shader_id,
        "workload": "visibility" if sky else "propagation",
        "reference": "dense client GPU and scalar CPU samples" if sky else "full CPU",
        "scalar_probes": visibility.probes(width, seed) if sky else None,
        "wgpu": wgpu.__version__,
        "width": width,
        "shape": [width * SIDE, HEIGHT, width * SIDE],
        "voxels": width**2 * VOLUME,
        "seed": seed,
        "repeats": repeats,
        "modes": modes,
        "local": local.info,
        "remote": remote.info if remote else None,
        "reference_ms": cpu_ms,
        "calibration_ms": cal_ms,
        "cost": asdict(cost),
        "oracle_sha256": expected,
        "verified_frames": len(rows) * len(events),
        "summary": summarize(rows),
        "rows": rows,
    }


def progress(row):
    t = row["totals"]
    print(
        f"{row['round']:2} {row['mode']:12} {t['wall_ms']:8.2f} ms  "
        f"{t['local_columns']} local + {t['remote_columns']} remote  "
        f"{t['geometry_bytes']} B up, {t['light_bytes']} B down  {t['stale']} stale",
        flush=True,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=8, help="columns per edge, from 4 to 24")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--modes", nargs="+", choices=MODES)
    parser.add_argument(
        "--visibility", action="store_true", help="cast 255 sky rays per non-opaque voxel"
    )
    parser.add_argument("--host", help="verified OpenSSH alias")
    parser.add_argument("--directory", default="GPUBridge")
    parser.add_argument("--match", default="")
    parser.add_argument("--remote-match", default="")
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    modes = args.modes or (list(DEFAULT_MODES) if args.host else ["local"])
    if not args.host and set(modes) - {"local", "auto"}:
        parser.error("distributed modes require --host")
    if (
        not 4 <= args.width <= MAX_WIDTH
        or not 1 <= args.repeats <= 12
        or not 0 <= args.seed <= 0xFFFFFFFF
    ):
        parser.error("invalid size, seed or repeat count")
    start = time.perf_counter()
    device = visibility.VisibilityGPU if args.visibility else LightingGPU
    gpu = device(args.width, match=args.match)
    remote = None
    if args.host and modes != ["local"]:
        ssh = command(
            args.host,
            args.directory,
            args.remote_match,
            chunks=args.width,
            visibility=args.visibility,
        )
        remote = ChunkRemote(ssh, args.width, args.timeout, shader_id=gpu.shader_id)
    try:
        setup = ms(start)
        print("local", gpu.info, "remote", remote.info if remote else None, flush=True)
        report = benchmark(args.width, args.seed, args.repeats, modes, gpu, remote, progress)
        report["setup_ms"] = setup
    finally:
        if remote:
            remote.close()
    print("Verified GPU atlas snapshots", report["verified_frames"], "against", report["reference"])
    for mode, row in report["summary"].items():
        ratio = row.get("speedup_vs_local")
        suffix = f" {ratio:.3f}x vs local" if ratio else ""
        if mode == "auto" and not any(
            r["totals"]["remote_calls"] for r in report["rows"] if r["mode"] == "auto"
        ):
            suffix = " (all work stayed local)"
        print(f"{mode:12} median replay {row['wall_ms']:.2f} ms{suffix}")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, EOFError, ValueError, RuntimeError) as exc:
        sys.exit(f"GPUBridge chunks: {exc}")
