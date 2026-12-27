"""Command line entry points for the GPUBridge lab."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from .benchmark import COMPARE, benchmark, pgm
from .gpu import GPU, adapters, describe
from .remote import Remote, command
from .scene import Scene
from .scheduler import connect


def progress(row):
    counts = [row[k]["texels"] if row[k] else 0 for k in ("local", "remote")]
    suffix = f" fallback={row['fallback']}" if row["fallback"] else ""
    print(
        f"{row['iteration']:2} {row['mode']:6} {row['wall_ms']:9.2f} ms  "
        f"{counts[0]} local + {counts[1]} remote{suffix}",
        flush=True,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    discover = sub.add_parser("discover", help="list eligible adapters")
    discover.add_argument("--software", action="store_true", help="include CPU Vulkan for CI")
    b = sub.add_parser("bench", help="run a calibrated, bounded lighting comparison")
    b.add_argument("--mode", choices=(*COMPARE, "auto", "compare"))
    b.add_argument("--host", help="SSH host alias with an already verified host key")
    b.add_argument("--directory", default="GPUBridge", help="worker directory containing .venv")
    b.add_argument("--match", default="", help="local device name substring")
    b.add_argument("--remote-match", default="", help="worker device name substring")
    b.add_argument("--timeout", type=float, default=10, help="per-request deadline in seconds")
    b.add_argument("--side", type=int, default=128)
    b.add_argument("--rays", type=int, default=1024)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--json", type=Path, help="write private JSON measurements")
    b.add_argument("--image", type=Path, help="write the validated light map as binary PGM")
    args = p.parse_args(argv)
    if args.action == "discover":
        devices = [describe(a) for a in adapters(args.software)]
        print(json.dumps(devices, indent=2))
        return 0 if devices else 1

    mode = args.mode or ("compare" if args.host else "local")
    if mode in ("remote", "both", "compare") and not args.host:
        p.error("this mode requires --host")
    if not 1 <= args.repeats <= 30:
        p.error("--repeats must be between 1 and 30")
    scene = Scene(args.side, args.rays, args.seed)
    modes = COMPARE if mode == "compare" else (mode,)
    start = time.perf_counter()
    local = None if mode == "remote" else GPU(match=args.match)
    factory = None
    if args.host and mode != "local":
        ssh = command(args.host, args.directory, args.remote_match)

        def factory():
            return Remote(ssh, args.timeout)

    with connect(scene, local, factory, allow_fallback=mode == "auto") as engine:
        setup = (time.perf_counter() - start) * 1000
        print("local", local.info if local else None)
        print("remote", engine.remote.info if engine.remote else None)
        if engine.probes:
            print(f"median empty RTT {statistics.median(engine.probes['empty_ms']):.2f} ms")
        report, data = benchmark(engine, modes, args.repeats, progress=progress)
    report["setup_ms"] = setup
    for key, row in report["summary"].items():
        speed = row["speedup_vs_local"]
        ratio = f"  {speed:.3f}x vs local" if speed else ""
        print(
            f"{key:6} median {row['median_ms']:.2f} ms  "
            f"{row['million_rays_per_s']:.1f} Mray/s{ratio}"
        )
    print("verified", report["output_sha256"])
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.image:
        args.image.write_bytes(pgm(scene, data))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, EOFError, ValueError, RuntimeError) as exc:
        sys.exit(f"GPUBridge: {exc}")
