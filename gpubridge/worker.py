"""Ephemeral OpenSSH stdio worker. No shell, file, shader or model RPCs."""

import argparse
import sys

from .gpu import GPU
from .protocol import ProtocolError, encode, greeting, header, pack_counts, parse_request
from .scene import MAX_BYTES
from .voxels import MAX_WIDTH


def serve(gpu, source, sink):
    sink.write(encode(greeting(gpu.info)))
    sink.flush()
    for seq in range(1024):
        try:
            job = header(source)
        except EOFError:
            return
        serial = job.pop("seq", None)
        if type(serial) is not int or serial != seq:
            raise ProtocolError("out-of-order request")
        if job.get("op") == "probe":
            n = job.get("n")
            if set(job) != {"op", "n"} or type(n) is not int or not 0 <= n <= MAX_BYTES:
                raise ProtocolError("invalid probe")
            data, meta = bytes(n), {}
        else:
            result = gpu.run(*parse_request(job))
            data = pack_counts(result.data)
            meta = {
                "service_ms": result.service_ms,
                "gpu_ms": result.gpu_ms,
                "dispatches": result.dispatches,
            }
        sink.write(encode(dict(seq=seq, n=len(data), **meta)))
        sink.write(data)
        sink.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default="")
    parser.add_argument("--software", action="store_true", help="permit software Vulkan for tests")
    parser.add_argument("--chunks", type=int, choices=range(1, MAX_WIDTH + 1), metavar="WIDTH")
    parser.add_argument("--visibility", action="store_true")
    args = parser.parse_args()
    try:
        if args.chunks:
            from .voxel_gpu import LightingGPU
            from .voxel_wire import serve_chunks

            if args.visibility:
                from .visibility import VisibilityGPU

                device = VisibilityGPU
            else:
                device = LightingGPU
            gpu = device(args.chunks, match=args.match, software=args.software)
            serve_chunks(gpu, sys.stdin.buffer, sys.stdout.buffer)
        else:
            serve(
                GPU(match=args.match, software=args.software), sys.stdin.buffer, sys.stdout.buffer
            )
    except (ValueError, OSError) as exc:
        print(f"worker stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
