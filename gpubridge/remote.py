"""A single in-order request stream on a dedicated OpenSSH subprocess."""

import math
import re
import shlex
import subprocess
import threading
import time
from contextlib import contextmanager

from .gpu import Result
from .protocol import (
    VERSION,
    WIRE_BYTES,
    ProtocolError,
    encode,
    header,
    payload,
    request,
    unpack_counts,
)
from .scene import SHADER_ID


def command(host, directory, match="", *, chunks=None, visibility=False):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,252}", host):
        raise ValueError("use a preconfigured SSH host alias")
    if not re.fullmatch(r"/?[a-zA-Z0-9_.][a-zA-Z0-9_./-]{0,255}", directory):
        raise ValueError("worker path must be absolute or relative to the login directory")
    if ".." in directory.split("/") or not re.fullmatch(r"[a-zA-Z0-9_ .()-]{0,100}", match):
        raise ValueError("invalid worker directory or adapter name")
    start = (
        f'cd {shlex.quote(directory)} && exec env XDG_CACHE_HOME="$PWD/.cache" '
        "OPENBLAS_NUM_THREADS=1 .venv/bin/python -m gpubridge.worker"
    )
    if chunks is not None:
        from .voxels import check_width

        start += f" --chunks {check_width(chunks)}"
        if visibility:
            start += " --visibility"
    if match:
        start += " --match " + shlex.quote(match)
    return [
        "ssh",
        "-T",
        "-a",
        "-x",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oConnectTimeout=8",
        "-oClearAllForwardings=yes",
        "-oCompression=no",
        "-oControlPath=none",
        "-oServerAliveInterval=5",
        "-oServerAliveCountMax=2",
        host,
        start,
    ]


def metric(value):
    if type(value) not in (int, float) or not 0 <= value <= 3600000 or not math.isfinite(value):
        raise ProtocolError("invalid timing")
    return value


class Remote:
    version, shader_id = VERSION, SHADER_ID

    def __init__(self, argv, timeout=10.0, *, software=False):
        if not 0.05 <= timeout <= 120:
            raise ValueError("timeout must be between 0.05 and 120 seconds")
        self.timeout = timeout
        self.seq = 0
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            with self.deadline(max(15, timeout)):
                hello = header(self.process.stdout)
            self.hello = hello
            self.info = hello.get("adapter")
            if hello.get("v") != self.version or hello.get("shader") != self.shader_id:
                raise ProtocolError("worker protocol or shader mismatch")
            kinds = (
                ("IntegratedGPU", "DiscreteGPU", "CPU")
                if software
                else ("IntegratedGPU", "DiscreteGPU")
            )
            if (
                not isinstance(self.info, dict)
                or self.info.get("kind") not in kinds
                or (self.info.get("backend") not in ("Metal", "Vulkan"))
            ):
                raise ProtocolError("worker did not select a supported device")
        except BaseException:
            self.close()
            raise

    @contextmanager
    def deadline(self, seconds):
        # A subprocess pipe can stall on either read or write. Killing only our ssh
        # child closes both pipes, including on platforms without selectable pipes.
        expired = threading.Event()

        def expire():
            expired.set()
            self.process.kill()

        timer = threading.Timer(seconds, expire)
        timer.daemon = True
        timer.start()
        try:
            yield
        except (OSError, EOFError) as exc:
            if expired.is_set():
                raise TimeoutError("worker deadline expired") from exc
            raise
        finally:
            timer.cancel()
            timer.join()

    def exchange(self, fields, size):
        before = time.perf_counter()
        with self.deadline(self.timeout):
            self.process.stdin.write(encode(dict(seq=self.seq, **fields)))
            self.process.stdin.flush()
            meta = header(self.process.stdout)
            if type(meta.get("seq")) is not int or meta["seq"] != self.seq:
                raise ProtocolError("unexpected response sequence")
            data = payload(self.process.stdout, meta, size)
            self.seq += 1
        return meta, data, (time.perf_counter() - before) * 1000

    def probe(self, size=0):
        return self.exchange({"op": "probe", "n": size}, size)[2]

    def run(self, scene, first, count):
        before = time.perf_counter()
        meta, packed, _ = self.exchange(request(scene, first, count), count * WIRE_BYTES)
        data = unpack_counts(packed)
        wall = (time.perf_counter() - before) * 1000
        service = metric(meta.get("service_ms"))
        gpu = meta.get("gpu_ms")
        dispatches = meta.get("dispatches")
        if type(dispatches) is not int or not 1 <= dispatches <= count:
            raise ProtocolError("invalid dispatch count")
        return Result(data, service, None if gpu is None else metric(gpu), dispatches), wall

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()
