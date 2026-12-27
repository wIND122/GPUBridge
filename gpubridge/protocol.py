"""One bounded JSON line per message, followed by exactly n binary bytes."""

import json
from dataclasses import asdict

from .scene import MAX_BYTES, SHADER_ID, Scene

VERSION = 2
WIRE_BYTES = 2
LINE = 4096


class ProtocolError(OSError):
    pass


def encode(fields):
    line = json.dumps(fields, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(line) > LINE:
        raise ProtocolError("header exceeds limit")
    return line


def header(stream):
    line = stream.readline(LINE + 1)
    if not line:
        raise EOFError("worker stream closed")
    if len(line) > LINE or not line.endswith(b"\n"):
        raise ProtocolError("incomplete or oversized header")
    try:
        fields = json.loads(line)
    except (ValueError, RecursionError) as exc:
        raise ProtocolError("invalid JSON") from exc
    if type(fields) is not dict:
        raise ProtocolError("expected an object")
    return fields


def payload(stream, meta, expected):
    size = meta.get("n")
    if type(size) is not int or not 0 <= size <= MAX_BYTES or size != expected:
        raise ProtocolError("unexpected binary size")
    data = stream.read(size)
    if len(data) != size:
        raise ProtocolError("truncated binary frame")
    return data


def request(scene, first, count):
    scene.check(first, count)
    return dict(op="bake", first=first, count=count, **asdict(scene))


def parse_request(fields):
    if set(fields) != {"op", "first", "count", "side", "seed", "rays"} or fields["op"] != "bake":
        raise ProtocolError("unknown job")
    scene = Scene(fields["side"], fields["rays"], fields["seed"])
    scene.check(fields["first"], fields["count"])
    return scene, fields["first"], fields["count"]


def greeting(info):
    return {"v": VERSION, "shader": SHADER_ID, "adapter": info}


def pack_counts(data):
    """The workload caps visibility at 8192. Never discard unexpected high bits."""
    if len(data) % 4 or any(data[2::4]) or any(data[3::4]):
        raise ProtocolError("out-of-range count on worker")
    packed = bytearray(len(data) // 2)
    packed[::2] = data[::4]
    packed[1::2] = data[1::4]
    return bytes(packed)


def unpack_counts(packed):
    if len(packed) % 2:
        raise ProtocolError("odd packed count payload")
    data = bytearray(len(packed) * 2)
    data[::4] = packed[::2]
    data[1::4] = packed[1::2]
    return bytes(data)
