"""Bounded chunk RPC over the same authenticated SSH transport as the sky benchmark."""

import struct
import time
import zlib
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from .protocol import ProtocolError, encode, header
from .remote import Remote, metric
from .voxel_gpu import KERNEL, Lighting
from .voxels import MAX_WIDTH, TORCH, VOLUME, Column, required

VERSION = "chunks/2"
RECORD = struct.Struct("<HIIH")  # column id, base version, new version, delta length
PATCH = struct.Struct("<HB")
FULL = 65535
LIMIT = MAX_WIDTH**2 * (VOLUME + RECORD.size)
PACKET = LIMIT + 65536


def ms(start):
    return (time.perf_counter() - start) * 1000


def bounded(value, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ProtocolError("integer outside bounds")
    return value


def read_bytes(stream, size):
    data = stream.read(bounded(size, 0, PACKET))
    if len(data) != size:
        raise ProtocolError("truncated binary frame")
    return data


def inflate(data, limit):
    if not data:
        return b""
    try:
        decoder = zlib.decompressobj()
        result = decoder.decompress(data, limit + 1)
        if not decoder.eof or decoder.unused_data or len(result) > limit:
            raise ProtocolError("invalid or oversized compressed frame")
        return result
    except zlib.error as exc:
        raise ProtocolError("invalid compression") from exc


def validate_ids(ids, width):
    if not isinstance(ids, list) or not 1 <= len(ids) <= width**2:
        raise ProtocolError("invalid target list")
    for i in ids:
        bounded(i, 0, width**2 - 1)
    if len(set(ids)) != len(ids):
        raise ProtocolError("duplicate target")
    return required(width, ids)


def fingerprint(columns, needed):
    h = sha256()
    for i in needed:
        h.update(struct.pack("<HI", i, columns[i].version))
        h.update(columns[i].blocks)
    return h.hexdigest()


def changes(known, columns, needed, *, full=False):
    """Only acknowledge a new mirror on a successful, matching response."""
    buf = bytearray()
    sent = edits = 0
    for i in needed:
        old = known.get(i)
        new = columns[i]
        if old is new and not full:
            continue
        if not full and old is not None:
            # Switch to a whole column for high-churn replacements.
            diffs = np.flatnonzero(
                np.frombuffer(old.blocks, "u1") != np.frombuffer(new.blocks, "u1")
            )
            count = len(diffs)
            if count <= 128:
                buf.extend(RECORD.pack(i, old.version, new.version, count))
                for offset in diffs:
                    buf.extend(PATCH.pack(offset, new.blocks[offset]))
                edits += count
                continue
        buf.extend(RECORD.pack(i, 0, new.version, FULL))
        buf.extend(new.blocks)
        sent += 1
    return bytes(buf), sent, edits


def apply(known, needed, raw):
    """Verify all patch bases and bounds before replacing the worker mirror."""
    result = known.copy()
    allowed = set(needed)
    off = 0
    while off < len(raw):
        if len(raw) - off < RECORD.size:
            raise ProtocolError("short column header")
        i, base, version, count = RECORD.unpack_from(raw, off)
        off += RECORD.size
        if i not in allowed or version == 0:
            raise ProtocolError("unexpected column update")
        allowed.remove(i)
        if count == FULL:
            data = raw[off : off + VOLUME]
            if base or len(data) != VOLUME or np.frombuffer(data, "u1").max() > TORCH:
                raise ProtocolError("bad complete column")
            off += VOLUME
        else:
            if (
                i not in known
                or base != known[i].version
                or version <= base
                or count * PATCH.size >= VOLUME
                or off + count * PATCH.size > len(raw)
            ):
                raise ProtocolError("invalid delta base or size")
            data = bytearray(known[i].blocks)
            last = -1
            for _ in range(count):
                pos, value = PATCH.unpack_from(raw, off)
                off += PATCH.size
                if not last < pos < VOLUME or value > TORCH:
                    raise ProtocolError("invalid block edit")
                data[pos] = value
                last = pos
            data = bytes(data)
        result[i] = Column(version, data)
    if not all(i in result for i in needed):
        raise ProtocolError("missing column or neighbor")
    return result


class LightHistory:
    """Last bytes on this stream, independent of which results the renderer accepted."""

    def __init__(self):
        self.previous = {}

    def xor(self, ids, data):
        if not self.previous:
            return data
        empty = bytes(VOLUME)
        base = b"".join(self.previous.get(i, empty) for i in ids)
        return np.bitwise_xor(np.frombuffer(base, "u1"), np.frombuffer(data, "u1")).tobytes()

    def remember(self, ids, data):
        for j, i in enumerate(ids):
            self.previous[i] = data[j * VOLUME : (j + 1) * VOLUME]

    def encode(self, ids, data):
        diff = self.xor(ids, data)
        self.remember(ids, data)
        return diff, sha256(data).hexdigest()

    def decode(self, ids, diff, expected):
        data = self.xor(ids, diff)
        if sha256(data).hexdigest() != expected:
            raise ProtocolError("lighting history disagreement")
        self.remember(ids, data)
        return data


@dataclass
class Reply:
    work: Lighting
    stats: dict


class ChunkRemote(Remote):
    version, shader_id = VERSION, KERNEL

    def __init__(self, argv, width, timeout=10, *, software=False, shader_id=KERNEL):
        self.shader_id = shader_id
        super().__init__(argv, timeout, software=software)
        if self.hello.get("width") != width:
            self.close()
            raise ProtocolError("wrong world size")
        self.width = width
        self.reset()

    def reset(self):
        self.known = {}
        self.lights = LightHistory()
        self.fresh = True

    def run(self, world, ids, submitted=None, full=False, delta=False):
        start = time.perf_counter()
        needed = validate_ids(ids, self.width)
        raw, complete, edits = changes(self.known, world.columns, needed, full=full)
        blob = zlib.compress(raw, 1) if raw else b""
        token = fingerprint(world.columns, needed)
        frame = encode(
            {
                "op": "light",
                "seq": self.seq,
                "reset": self.fresh,
                "delta": delta,
                "ids": ids,
                "n": len(blob),
                "geometry": token,
            }
        )
        tx = time.perf_counter()
        with self.deadline(self.timeout):
            self.process.stdin.write(frame)
            self.process.stdin.write(blob)
            self.process.stdin.flush()
            if submitted is not None:
                submitted.set()
            meta = header(self.process.stdout)
            if bounded(meta.get("seq"), 0, 1023) != self.seq or meta.get("geometry") != token:
                raise ProtocolError("mismatched worker reply")
            packed = read_bytes(self.process.stdout, meta.get("n"))
        received = time.perf_counter()
        output = inflate(packed, len(ids) * VOLUME)
        if len(output) != len(ids) * VOLUME:
            raise ProtocolError("bad lighting length")
        if delta:
            output = self.lights.decode(ids, output, meta.get("light_hash"))
        else:
            self.lights.previous.clear()
        gpu = meta.get("gpu_ms")
        service = metric(meta.get("service_ms"))
        work = Lighting(
            output,
            service,
            None if gpu is None else metric(gpu),
            len(needed),
            bounded(meta.get("uploaded"), 0, len(needed) * VOLUME),
            metric(meta.get("upload_ms")),
        )
        self.seq += 1
        self.fresh = False
        for i in needed:
            self.known[i] = world.columns[i]
        roundtrip = (received - tx) * 1000
        worker_cpu = metric(meta.get("decode_ms")) + metric(meta.get("encode_ms"))
        return Reply(
            work,
            {
                "full_columns": complete,
                "block_edits": edits,
                "geometry_raw_bytes": len(raw),
                "geometry_bytes": len(blob),
                "light_bytes": len(packed),
                "light_raw_bytes": len(output),
                "request_bytes": len(frame) + len(blob),
                "response_bytes": len(encode(meta)) + len(packed),
                "pack_ms": (tx - start) * 1000,
                "unpack_ms": ms(received),
                "worker_cpu_ms": worker_cpu,
                "rpc_ms": roundtrip,
                "transport_ms": roundtrip - service - worker_cpu,
                "total_remote_ms": ms(start),
            },
        )


def serve_chunks(gpu, source, sink):
    sink.write(
        encode({"v": VERSION, "shader": gpu.shader_id, "adapter": gpu.info, "width": gpu.width})
    )
    sink.flush()
    columns = {}
    lights = LightHistory()
    for seq in range(1024):
        try:
            job = header(source)
        except EOFError:
            return
        if bounded(job.pop("seq", None), 0, 1023) != seq:
            raise ProtocolError("unexpected sequence")
        if job.get("op") == "probe" and set(job) == {"op", "n"}:
            n = bounded(job["n"], 0, 1048576)
            sink.write(encode({"seq": seq, "n": n}))
            sink.write(bytes(n))
            sink.flush()
            continue
        if (
            set(job) != {"op", "n", "ids", "reset", "geometry", "delta"}
            or job["op"] != "light"
            or type(job["reset"]) is not bool
            or type(job["delta"]) is not bool
        ):
            raise ProtocolError("unknown job")
        ids = job["ids"]
        needed = validate_ids(ids, gpu.width)
        blob = read_bytes(source, job["n"])
        start = time.perf_counter()
        if job["reset"]:
            gpu.reset()
            columns = {}
        if job["reset"] or not job["delta"]:
            lights.previous.clear()
        raw = inflate(blob, len(needed) * (VOLUME + RECORD.size))
        updated = apply(columns, needed, raw)
        token = fingerprint(updated, needed)
        if token != job["geometry"]:
            raise ProtocolError("geometry cache disagreement")
        columns = updated
        decode_ms = ms(start)
        work = gpu.run(columns, ids)
        start = time.perf_counter()
        data, digest = work.data, None
        if job["delta"]:
            data, digest = lights.encode(ids, data)
        packed = zlib.compress(data, 1)
        meta = {
            "seq": seq,
            "n": len(packed),
            "geometry": token,
            "light_hash": digest,
            "service_ms": work.service_ms,
            "gpu_ms": work.gpu_ms,
            "uploaded": work.uploaded,
            "upload_ms": work.upload_ms,
            "decode_ms": decode_ms,
            "encode_ms": ms(start),
        }
        sink.write(encode(meta))
        sink.write(packed)
        sink.flush()
