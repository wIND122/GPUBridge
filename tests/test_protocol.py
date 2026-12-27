import io
import os
import sys
import unittest
from typing import ClassVar

from gpubridge.protocol import (
    LINE,
    ProtocolError,
    encode,
    header,
    pack_counts,
    parse_request,
    payload,
    request,
    unpack_counts,
)
from gpubridge.remote import Remote, command, metric
from gpubridge.scene import MAX_BYTES, Scene, reference
from gpubridge.worker import serve


class Device:
    info: ClassVar[dict] = {"backend": "Vulkan", "kind": "DiscreteGPU"}


class ProtocolTests(unittest.TestCase):
    def test_lossless_transfer(self):
        data = bytes.fromhex("00000000 01000000 00010000 00200000")
        packed = pack_counts(data)
        self.assertEqual(packed, bytes.fromhex("0000 0100 0001 0020"))
        self.assertEqual(unpack_counts(packed), data)
        with self.assertRaises(ProtocolError):
            pack_counts(bytes.fromhex("00000100"))
        with self.assertRaises(ProtocolError):
            unpack_counts(b"1")

    def test_bad_frame(self):
        for line in (b"{}", b"[]\n", b"no\n", b" " * LINE + b"\n"):
            with self.assertRaises(ProtocolError):
                header(io.BytesIO(line))
        for n in (False, -1, 1, MAX_BYTES + 1):
            with self.assertRaises(ProtocolError):
                payload(io.BytesIO(), {"n": n}, n)
        for t in (None, float("nan"), -1, float("inf"), True, "0"):
            with self.assertRaises(ProtocolError):
                metric(t)

    def test_ranges_and_schema(self):
        req = request(Scene(4), 1, 4)
        self.assertEqual(parse_request(req), (Scene(4), 1, 4))
        for k, v in (
            ("rays", 0),
            ("count", 16),
            ("first", 1.0),
            ("op", "exec"),
            ("side", True),
            ("extra", True),
        ):
            with self.assertRaises((ValueError, ProtocolError)):
                parse_request({**req, k: v})

    def test_message_order_and_probe_limit(self):
        for seq, n in [(0, MAX_BYTES + 1), (0, -1), (1, 0), (False, 1)]:
            data = encode({"op": "probe", "seq": seq, "n": n})
            with self.assertRaises(ProtocolError):
                serve(Device(), io.BytesIO(data), io.BytesIO())

    def test_verified_ssh_only(self):
        args = command("compute-node", "GPUBridge", "Discrete GPU")
        self.assertIn("-oStrictHostKeyChecking=yes", args)
        self.assertIn("-oBatchMode=yes", args)
        for host, directory in [
            ("-oOption", "x"),
            ("x", "../here"),
            ("x", "a; b"),
            ("x", "-f"),
            ("x y", "path"),
        ]:
            with self.assertRaises(ValueError):
                command(host, directory)

    def test_wrong_version(self):
        with self.assertRaises(ProtocolError):
            Remote([sys.executable, "-c", "print('{}')"])

    def test_hung_worker_is_reaped(self):
        source = """
import sys, time
from gpubridge.protocol import encode, greeting
sys.stdout.buffer.write(encode(greeting({'backend':'Vulkan','kind':'DiscreteGPU'})))
sys.stdout.flush()
sys.stdin.readline()
time.sleep(5)
"""
        remote = Remote([sys.executable, "-c", source], 0.1)
        try:
            with self.assertRaises(TimeoutError):
                remote.probe()
        finally:
            remote.close()
        self.assertIsNotNone(remote.process.returncode)

    @unittest.skipUnless(os.getenv("GPUBRIDGE_TEST_GPU"), "explicit GPU test")
    def test_stdio_gpu(self):
        remote = Remote([sys.executable, "-m", "gpubridge.worker", "--software"], software=True)
        try:
            self.assertGreater(remote.probe(512), 0)
            s = Scene(5, 23)
            out, _ = remote.run(s, 1, 20)
            self.assertEqual(
                list(memoryview(out.data).cast("I")), [reference(s, i) for i in range(1, 21)]
            )
        finally:
            remote.close()
