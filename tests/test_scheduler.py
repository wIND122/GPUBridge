import struct
import threading
import time
import unittest
from typing import ClassVar

from gpubridge.benchmark import COMPARE, benchmark
from gpubridge.client import AsyncBaker
from gpubridge.gpu import Result
from gpubridge.scene import Scene, reference
from gpubridge.scheduler import Engine, Model, connect


class Fake:
    info: ClassVar[dict] = {"kind": "test"}

    def __init__(self):
        self.jobs = []

    def run(self, scene, first, n):
        self.jobs.append((first, n))
        data = b"".join(struct.pack("<I", reference(scene, i)) for i in range(first, first + n))
        return Result(data, n, None, 1)


class Peer(Fake):
    closed = False
    fail = False

    def close(self):
        self.closed = True

    def probe(self, size=0):
        return 2 + size * 0.01

    def run(self, scene, first, n):
        if self.fail:
            raise ConnectionResetError("lost peer")
        return super().run(scene, first, n), n + self.probe(4 * n)


class SchedulerTests(unittest.TestCase):
    def test_cost_sensitivity(self):
        m = Model(1, 1, 0, 0)
        self.assertEqual(m.split(100), 50)
        m.remote = 0.25
        self.assertEqual(m.split(100), 80)
        m.transfer = 1
        self.assertLess(m.split(100), 50)
        m.rtt = 110
        self.assertEqual(m.split(100), 0)
        self.assertGreater(m.split(100, force=True), 0)
        m.observe(None, Result(bytes(400), 400, None, 1), 900)
        self.assertGreater(m.remote, 0.25)
        self.assertGreater(m.transfer, 1)

    def test_disjoint_work_and_overlap(self):
        barrier = threading.Barrier(2, timeout=3)

        class Local(Fake):
            def run(self, *args):
                barrier.wait()
                return super().run(*args)

        class Worker(Peer):
            def run(self, *args):
                barrier.wait()
                return super().run(*args)

        s = Scene(8, 3)
        with Engine(s, Local(), Worker()) as engine:
            engine.model = Model(1, 1, 0, 0)
            out = engine.bake("both")
            self.assertEqual(engine.local.jobs, [(0, 32)])
            self.assertEqual(engine.remote.jobs, [(32, 32)])
            self.assertEqual(out.data, Fake().run(s, 0, 64).data)

    def test_connection_lost(self):
        s, worker = Scene(8, 4), Peer()
        with connect(s, Fake(), lambda: worker) as engine:
            worker.fail = True
            out = engine.bake("both")
            self.assertEqual(out.data, Fake().run(s, 0, s.size).data)
            self.assertEqual(out.stats["fallback"], "ConnectionResetError")
            self.assertTrue(worker.closed)
            self.assertIsNone(engine.bake().stats["remote"])
            with self.assertRaises(ConnectionError):
                engine.bake("remote")

    def test_startup_fallback(self):
        def unavailable():
            raise TimeoutError()

        with connect(Scene(4, 2), Fake(), unavailable, allow_fallback=True) as engine:
            self.assertEqual(engine.bake().stats["fallback"], "TimeoutError")
        with self.assertRaises(TimeoutError):
            connect(Scene(4, 2), Fake(), unavailable)

    def test_rotating_benchmark_and_corruption(self):
        with connect(Scene(6, 8), Fake(), Peer) as engine:
            report, _ = benchmark(engine, COMPARE, 3)
            self.assertEqual(report["full_frame_comparisons"], 8)
            self.assertEqual([x["mode"] for x in report["rows"][::3]], list(COMPARE))
            engine.remote.run = lambda s, first, n: (Result(bytes(n * 4), 2, None, 1), 3)
            with self.assertRaisesRegex(RuntimeError, "disagrees"):
                benchmark(engine, COMPARE, 1)

    def test_render_loop_does_not_wait(self):
        gate, entered = threading.Event(), threading.Event()

        def slow_setup():
            entered.set()
            gate.wait(timeout=3)
            return Fake()

        api = AsyncBaker(Scene(3, 5), local_factory=slow_setup)
        try:
            self.assertTrue(entered.wait(timeout=2))
            self.assertTrue(api.submit())
            self.assertFalse(api.submit())
            self.assertIsNone(api.poll())
            gate.set()
            until = time.monotonic() + 3
            while (out := api.poll()) is None and time.monotonic() < until:
                time.sleep(0.005)
            self.assertEqual(len(out.data), 36)
        finally:
            gate.set()
            api.close()
        self.assertFalse(api.submit())
