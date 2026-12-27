import os
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from gpubridge.chunks import benchmark
from gpubridge.replay import MODES, AsyncReplay, Atlas, Cost, Replay, imposed
from gpubridge.voxel_gpu import Lighting, LightingGPU
from gpubridge.voxel_wire import ChunkRemote
from gpubridge.voxels import VOLUME, Event, reference, terrain


class ReplayTests(unittest.TestCase):
    def test_sky_prices_only_traced_columns(self):
        sky = Cost(0.5, 0.65, 7, 0.55, targets_only=True)
        block = Cost(0.5, 0.65, 7, 0.55)
        self.assertEqual(sky.units(24, [26]), 1)
        self.assertEqual(block.units(24, [26]), 9)
        work = Lighting(bytes(VOLUME), 9, None, 9, 0, 0)
        self.assertEqual(sky.unit_time(work), 9)
        self.assertEqual(block.unit_time(work), 1)
        self.assertEqual(sky.choose(24, list(range(9))), 0)
        self.assertGreater(sky.choose(24, list(range(576))), 0)

    def test_forced_splits(self):
        self.assertEqual(imposed("split75", 576, 576), 432)
        self.assertEqual(imposed("split50", 576, 576), 288)
        self.assertEqual(imposed("bulk", 9, 576), 0)
        self.assertEqual(imposed("bulk", 576, 576), 288)
        self.assertEqual(imposed("split75", 2, 4), 1)

    def test_cost(self):
        cost = Cost(1, 1, 100, 0)
        ids = list(range(64))
        self.assertEqual(cost.choose(8, ids), 0)
        self.assertGreater(cost.choose(8, ids, True), 0)
        cost.rtt = 0
        self.assertGreater(cost.choose(8, ids), 0)
        cost.transfer = 30
        self.assertEqual(cost.choose(8, ids), 0)

    def test_async_does_not_wait(self):
        gate = threading.Event()

        class Slow:
            def event(self, e):
                gate.wait(2)
                return e.name

        client = AsyncReplay(Slow())
        try:
            self.assertTrue(client.submit(Event("cold")))
            self.assertFalse(client.submit(Event("overrun")))
            self.assertIsNone(client.poll())
            gate.set()
            until = time.monotonic() + 3
            while (value := client.poll()) is None and time.monotonic() < until:
                time.sleep(0.005)
            self.assertEqual(value, "cold")
        finally:
            gate.set()
            client.close()
        self.assertFalse(client.submit(Event("closed")))

    @unittest.skipUnless(os.getenv("GPUBRIDGE_TEST_GPU"), "explicit GPU test")
    def test_whole_replay(self):
        g = LightingGPU(4, software=os.getenv("GPUBRIDGE_TEST_GPU") == "software")
        r = ChunkRemote(
            [sys.executable, "-m", "gpubridge.worker", "--chunks", "4", "--software"],
            4,
            software=True,
        )
        try:
            report = benchmark(4, 42, 1, list(MODES), g, r)
            self.assertEqual(report["verified_frames"], len(MODES) * 10)
            table = report["summary"]
            self.assertLess(
                table["remote"]["geometry_bytes"], table["remote-full"]["geometry_bytes"]
            )
            self.assertEqual(table["local"]["remote_calls"], 0)
            for mode in ("remote", "bulk"):
                delta = table[mode + "-delta"]
                self.assertEqual(delta["geometry_bytes"], table[mode]["geometry_bytes"])
                self.assertLess(delta["light_bytes"], table[mode]["light_bytes"])
                self.assertEqual(delta["remote_columns"], table[mode]["remote_columns"])
                self.assertGreater(delta["useful_mvoxels_s"], 0)
            self.assertEqual(table["both"]["stale"], 9)
            for row in report["rows"]:
                self.assertEqual(row["events"][1]["atlas_bytes"], 0)
                self.assertEqual(row["events"][-1]["batches"], [])
        finally:
            r.close()

    @unittest.skipUnless(os.getenv("GPUBRIDGE_TEST_GPU"), "explicit GPU test")
    def test_missing_partition_falls_back(self):
        class Lost:
            def reset(self):
                pass

            def close(self):
                pass

            def run(self, *args):
                raise EOFError("disconnected")

        gpu = LightingGPU(4, software=os.getenv("GPUBRIDGE_TEST_GPU") == "software")
        world = terrain(4, 42)
        with ThreadPoolExecutor(2) as pool:
            e = Replay("auto", world, gpu, Lost(), Cost(10, 1, 0, 0), pool, Atlas(gpu))
            row = e.event(Event("cold"))
            self.assertEqual(row["batches"][0]["fallback"], "EOFError")
            self.assertIsNone(e.remote)
            self.assertEqual(e.atlas.read(), reference(world))
