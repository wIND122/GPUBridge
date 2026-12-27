import os
import sys
import unittest
import zlib

from gpubridge.protocol import ProtocolError
from gpubridge.remote import command
from gpubridge.voxel_wire import (
    FULL,
    PATCH,
    RECORD,
    ChunkRemote,
    LightHistory,
    apply,
    changes,
    inflate,
    validate_ids,
)
from gpubridge.voxels import LAMP, VOLUME, reference, terrain


class WireTests(unittest.TestCase):
    def test_return_delta_follows_ids_and_detects_desync(self):
        sender, receiver = LightHistory(), LightHistory()
        a = b"\x01" * VOLUME
        b = b"\x02" * VOLUME
        c = b"\x04" * VOLUME
        self.assertEqual(receiver.decode([2, 1], *sender.encode([2, 1], a + b)), a + b)
        diff, token = sender.encode([1, 0, 2], b + c + a)
        self.assertEqual(diff, bytes(VOLUME) + c + bytes(VOLUME))
        with self.assertRaises(ProtocolError):
            receiver.decode([1, 0, 2], diff, "wrong")
        self.assertNotIn(0, receiver.previous)
        self.assertEqual(receiver.decode([1, 0, 2], diff, token), b + c + a)

    def test_patch_and_complete(self):
        w = terrain(2, 42)
        ids = [0, 1, 2, 3]
        raw, n, edits = changes({}, w.columns, ids)
        self.assertEqual((n, edits), (4, 0))
        known = apply({}, ids, raw)
        self.assertEqual(list(known.values()), list(w.columns))
        base = dict(enumerate(w.columns))
        self.assertEqual(changes(base, w.columns, ids), (b"", 0, 0))
        w = w.edit([(15, 5, 7, LAMP)])
        raw, n, edits = changes(base, w.columns, ids)
        self.assertEqual((len(raw), n, edits), (RECORD.size + PATCH.size, 0, 1))
        next_state = apply(known, ids, raw)
        self.assertEqual(next_state[0], w.columns[0])
        with self.assertRaises(ProtocolError):
            apply(next_state, ids, raw)
        w = w.replace([(0, terrain(2, 55).columns[0])])
        self.assertEqual(changes(next_state, w.columns, ids)[1], 1)
        self.assertEqual(changes(base, w.columns, ids, full=True)[1], 4)

    def test_invalid_input(self):
        for ids in ([], [1, 1], [False], [4], ["x"]):
            with self.assertRaises(ProtocolError):
                validate_ids(ids, 2)
        for raw in (
            b"",
            b"x",
            RECORD.pack(0, 0, 1, FULL) + bytes([5]) * VOLUME,
            RECORD.pack(0, 0, 1, 1),
        ):
            with self.assertRaises(ProtocolError):
                apply({}, [0], raw)
        for data in (b"xx", zlib.compress(bytes(32)), zlib.compress(b"z") + b"x"):
            with self.assertRaises(ProtocolError):
                inflate(data, 16)
        with self.assertRaises(ValueError):
            command("compute", "GPUBridge", chunks="4")

    @unittest.skipUnless(os.getenv("GPUBRIDGE_TEST_GPU"), "explicit GPU test")
    def test_chunk_worker(self):
        r = ChunkRemote(
            [sys.executable, "-m", "gpubridge.worker", "--chunks", "2", "--software"],
            2,
            software=True,
        )
        try:
            w = terrain(2, 42)
            ids = list(range(4))
            self.assertEqual(r.run(w, ids).work.data, reference(w))
            self.assertEqual(r.run(w, ids).stats["geometry_bytes"], 0)
            w = w.edit(((15, 5, 7, LAMP),))
            update = r.run(w, ids)
            self.assertEqual(update.stats["block_edits"], 1)
            self.assertEqual(update.work.data, reference(w))
            r.reset()
            self.assertEqual(r.run(w, ids).stats["full_columns"], 4)
            cold = r.run(w, ids, delta=True)
            hot = r.run(w, ids, delta=True)
            self.assertEqual(hot.work.data, reference(w))
            self.assertLess(hot.stats["light_bytes"], cold.stats["light_bytes"])
            r.reset()
            self.assertEqual(r.run(w, ids, delta=True).work.data, hot.work.data)
        finally:
            r.close()
