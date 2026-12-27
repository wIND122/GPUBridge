import unittest

from gpubridge.voxels import (
    AIR,
    HEIGHT,
    LAMP,
    LEAF,
    SOLID,
    TORCH,
    VOLUME,
    Column,
    LightCache,
    World,
    address,
    halo,
    reference,
    terrain,
    trace,
)


def cell(world, data, *coord):
    col, off = address(world.width, *coord)
    return data[col * VOLUME + off]


class VoxelTests(unittest.TestCase):
    def test_sky_and_occlusion(self):
        air = World(1, (Column(1, bytes(VOLUME)),))
        self.assertEqual(reference(air), bytes([15]) * VOLUME)
        leaves = air.edit([(x, HEIGHT - 1, z, LEAF) for x in range(16) for z in range(16)])
        self.assertEqual(reference(leaves), bytes([14]) * VOLUME)
        roof = air.edit([(x, 20, z, SOLID) for x in range(16) for z in range(16)])
        self.assertEqual(cell(roof, reference(roof), 7, 19, 7), 0)

    def test_seam_and_removal(self):
        s = World(2, (Column(1, bytes(VOLUME)),) * 4)
        torch = s.edit(((15, 4, 15, TORCH),))
        lit = reference(torch)
        self.assertEqual(cell(s, lit, 16, 4, 16), 12 * 16 + 15)
        self.assertEqual(cell(s, lit, 0, 4, 15), 15)
        lamp = torch.edit(((15, 4, 15, LAMP),))
        self.assertEqual(cell(s, reference(lamp), 16, 4, 15) >> 4, 14)
        dark = lamp.edit(((15, 4, 15, AIR),))
        self.assertEqual(reference(dark), reference(s))

    def test_reject_stale_neighbors(self):
        s = terrain(5, 9)
        c = LightCache()
        ids = list(range(25))
        frame = reference(s)
        c.commit(s, s, ids, frame)
        self.assertEqual(c.misses(s), [])
        t = s.edit(((32, 25, 32, LAMP),))
        self.assertEqual(c.misses(t), list(halo(5, 12)))
        self.assertEqual(c.commit(s, t, ids, frame), 9)
        with self.assertRaises(RuntimeError):
            c.frame(t)
        c.commit(t, t, ids, reference(t))
        self.assertEqual(c.commit(s, t, ids, frame), 9)
        self.assertEqual(c.frame(t), reference(t))

    def test_trace_exercises_actual_changes(self):
        w = terrain(4, 42)
        prev = None
        for e in trace(w, 42):
            w = e.apply(w)
            intermediate = reference(w)
            if e.during:
                w = w.edit(e.during)
                self.assertNotEqual(reference(w), intermediate)
            frame = reference(w)
            if e.name in ("unchanged", "settled"):
                self.assertEqual(prev, frame)
            else:
                self.assertNotEqual(prev, frame, e.name)
            prev = frame
