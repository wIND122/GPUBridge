import os
import unittest

from gpubridge.remote import command
from gpubridge.visibility import VisibilityGPU, sample
from gpubridge.voxels import AIR, SOLID, VOLUME, Column, World, address, terrain


class VisibilityTests(unittest.TestCase):
    def test_sky_and_cross_column_roof(self):
        world = World(2, (Column(1, bytes([AIR]) * VOLUME),) * 4)
        self.assertEqual(sample(world, 15, 16, 16), 255)
        blocked = world.edit([(16, 17, 16, SOLID)])
        self.assertLess(sample(blocked, 15, 16, 16), 255)
        self.assertEqual(sample(blocked, 16, 17, 16), 0)
        covered = world.edit([(x, 17, z, SOLID) for x in range(14, 17) for z in range(15, 18)])
        self.assertEqual(sample(covered, 15, 16, 16), 0)
        self.assertEqual(sample(covered, 15, 18, 16), 255)
        self.assertIn(
            "--chunks 4 --visibility",
            command("compute", "GPUBridge", chunks=4, visibility=True)[-1],
        )

    @unittest.skipUnless(os.getenv("GPUBRIDGE_TEST_GPU"), "explicit GPU test")
    def test_shader_matches_scalar_with_reordered_border_columns(self):
        gpu = VisibilityGPU(2, software=os.getenv("GPUBRIDGE_TEST_GPU") == "software")
        gpu.batch_size = 1
        world = terrain(2, 42)
        ids = [3, 0, 1, 2]
        frame = gpu.run(world.columns, ids)
        self.assertEqual(frame.uploaded, 4 * VOLUME)
        for x in (4, 14, 15, 16, 17, 22):
            for z in (7, 15, 16, 21):
                for y in (5, 13, 16, 19, 25, 31):
                    c, j = address(2, x, y, z)
                    self.assertEqual(frame.data[ids.index(c) * VOLUME + j], sample(world, x, y, z))
        self.assertEqual(gpu.run(world.columns, [3]).uploaded, 0)
        updated = world.edit([(16, 24, 16, SOLID)])
        part = gpu.run(updated.columns, [0])
        self.assertEqual(part.uploaded, VOLUME)
        self.assertEqual(part.data[address(2, 15, 23, 15)[1]], sample(updated, 15, 23, 15))
