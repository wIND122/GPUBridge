import os
import unittest

from gpubridge.voxel_gpu import LightingGPU
from gpubridge.voxels import VOLUME, LightCache, reference, terrain, trace


@unittest.skipUnless(os.getenv("GPUBRIDGE_TEST_GPU"), "explicit GPU test")
class VoxelGPUTests(unittest.TestCase):
    def test_partial_and_full_lighting(self):
        gpu = LightingGPU(4, software=os.getenv("GPUBRIDGE_TEST_GPU") == "software")
        w = terrain(4, 42)
        cache = LightCache()
        for e in trace(w, 42):
            w = e.apply(w)
            pending = cache.misses(w)
            if pending:
                old = w
                output = gpu.run(old.columns, pending)
                if e.during:
                    w = w.edit(e.during)
                stale = cache.commit(old, w, pending, output.data)
                if e.during:
                    self.assertGreater(stale, 0)
                    redo = cache.misses(w)
                    self.assertEqual(stale, len(redo))
                    cache.commit(w, w, redo, gpu.run(w.columns, redo).data)
            self.assertEqual(cache.frame(w), reference(w), e.name)
        # Non-contiguous selections and reordered columns must stay aligned.
        indices = [15, 1, 7]
        part = gpu.run(w.columns, indices)
        if gpu.info["backend"] == "Metal":
            self.assertIsNone(part.gpu_ms)
        if part.gpu_ms is not None:
            self.assertLessEqual(part.gpu_ms, part.service_ms)
        full = reference(w)
        self.assertEqual(part.uploaded, 0)
        self.assertEqual(part.data, b"".join(full[i * VOLUME : (i + 1) * VOLUME] for i in indices))
        gpu.reset()
        self.assertGreater(gpu.run(w.columns, [0]).uploaded, 0)
