import os
import unittest

from gpubridge.scene import Scene, reference


class SceneTests(unittest.TestCase):
    def test_bounds(self):
        for args in [(1, 1), (513, 3), (2, 0), (3, 8193), (2, 1, -1), (2, True)]:
            with self.assertRaises(ValueError):
                Scene(*args)
        for args in [(-1, 4), (0, 0), (15, 2), (True, 1), (1, 1.0)]:
            with self.assertRaises(ValueError):
                Scene(4).check(*args)

    def test_reference_is_not_a_constant(self):
        s = Scene(9, 65)
        values = [reference(s, i) for i in range(s.size)]
        self.assertGreater(len(set(values)), 10)
        self.assertTrue(all(0 <= v <= s.rays for v in values))

    @unittest.skipUnless(os.getenv("GPUBRIDGE_TEST_GPU"), "explicit GPU test")
    def test_gpu_equals_scalar(self):
        from gpubridge.gpu import GPU

        gpu = GPU(software=os.getenv("GPUBRIDGE_TEST_GPU") == "software")
        for s in [Scene(4, 1, 0), Scene(9, 65), Scene(6, 128, 0xFFFFFFFF)]:
            first = gpu.run(s, 0, 5)
            if gpu.info["backend"] == "Metal":
                self.assertIsNone(first.gpu_ms)
            if first.gpu_ms is not None:
                self.assertLessEqual(first.gpu_ms, first.service_ms)
            data = first.data + gpu.run(s, 5, s.size - 5).data
            self.assertEqual(
                list(memoryview(data).cast("I")), [reference(s, i) for i in range(s.size)]
            )
