"""Public job bounds and independent scalar implementation of the lighting scene."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

SHADER = Path(__file__).with_name("shadow.wgsl").read_text(encoding="utf-8")
SHADER_ID = sha256(SHADER.encode()).hexdigest()
MAX_SIDE = 512
MAX_RAYS = 8192
MAX_BYTES = MAX_SIDE**2 * 4
MASK = 0xFFFFFFFF


@dataclass(frozen=True)
class Scene:
    side: int = 128
    rays: int = 1024
    seed: int = 42

    def __post_init__(self):
        for value, lower, upper in (
            (self.side, 2, MAX_SIDE),
            (self.rays, 1, MAX_RAYS),
            (self.seed, 0, MASK),
        ):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"expected integer in [{lower}, {upper}]")

    @property
    def size(self):
        return self.side**2

    def check(self, start, count):
        if not (
            type(start) is type(count) is int and start >= 0 and 0 < count <= self.size - start
        ):
            raise ValueError("invalid texel range")


def mix32(x):
    x &= MASK
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & MASK
    x = ((x ^ (x >> 15)) * 0x846CA68B) & MASK
    return x ^ (x >> 16)


def reference(scene, pixel):
    """Count unoccluded rays on CPU, with floor division in world coordinates."""
    scene.check(pixel, 1)
    x, y = [(2 * i + 1) * 6144 // scene.side for i in (pixel % scene.side, pixel // scene.side)]
    total = 0
    base = mix32(pixel ^ scene.seed)
    for ray in range(scene.rays):
        r = mix32(base + ray)
        dx, dy = r % 128 - 48, (r // 256) % 128 - 96
        for z in range(1, 17):
            a = abs(((x + z * dx) // 16) % 256 - 128)
            b = abs(((y + z * dy) // 16) % 256 - 128)
            if min(a, b) > 109 - z // 3:
                break
            if z in (11, 12) and max(a, b) > 115:
                break
            if (
                z == 15
                and max(a, b) < 87
                and a * a + b * b > 1936
                and (min(a, b) < 7 or abs(a - b) < 9 or max(a, b) > 76)
            ):
                break
        else:
            total += 1
    return total
