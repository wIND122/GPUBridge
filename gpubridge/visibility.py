"""Cached, finite-radius sky visibility. This is separate from block-light propagation."""

from hashlib import sha256
from pathlib import Path
from random import Random

from .voxel_gpu import LightingGPU
from .voxels import AIR, HEIGHT, SIDE, TORCH, VOLUME, address


class VisibilityGPU(LightingGPU):
    source = Path(__file__).with_suffix(".wgsl").read_text(encoding="utf-8")
    shader_id = sha256(source.encode()).hexdigest()
    entries = ("visibility",)
    # Limit each submission to about 33 million candidate rays.
    batch_size = 16
    traces_targets_only = True

    def dispatch(self, compute, active, targets):
        compute.set_pipeline(self.pipelines[0])
        compute.set_bind_group(0, self.groups[0])
        compute.dispatch_workgroups(VOLUME // 4, targets)


def sample(world, x, y, z):
    """Scalar reference on world coordinates. Outside the volume the sky is clear."""
    edge = world.width * SIDE

    def blocked(a, b, c):
        i, pos = address(world.width, a, b, c)
        return world.columns[i].blocks[pos] not in (AIR, TORCH)

    if blocked(x, y, z):
        return 0
    count = 0
    for dz in range(-7, 8):
        for dx in range(-8, 9):
            for h in range(1, min(15, HEIGHT - y)):
                a = x + (h * dx + 4) // 8
                c = z + (h * dz + 4) // 8
                if 0 <= a < edge and 0 <= c < edge and blocked(a, y + h, c):
                    break
            else:
                count += 1
    return count


def probes(width, seed):
    """Select boundaries, edited locations, tunnel interiors and random surface cells."""
    edge = width * SIDE
    center = width // 2 * SIDE
    rng = Random(seed)
    return [
        (0, 0, 0),
        (edge - 1, 31, edge - 1),
        (center - 1, 4, center + 8),
        (center, 4, center + 7),
        (center, 21, center),
        (center - 3, 24, center - 1),
        (center - 1, 17, center - 1),
        (center - 1, 15, center + 1),
        (edge - 17, 17, 7),
        (edge - 1, 5, 7),
        (25, 4, 23),
        (15, 5, 8),
        *((rng.randrange(edge), rng.randrange(12, 24), rng.randrange(edge)) for _ in range(20)),
    ]


def oracle(world, events, gpu, seed):
    """Untimed dense local GPU reference, plus independent CPU checks for each event."""
    indices = probes(world.width, seed)
    frames = {}
    ids = list(range(len(world.columns)))
    frame = None
    for event in events:
        prior = world
        world = event.apply(world)
        if event.during:
            world = world.edit(event.during)
        if frame is None or world is not prior:
            gpu.reset()
            frame = gpu.run(world.columns, ids).data
        for point in indices:
            i, j = address(world.width, *point)
            if frame[i * VOLUME + j] != sample(world, *point):
                raise RuntimeError(f"visibility reference mismatch at {point} after {event.name}")
        frames[event.name] = sha256(frame).hexdigest()
    return frames
