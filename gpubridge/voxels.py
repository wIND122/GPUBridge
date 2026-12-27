"""Original voxel fixtures and versioned, immutable geometry snapshots."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from random import Random

SIDE, HEIGHT = 16, 32
VOLUME = SIDE * SIDE * HEIGHT
MAX_WIDTH = 24
AIR, SOLID, LEAF, LAMP, TORCH = range(5)


def check_width(width):
    if type(width) is not int or not 1 <= width <= MAX_WIDTH:
        raise ValueError("invalid world width")
    return width


def address(width, x, y, z):
    if not (0 <= x < width * SIDE and 0 <= y < HEIGHT and 0 <= z < width * SIDE):
        raise ValueError("voxel outside world")
    return (z // SIDE) * width + x // SIDE, (y * SIDE + z % SIDE) * SIDE + x % SIDE


@lru_cache(maxsize=2048)
def halo(width, index):
    """A positive level travels at most 14 blocks. One adjacent column suffices."""
    z, x = divmod(index, width)
    return tuple(
        j * width + i
        for j in range(max(0, z - 1), min(width, z + 2))
        for i in range(max(0, x - 1), min(width, x + 2))
    )


def required(width, targets):
    return sorted({h for t in targets for h in halo(width, t)})


@dataclass(frozen=True)
class Column:
    version: int
    blocks: bytes


@dataclass(frozen=True)
class World:
    width: int
    columns: tuple[Column, ...]

    def key(self, index):
        return tuple(self.columns[j].version for j in halo(self.width, index))

    def edit(self, changes):
        cols = list(self.columns)
        touched = {}
        for x, y, z, value in changes:
            if type(value) is not int or not AIR <= value <= TORCH:
                raise ValueError("unknown material")
            i, off = address(self.width, x, y, z)
            if i not in touched:
                touched[i] = bytearray(cols[i].blocks)
            touched[i][off] = value
        for i, data in touched.items():
            if data != cols[i].blocks:
                cols[i] = Column(cols[i].version + 1, bytes(data))
        return World(self.width, tuple(cols))

    def replace(self, chunks):
        cols = list(self.columns)
        for i, replacement in chunks:
            cols[i] = Column(cols[i].version + 1, replacement.blocks)
        return World(self.width, tuple(cols))


class LightCache:
    """One linear world history per cache. Clearing the cache starts a new session."""

    def __init__(self):
        self.entries = {}

    def misses(self, world):
        return [
            i
            for i in range(len(world.columns))
            if i not in self.entries or self.entries[i][0] != world.key(i)
        ]

    def commit(self, snapshot, current, ids, output):
        if len(output) != len(ids) * VOLUME:
            raise ValueError("incomplete column data")
        stale = 0
        for j, i in enumerate(ids):
            key = snapshot.key(i)
            if snapshot is not current and key != current.key(i):
                stale += 1
                continue
            self.entries[i] = (key, output[j * VOLUME : (j + 1) * VOLUME])
        return stale

    def frame(self, world):
        if self.misses(world):
            raise RuntimeError("lighting cache contains invalid entries")
        return b"".join(self.entries[i][1] for i in range(len(world.columns)))


def terrain(width, seed):
    """A seeded hilly surface with foliage, buildings, and a connected tunnel grid."""
    import numpy as np

    n = check_width(width) * SIDE
    rng = Random(seed)
    y, z, x = np.ogrid[:HEIGHT, :n, :n]
    surface = 10 + (x // 7 + z // 11 + seed) % 5 + ((x + z) // 19) % 3
    field = np.where(y <= surface, SOLID, AIR).astype(np.uint8)
    # Continuous tunnels and roof openings cross both horizontal chunk boundaries.
    for start in range(6, n, 16):
        field[4:8, start : start + 4, :] = AIR
        field[4:8, :, start : start + 4] = AIR
    for cz in range(width):
        for cx in range(width):
            px, pz = SIDE * cx, SIDE * cz
            if (cx + 2 * cz + seed) % 3 == 0:
                field[7:24, pz + 7 : pz + 9, px + 7 : px + 9] = AIR
            if rng.randrange(3) == 0:
                field[5, pz + 6, px + 3] = TORCH
            for _ in range(rng.randint(1, 4)):
                i, j = px + rng.randrange(2, 14), pz + rng.randrange(2, 14)
                base = int(surface[0, j, i])
                field[base + 4 : base + 7, j - 2 : j + 3, i - 2 : i + 3] = LEAF
                field[base + 1 : base + 6, j, i] = SOLID
            if (cx * 3 + cz + seed) % 5 == 0:
                field[16:22, pz + 2 : pz + 13, px + 2 : px + 13] = SOLID
                field[17:21, pz + 3 : pz + 12, px + 3 : px + 12] = AIR
                field[17:20, pz + 2, px + 7 : px + 9] = AIR
                field[19, pz + 8, px + 8] = LAMP
    cols = tuple(
        Column(1, field[:, j : j + SIDE, i : i + SIDE].tobytes())
        for j in range(0, n, SIDE)
        for i in range(0, n, SIDE)
    )
    return World(width, cols)


@dataclass(frozen=True)
class Event:
    name: str
    edits: tuple = ()
    replacements: tuple = ()
    during: tuple = ()

    def apply(self, world):
        if self.replacements:
            return world.replace(self.replacements)
        return world.edit(self.edits) if self.edits else world


def trace(world, seed):
    """All modes replay the same immutable snapshots. No real world or player data."""
    w = world.width
    if w < 4:
        raise ValueError("replay needs at least four columns per side")
    center = (w // 2) * SIDE
    patch = tuple(
        (x, 25, z, SOLID)
        for z in range(center - 4, center + 4)
        for x in range(center - 6, center + 6)
    )
    opening = tuple(
        (x, 25, z, AIR)
        for z in range(center - 2, center + 2)
        for x in range(center - 2, center + 2)
    )
    line = tuple(
        (x * SIDE + 9, 5, z * SIDE + 7, LAMP) for z in range(1, w, 3) for x in range(1, w, 3)
    )
    incoming = terrain(w, seed + 17)
    edge = tuple((i, incoming.columns[i]) for i in range(w - 1, w * w, w))
    edit = (center - 1, 5, center + 8)
    return (
        Event("cold"),
        Event("unchanged"),
        Event("place_boundary_lamp", ((*edit, LAMP),)),
        Event("remove_boundary_lamp", ((*edit, AIR),)),
        Event("build_roof", patch),
        Event("open_skylight", opening),
        Event("lighting_burst", line),
        Event("stream_strip", replacements=edge),
        Event(
            "in_flight_edit",
            ((center, 5, center + 7, LAMP),),
            during=((center, 5, center + 7, TORCH),),
        ),
        Event("settled"),
    )


def reference(world):
    """Independent full-volume CPU oracle. Global arrays have no chunk boundaries."""
    import numpy as np

    w = world.width
    n = w * SIDE
    blocks = np.frombuffer(b"".join(c.blocks for c in world.columns), dtype=np.uint8)
    blocks = blocks.reshape(w, w, HEIGHT, SIDE, SIDE).transpose(2, 0, 3, 1, 4).reshape(HEIGHT, n, n)
    opaque = (blocks == SOLID) | (blocks == LAMP)
    sky_loss = opaque.astype(np.int16) * 15 + (blocks == LEAF)
    sky = np.maximum(15 - np.cumsum(sky_loss[::-1], axis=0, dtype=np.int16), 0)[::-1]
    emitted = np.where(blocks == LAMP, 15, np.where(blocks == TORCH, 14, 0))

    def propagate(plane):
        light = plane.astype(np.int16)
        for _ in range(14):
            # Max of all six neighbors with no wrap and no exterior sources.
            nxt = light.copy()
            for a, b in (
                (nxt, light),
                (nxt.transpose(1, 0, 2), light.transpose(1, 0, 2)),
                (nxt.transpose(2, 0, 1), light.transpose(2, 0, 1)),
            ):
                np.maximum(a[1:], b[:-1] - 1, out=a[1:])
                np.maximum(a[:-1], b[1:] - 1, out=a[:-1])
            nxt[opaque] = light[opaque]
            if np.array_equal(nxt, light):
                break
            light = nxt
        return light

    output = (propagate(sky) | (propagate(emitted) << 4)).astype(np.uint8)
    return output.reshape(HEIGHT, w, SIDE, w, SIDE).transpose(1, 3, 0, 2, 4).tobytes()


def oracle(initial, events):
    frames = {}
    world = initial
    for event in events:
        world = event.apply(world)
        if event.during:
            world = world.edit(event.during)
        digest = sha256(reference(world)).hexdigest()
        frames[event.name] = digest
    return frames
