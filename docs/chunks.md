# Chunk lighting benchmark

This workload models an editable voxel cache. It uses synthetic terrain and
does not read a game save, run a mod, simulate frames or reproduce the full
Minecraft lighting engine. The client always owns a GPU lighting atlas.

## Reproduce

Install the [same revision on both machines](../README.md#use-both-computers).
Use a verified OpenSSH alias and a host with enough headroom. Start small and
inspect thermal pressure, available memory and GPU load before scaling up.

```sh
# Client only
.venv/bin/python -m gpubridge.chunks --width 4 --repeats 1

# Five controls, with a persistent SSH stream for this process only
.venv/bin/python -m gpubridge.chunks --host compute-node --directory GPUBridge \
  --width 8 --seed 42 --repeats 5 --json chunks-small.json

# Largest supported volume, one full rotation of all ten modes
.venv/bin/python -m gpubridge.chunks --host compute-node --directory GPUBridge \
  --width 24 --seed 42 --repeats 10 --json chunks-large.json \
  --modes local remote both auto remote-full split50 split75 bulk bulk-delta remote-delta
```

Choose 4–24 columns per edge and 1–12 repetitions. Use `--match` and
`--remote-match` to disambiguate devices. The generated JSON contains hardware
names. Keep it private. These runs are deliberately sequential and include
barriers *between benchmark events* to check every output.

## What changes during the replay

Each 16 × 16 column has two 16-block-high sections. Terrain includes hills,
foliage, buildings, crossing tunnels, holes, torches and lamps. At width 24
the map has 576 columns and 4,718,592 voxels. All modes apply the same edits.

| Event | Action | Dirty columns at width 24 |
| --- | --- | ---: |
| Cold | Populate an empty light cache | 576 |
| Unchanged | Request the same world | 0 |
| Boundary lamp | Place a lamp in a tunnel next to a column boundary | 9 |
| Removal | Remove that lamp and extinguish its light | 9 |
| Roof | Build a 12 × 8 roof across four columns | 16 |
| Skylight | Open a 4 × 4 hole in the roof | 16 |
| Burst | Switch on 64 lamps across the grid | 576 |
| Strip | Replace an edge strip with a second terrain seed | 48 |
| Pending edit | Replace a newly placed lamp with a torch after submission | 9 plus retry |
| Settled | Request the completed map again | 0 |

This models changes in place, including a strip replacement. It omits vertical
world streaming, a moving camera, material-specific directional shapes, fluid
lighting, meshing, gameplay, frame pacing and contention with drawing.

## Compute and invalidation

```mermaid
flowchart LR
    E[Geometry revision] --> I[Find invalid columns]
    I -->|local targets and border| L[Client GPU]
    I -->|compressed updates over SSH| W[Worker geometry cache]
    W --> R[Worker GPU]
    R -->|compressed light| V[Check dependency versions]
    L --> V
    V -->|expired| I
    V -->|current| A[Client GPU atlas]
    A -. read back outside timer .-> C[Compare with full CPU solve]
```

The shader seeds vertical skylight and level 15 lamps or level 14 torches.
Leaves reduce direct skylight by one. Fourteen six-neighbor passes propagate
both channels, losing one level per step. Opaque cells block propagation.
The response packs sky in the low nibble and emitted light in the high nibble.
A positive signal reaches at most 14 blocks horizontally. Consequently a
one-column border suffices, including diagonals. Both GPUs can recompute
part of that border. Each task returns only its assigned columns.

A cache belongs to one linear world history. The key is the version vector of
the column and its clipped 3 × 3 neighborhood. Jobs hold immutable geometry.
The pending edit is released after local GPU submission or a request flush
to SSH. Results with superseded dependencies are discarded and recomputed
before publication. The report records whether the future was still pending
when the edit landed. Cache hits dispatch nothing.

The `chunks/2` stream sends one byte per material for new or heavily changed
columns. Up to 128 edits per known column use offset/material pairs with a
base version. Both peers verify a fingerprint over all required geometry.
Only changed resident columns are uploaded to each computing GPU. Light
replies and geometry are compressed with zlib level 1. In delta modes the
worker XORs a light column against the last reply for that column. The
client reconstructs and verifies its digest before advancing stream history.
A stale reply can be a valid compression reference but cannot enter the
display cache. Both histories reset between replays.

## Controls and scheduling

| Mode | Policy |
| --- | --- |
| `local` | All lighting on the client |
| `remote` | Worker computes all dirty lighting with a geometry cache |
| `remote-full` | Same work, resend every required column and border for each dirty batch |
| `remote-delta` | Same work as remote with incremental light replies |
| `both` | Cost-based split with a required worker share between roughly 25% and 75% |
| `auto` | Use a split only for a predicted saving over 10% |
| `split50`, `split75` | Give the worker 50% or 75% of dirty targets rounded per batch |
| `bulk` | Give the worker half only when at least half the world is dirty |
| `bulk-delta` | Same assignment as bulk with incremental light replies |

Warm-up measures service per active column, five empty round trips and
transfer costs. The scheduler evaluates contiguous spatial partitions,
including each border, and minimizes the slower predicted completion time.
Observed service and overhead update estimates with a weight of 25%. A
new replay starts with the same calibration and empty caches. An empty
round-trip estimate stays fixed for the session.

For a host application, `AsyncReplay.submit` refuses a second event until
`poll` takes the last result. The application must keep its own last complete
display resource and queue or coalesce rejected edits. Waiting for remote
work and device fences belongs on the coordinator thread. The standalone
benchmark uses the blocking coordinator directly. An established auto
session can recover missing work locally on disconnect. An unavailable
worker during benchmark setup or a fallback during comparison invalidates
the trial. There is no game integration.

## Timing and checks

* Wall time sums ten event intervals from applying each edit through cache
  checks, packing, transfer, compute, host merge, retries and fenced client
  GPU publication. Even local results go through host memory. This favors
  neither a zero-copy local renderer nor a direct GPU interconnect.
* Device creation, SSH startup, terrain generation, the CPU reference,
  calibration and validation are outside those intervals. The report
  retains setup, reference and calibration costs. The CPU reference uses
  global arrays with no cache, partitions or column edges. Each event checks
  the full host digest and compares the entire client GPU atlas byte for byte.
* Service time includes device staging, compute and readback. The transport
  residual subtracts worker decode, service and encode durations from the
  request round trip. It includes both directions, SSH, buffering and
  scheduling. It is not a one-way latency measurement. Payload byte counts
  below exclude headers and encryption. Component medians need not sum.
* Metal counters were inconsistent in exploratory runs, so the chunk test
  omits them. Wall times use a monotonic client clock. Concurrent submissions
  do not prove simultaneous kernel execution. A zero overlap bound is
  inconclusive. The useful rate counts only newly valid output voxels.
* Each round moves the first mode to the end. Speedup divides median local
  wall time by median candidate time. Paired wins compare within rounds.
  A faster all-local auto round gives no evidence of a distributed benefit.

## Measured block and sky propagation

Two independent SSH sessions used a Metal client, a discrete Vulkan worker
and Tailscale with Wi-Fi indicated at both ends. Each replay spans all ten
events at width 24. Empty RPC medians were 9.51 and 6.78 ms. Each column of
timings below gives the median of ten rotations in milliseconds. Use the
large command above with seeds 42 and 137. No fallback occurred. An earlier
interrupted attempt lost monitoring and is excluded in full.

| Policy | Seed 42 | Seed 137 | Worker requests per replay |
| --- | ---: | ---: | ---: |
| Local | 66.34 | 66.69 | 0 |
| Remote | 600.19 | 599.03 | 9 |
| Forced cost-based split | 202.98 | 220.96 | 9 |
| Auto, entirely local | 61.59 | 60.97 | 0 |
| Remote, full geometry | 687.52 | 682.44 | 9 |
| Send 50% | 383.27 | 402.42 | 9 |
| Send 75% | 476.35 | 476.59 | 9 |
| Bulk only | 244.85 | 240.35 | 2 |
| Bulk with light deltas | 281.07 | 265.24 | 2 |
| Remote with light deltas | 525.85 | 596.86 | 9 |

No forced split beat local in a paired round. On seed 42, local throughput
was 155.47 million useful voxels/s, remote 17.18 and the cost-based split
50.83. That split assigned 952 target columns to the client and 316 to the
worker including retries. Its median transport residual alone was 83.24 ms.
One boundary lamp took 3.70 ms locally and 12.44 ms split. The burst took
16.42 and 42.26 ms respectively.

Caching reduced geometry from 378,733 to 162,289 compressed bytes on seed 42.
Light deltas reduced remote replies from 682,940 to 373,468 bytes. The
burst reply fell from 318,702 to 45,337 bytes. Byte savings are reliable for
this input. Time savings vary. Bulk deltas actually increased median elapsed
time on both seeds. The two blocks verified 2,000 maps, including 200 edits
while work was pending. Each replay discarded nine stale columns and retried.
These numbers do not estimate frame rate.

## Raycast sky visibility

The optional `--visibility` workload uses the same editable terrain, event
trace, wire format, dependency versions and upload path. It replaces both
propagation channels with a single local sky exposure value per voxel.
The code tests a 17 × 15 grid of 255 slopes in a window above each
non-opaque voxel. Each sample checks the nearest voxel at up to 14 vertical
steps. Solid blocks, lamps and leaves occlude the ray. Torches are transparent.
Space beyond the radius or map is clear. The byte counts unblocked samples.
This is a finite visibility approximation, with no sun direction, bounced
light, surface normals or physically weighted hemisphere integration.

```sh
.venv/bin/python -m gpubridge.chunks --visibility --host compute-node \
  --directory GPUBridge --width 24 --seed 42 --repeats 5 \
  --modes local remote both auto bulk-delta --json sky-42.json
```

Repeat with seed 137 and another output path. Work is submitted in groups of
up to 16 target columns. The sky shader reads a border but traces only targets.
The scheduler prices those targets and can try smaller worker shares in auto
mode. A preliminary version counted border columns as traced work. It stayed
local on seed 42. A forced split then won only 3 of 5 rounds with a 1.04×
median ratio. The next two sessions used the corrected cost model.

Every event checks its complete cache and client atlas against a dense
local GPU reference that solves all columns after each changed snapshot.
The reference bypasses the scheduler and result cache, but shares shader
code. Separately, a scalar CPU implementation checks 32 coordinates per
event, including boundaries, edited locations and random surface cells.
The CPU checks here are sampled. Only the propagation test has a full CPU
reference. Setup, dense reference and calibration took about 2.1 s, 2.2 s
and 0.54 s respectively per session, outside the warm timings.

| Seed | Empty RPC | Local | Remote | Forced split | Auto | Bulk with deltas | Local / auto |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 137 | 7.75 ms | 598.19 ms | 1,280.62 ms | 540.54 ms | 486.22 ms | 595.83 ms | 1.23× |
| 42 | 7.12 ms | 602.82 ms | 1,238.84 ms | 527.85 ms | 471.43 ms | 600.47 ms | 1.28× |

These are median ten-event times on a Metal client and Vulkan worker over
Tailscale, with Wi-Fi indicated at both endpoints. Auto beat its paired local
time in all ten rounds. It used the worker for cold, burst and strip events.
It kept smaller updates local. On seed 42, the median cold event fell from
266.77 to 199.12 ms and the burst from 254.37 to 197.92 ms. A boundary lamp
went from 8.76 to 8.91 ms. This favors background sky caches with slack.
The trace deliberately includes two world-wide invalidations. Real sessions
dominated by small edits could see little benefit.

See the [per-round timing and traffic data](chunk-trials.csv) for the two
propagation sessions, preliminary sky session and both corrected sky sessions.
There is no localhost simulation in those measurements. They cannot establish
game speed, image quality, competition with a renderer or a safe frame budget.
