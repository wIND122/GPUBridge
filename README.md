# GPUBridge

GPUBridge splits lighting work between a local GPU and a second computer
over SSH. Both run the same WGSL shaders through wgpu-native. Try a procedural
sky visibility bake or replay edits to a voxel world with real geometry
transfers, cache invalidation and a client-side light atlas.

**Prototype status** · Metal and Vulkan · one local device and one SSH worker ·
three standalone lighting workloads · no Minecraft changes or FPS claims

![A 256 by 256 visibility bake showing the shadows of nine pavilion bays](docs/visibility.png)

Each pixel stores the fraction of unblocked rays under a perforated canopy.
The benchmark compares integer ray counts before converting them to grayscale.

## Try it locally

Use Python 3.11+ on a little-endian host with a working Metal or Vulkan driver.
The examples use a POSIX shell and Python 3.12. Run from the checkout root.

```sh
git clone https://github.com/wIND122/GPUBridge.git
cd GPUBridge
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m gpubridge discover
.venv/bin/python -m gpubridge bench --side 128 --rays 1024 --repeats 3
.venv/bin/python -m gpubridge.chunks --width 8 --seed 42 --repeats 3
```

With [uv](https://docs.astral.sh/uv/), replace the two environment setup commands
with `uv sync --frozen --python 3.12` to reproduce the locked dependencies.
Discovery lists compatible devices and compute limits. A discrete GPU is
preferred. Use `--match` and `--remote-match` to select by device name. Normal
benchmarks refuse CPU adapters.

## Use both computers

Repeat the installation at the **same revision** on a Linux or macOS worker.
The worker needs a POSIX shell and a Python environment named `.venv` in its
checkout. Confirm SSH access and the server host key independently. Substitute
your trusted SSH alias for `compute-node`. The directory is relative to that
account's login directory unless absolute.

```sh
ssh compute-node 'cd GPUBridge && .venv/bin/python -m gpubridge discover'
.venv/bin/python -m gpubridge bench --host compute-node --directory GPUBridge \
  --side 256 --rays 4096 --repeats 9 --json trial.json --image light.pgm
```

This launches one temporary worker, warms up both devices, measures link
costs, then rotates through local, remote and combined modes. A lost worker
invalidates a comparison. For a live cache use `--mode auto`, which can keep
the whole job local or recover a lost partition. Standalone `--mode remote`
needs no local GPU for the procedural bake. Run `bench --help` for bounds and switches.

## Replay voxel lighting

```sh
.venv/bin/python -m gpubridge.chunks --host compute-node --directory GPUBridge \
  --width 8 --seed 42 --repeats 5 --json chunks.json
```

The [chunk benchmark](docs/chunks.md) places and removes a boundary lamp,
changes a roof, streams new columns and edits a light while work is pending.
Every event is checked against an independent CPU solve and the client GPU's
resident atlas. Even remote-only lighting needs a local GPU to publish the atlas.
On the tested tailnet, keeping block-light propagation local was faster
than every forced split. Adding `--visibility` selects a different workload
that casts rays through transferred geometry. On two seeds its automatic
schedule beat local by 1.23× and 1.28× over a full ten-event replay. Large
bakes accounted for the gains. The [results and limits](docs/chunks.md#raycast-sky-visibility)
explain what was measured and how to repeat it.

## How the procedural bake works

```mermaid
flowchart LR
    App[Render loop] -->|try submit| Q[One outstanding bake]
    Q --> C[Background coordinator]
    C -->|prefix| L[Local GPU]
    C -->|SSH stdio| W[Worker]
    W --> R[Remote GPU]
    R -->|16-bit counts| W
    W -->|reply| M[Merge by texel index]
    L --> M
    C -. retry missing suffix .-> L
    M -->|poll ready map| App
```

The scheduler balances predicted finish times using device service time, round
trip and bytes returned. It updates the estimates after each job. See
[design and prior art](docs/design.md) and [measurements](docs/benchmarks.md).

## Nonblocking API

Construct the client once outside the draw loop. Submit only when the cache is
dirty. `submit()` returns false while a request or unread result is outstanding.
`poll()` returns immediately and forwards background failures. Leave the old
cache in use while a result is pending.

```python
from gpubridge.client import AsyncBaker
from gpubridge.remote import Remote, command
from gpubridge.scene import Scene

baker = AsyncBaker(Scene(256, 4096),
                   lambda: Remote(command("compute-node", "GPUBridge")))
baker.submit()

# Each frame, on the same thread that calls submit()
ready = baker.poll()
if ready is not None:
    latest_counts = ready.data  # row-major little-endian uint32

# At shutdown
baker.close()
```

The sample uses Python threads and a single immutable scene per client. Graphics
API resource upload and frame pacing are the host application's responsibility.
A busy local GPU can still slow drawing. No shared GPU memory, transparent game
acceleration, inbound listener or remote shader upload is involved.

## Project notes

* [Benchmark method and results](docs/benchmarks.md)
* [Chunk lighting, cache behavior and forced splits](docs/chunks.md)
* [Fabric and mcopt feasibility](docs/minecraft.md)
* [Development roadmap](docs/roadmap.md)
* [Contributing and tests](CONTRIBUTING.md) · [Security](SECURITY.md) · [MIT license](LICENSE)
