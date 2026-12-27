# Benchmark method

This page covers the procedural bake. The [voxel replay](chunks.md) measures
geometry, cache updates and client publication separately. Later chunk trials
found inconsistent Metal timestamp counters. Treat historical Metal pass
durations and overlap estimates below as unverified. Wall times were measured
independently.

## What the experiment measures

A pixel covers a point on a tiled pavilion floor. For each of its directions
the shader checks up to 16 height slices for pillars, cornices and canopy
occlusion. Sixty-four lanes reduce each workgroup to an exact visibility
count. The two endpoints generate the scene from the same shader, seed, side
and sample count. The experiment sends **no world geometry**. This is a
favorable case for offload.

Use a quiet system, consistent power source, stable temperatures and the same
source revision. Keep both computers' memory, GPU use and thermal pressure
under observation. Begin with the small trial. Stop on competing work or
sustained pressure. These commands assume the [README setup](../README.md).

```sh
.venv/bin/python -m gpubridge bench --host compute-node --side 128 --rays 1024 \
  --seed 42 --repeats 6 --json small.json
.venv/bin/python -m gpubridge bench --host compute-node --side 256 --rays 4096 \
  --seed 42 --repeats 9 --json large.json --image large.pgm
```

Run another complete block on each route. Verify the actual SSH path before
labeling it Ethernet or Thunderbolt. A cable alone does not select a route.
Record backend, driver, runtime, power, link type and background activity
privately. Inspect output before sharing. The program writes adapter names to
JSON. Keep timings from different protocols separate.

## Allocation

Let N be texels, L and R measured device service milliseconds per texel, T the
median of five empty round trips, and B the incremental transfer time per texel
estimated from three full-size probes. With k texels on the worker, the
predicted elapsed time is the larger of (N − k)L and T + k(R + B).

```text
k = round((N * L - T) / (L + R + B))
```

After warm-up, observed service and incremental overhead update the estimates
with a 25% weight on new values. The model learns between jobs. Each job has
one contiguous partition per GPU, avoiding repeated network round trips. Both
sides subdivide work into dispatches capped at 8,192 texels and 16,777,216 rays.
Forced combined mode reserves a minimum slice on each device. Auto mode drops
the worker when its predicted share falls below the minimum. The initial RTT
estimate is fixed for the session, so temporary latency spikes can bias B.

## Field measurements

One Metal client and one discrete Vulkan worker communicated over SSH on a
tailnet. Protocol 2 used two bytes per count. All trials used seed 42. The
table reports medians of warm end-to-end trials. Timings refer to the bake
alone. Device identifiers, addresses and raw logs are omitted.

| Scene | Runs per mode | Local | Remote | Combined | Local / combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128² × 1,024 rays | 6 | 21.17 ms | 46.39 ms | 29.16 ms | 0.73× |
| 256² × 4,096 rays | 9 | 186.69 ms | 359.89 ms | 148.05 ms | 1.26× |

For the large job, local throughput was 1,438 million rays/s, remote 746 and
combined 1,813. The median empty round trip was 26.54 ms. Combined wall time
ranged from 125.16 to 230.94 ms, with a median absolute deviation of 17.10 ms.
Eight of nine combined trials beat their paired local time. No samples were
discarded. This single session cannot establish a typical speedup.

| Large job | Local GPU pass sum | Worker GPU pass sum | Worker service | Transport residual |
| --- | ---: | ---: | ---: | ---: |
| Local | 121.14 ms | — | — | — |
| Remote | — | 205.05 ms | 214.59 ms | 145.23 ms |
| Combined | 80.73 ms | 73.15 ms | 76.31 ms | 58.57 ms |

Columns are medians computed independently. Local and remote execution overlap.
The median lower bound on overlapping GPU time was 13.64 ms in the large
combined case. The small scene had no positive overlap bound. Low latency and
fast GPU service are different things.

## Reading the report

* `setup_ms` covers device and shader initialization, SSH startup and calibration.
  These one-time costs are excluded from warm speedup and matter for one-off work.
* `wall_ms` spans scheduling through assembled host bytes. Validation, saving
  and renderer upload are outside it. The CLI rotates execution order each
  repetition to distribute warm-up and order effects. Choose multiples of three.
* `service_ms` spans encoding, submission, compute, mapping and readback on
  that host. `gpu_ms` sums compute pass timestamp pairs when available and
  valid. Missing timing data stays null. The native timestamp period converts
  ticks to nanoseconds. No subtraction across machines' clocks is needed.
* `transport_ms` is remote request elapsed minus worker service. It includes
  both directions, packing, SSH, scheduling and decoding. It cannot isolate
  one-way wire time. `payload_bytes` excludes headers and encryption overhead.
* `gpu_overlap_lower_bound_ms` is max(0, sum of GPU durations − wall time)
  when both readings exist. It assumes valid timestamp durations. Zero is
  inconclusive. The analogous service bound includes host work.
* Speedup divides median local wall time by each mode's median. Below one
  means slower. Throughput counts requested rays including early occlusion.
* Each output is compared byte-for-byte against the first. A scalar CPU
  implementation independently checks up to eleven deterministic positions.
  The entire small test fixtures are verified in the GPU tests. The SHA-256
  digest covers the raw little-endian 32-bit counts before display conversion.

The large fixture's output digest was
`4df536485310fb844f882a906c27e33388122b68b2045979504f5bb8ffa52065`.
Additional costs in a real renderer include changing geometry, invalidation,
upload, competition with local drawing and results that expire before use.

## Maximum procedural workload

```sh
.venv/bin/python -m gpubridge bench --host compute-node --side 512 --rays 8192 \
  --seed 42 --repeats 9 --json max.json
```

Each bake requests 2,147,483,648 rays. Two later sessions used the same
Metal and Vulkan paths, Tailscale and independently measured wall time.
The first session's route checks differed. The second indicated Wi-Fi
at both ends. All values are medians, with nine trials per mode per session.

| Session | Empty RPC | Local | Remote | Combined | Speedup | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Route uncertain | 6.41 ms | 1,180.84 ms | 1,828.33 ms | 749.72 ms | 1.58× | 9/9 |
| Stable route checks | 7.19 ms | 1,195.51 ms | 1,853.63 ms | 752.67 ms | 1.59× | 9/9 |

The second session delivered 2,853 million requested rays/s combined.
Its median worker share was 105,010 of 262,144 pixels. The median lower
bound on **service** overlap was 666.96 ms, including host staging.
No Metal pass timings were used. All 54 maps had the same digest and each
session checked 11 points against the scalar reference. The digest was
`d552e0cea198ea67c159ae604277f4c8efd4824068726eaed412c9bc960a51fb`.
The scene is generated at each end. See [chunk measurements](chunks.md)
for the cost of moving editable geometry.
