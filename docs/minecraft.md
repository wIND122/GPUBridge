# Fabric and mcopt feasibility

**Research only.** No game or mod has been altered. A win on a procedural
lighting bake justifies studying cache traffic. It does not show that a game
would run faster.

The [standalone chunk replay](chunks.md) measures both directions of transfer,
invalidation and publication to a client GPU. Ordinary propagation lost to
local lighting. A separate [cached sky visibility workload](chunks.md#raycast-sky-visibility)
won on two synthetic seeds. Test representative edit frequencies, contention
with local drawing, frame pacing and quality outside the game before proposing
any opt-in experiment. No inference about Minecraft FPS follows from these runs.

## Integration surfaces

[Fabric's world rendering guide](https://docs.fabricmc.net/develop/rendering/world)
separates extraction of world state from drawing. Copy a bounded immutable
description during extraction. Only consume completed resources during drawing.
Never access live world objects from an asynchronous worker.

[mcopt](https://github.com/noahdunnagan/mcopt) uses Fabric Loader and supplies a
native Metal backend. A Fabric overlay cannot be assumed to replace terrain
lighting. These are source landmarks at a reviewed revision, with no promise
of a stable plugin API.

* [MetalBackend](https://github.com/noahdunnagan/mcopt/blob/7b1d0fb49b4aa03f0a8ebd31a42f93c5fa1cbc6c/metal/src/main/java/mcopt/metal/MetalBackend.java)
  creates the device. Keep device ownership and presentation local.
* [LightSnapshots](https://github.com/noahdunnagan/mcopt/blob/7b1d0fb49b4aa03f0a8ebd31a42f93c5fa1cbc6c/metal/src/main/java/mcopt/metal/chunk/LightSnapshots.java)
  concerns section data sharing. A copied geometry or occupancy delta would
  still need a separately designed export and invalidation format.
* [OwnTerrain](https://github.com/noahdunnagan/mcopt/blob/7b1d0fb49b4aa03f0a8ebd31a42f93c5fa1cbc6c/metal/src/main/java/mcopt/metal/own/OwnTerrain.java)
  and its [terrain shader](https://github.com/noahdunnagan/mcopt/blob/7b1d0fb49b4aa03f0a8ebd31a42f93c5fa1cbc6c/metal/src/main/resources/mcopt/own/terrain.metal)
  suggest where an optional visibility atlas could be consumed in a versioned
  integration. Confirm the active rendering path first.

## Candidate experiment

1. Replay synthetic chunk edits outside the game. Compare local and remote
   ambient visibility, long-lived skylight probes and low-frequency distant
   shadow tiles with realistic deltas, bytes uploaded and cache deadlines.
2. Key each cache entry by session, dimension, section, geometry version,
   neighbor versions, light direction bucket and shader revision. Send only
   agreed geometry. World data requires explicit consent.
3. Drop stale results after unload, edits or light changes. Bound in-flight
   memory. Keep the existing lighting as a fallback. Upload ready tiles
   through a rotating staging buffer with nonblocking readiness checks.
4. Proceed to a separate opt-in client experiment only after repeated wins
   with uploads and invalidation included. Keep simulation light levels,
   near-field shadows, frame-dependent occlusion, camera transforms and
   presentation local.

Measure median, p95 and p99 frame time, visible artifacts, cache hit rate,
expired work and energy under matched scenes. Compare an unchanged build,
the local cache and a distributed cache at equal visual quality. A 60 Hz
frame lasts about 16.7 ms. Even an empty round trip in our test exceeded
that budget, so a synchronous remote dependency would be a poor design.
