# Development roadmap

| Stage | Work | Evidence needed to advance |
| --- | --- | --- |
| 0.1 · prototype | Metal and Vulkan visibility bake, SSH transport, calibration, fallback and reproducible comparisons | Exact device agreement, CPU fixtures and a controlled disconnect. See [measurements](benchmarks.md). |
| Link characterization | Repeat on independently verified Ethernet and Thunderbolt IP paths, sample burst loss and cold starts | Multiple balanced runs, distributions and latency crossover by scene size |
| Cache replay | [Implemented and measured](chunks.md) geometry and lighting deltas, dependency revisions, stale-result rejection, publication and single-job backpressure. Forced splitting lost to local on the tested route. | Recheck after profiling worker overhead. Evaluate deadlines, priorities and distant visibility probes outside the game. Require lower end-to-end cost at equal quality across independent sessions. |
| Sky visibility | [Measured](chunks.md#raycast-sky-visibility) a gain over local for a synthetic trace containing two world-wide updates | Recheck under representative edits, missed deadlines and competition with local rendering |
| Host integration | Evaluate a Rust wgpu library with a small C ABI and nonblocking polling. Prototype native staging outside the game. | No waits in the draw loop, bounded queue and stable p99 frame times |
| Optional Fabric experiment | Pin compatible Fabric and mcopt revisions and prototype one cache consumer | Controlled frame-time comparisons and visual review with a kill switch |
| Additional devices | Multiple SSH workers, explicit local GPU budgets and a qualified CUDA path where useful | Measured benefit over the best single backend including data transfers |

Open questions include how local compute competes with drawing, when to stop
sending updates on a variable link and whether staging dominates once the
synthetic scene is replaced. Benchmark negative results alongside wins.
