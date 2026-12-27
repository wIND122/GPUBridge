# Choosing a unit of work

An application submits a lighting bake and continues drawing its last valid cache.
Each GPU evaluates independent texels of the same deterministic scene. The
protocol sends coordinates and sampling parameters. Only completed light values
come back. Scene edits, shader uploads and command forwarding are out of scope
for this first experiment.

## Prior art

| System | Relevant observation | Decision |
| --- | --- | --- |
| [GVirtuS](https://github.com/gvirtus/GVirtuS) | CUDA calls can be forwarded to a separate backend. | Work above that boundary. One coarse task can run on different APIs and can be recomputed after a disconnect. |
| [OSPRay](https://www.ospray.org/documentation.html) | The MPI distributed renderer can divide a frame among participants with replicated scene data. | Keep scene generation identical on both machines. Measure the return path explicitly. |
| [StarPU](https://starpu.gitlabpages.inria.fr/features.html) | Its schedulers use performance models and data locality to assign heterogeneous tasks. | Estimate completion time from actual warm runs, round trips and payload cost. Avoid a fixed equal split. |

## Language and backend decision

* [Rust wgpu](https://github.com/gfx-rs/wgpu) exposes compute pipelines and
  translates WGSL to native shader languages through Naga. Direct Rust is the
  preferred candidate for a future low-overhead library with a small C ABI.
* C++ with [Dawn](https://dawn.googlesource.com/dawn/) or wgpu-native would
  fit an Objective-C++ or JNI host. Direct Metal plus Vulkan would require two
  sets of resource, synchronization and shader code. A native build on each
  target adds complexity before we know whether the network is viable.
* For the benchmark use [wgpu-py](https://pypi.org/project/wgpu/) wheels over
  Rust wgpu-native. Python handles dispatch and measurement. GPU work stays in
  the shader. Wall time includes Python, staging and driver costs. There is no
  claim of a language speed advantage.
* [CUDA 13 removed offline compilation for Maxwell](https://docs.nvidia.com/cuda/cuda-features-archive/index.html).
  Vulkan supports a wider range of candidate workers. A CUDA backend would need
  its own implementation, toolchain qualification and output-equivalence tests.
  Add one only if measurement justifies the extra maintenance.

## Network and trust

Launch one short-lived worker over a preconfigured OpenSSH connection. The
transport authenticates both endpoints and encrypts the byte stream. The same
protocol works wherever SSH is routed, including a tailnet, Ethernet or IP over
Thunderbolt. A cable does not combine device memory or remove dispatch costs.
Both endpoints must trust each other. No new port, discovery broadcast or
daemon is needed.
