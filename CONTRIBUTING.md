# Contributing to GPUBridge

Open an issue for a proposed backend or protocol change before writing a large
patch. Keep changes small and describe both the performance hypothesis and a
way to disprove it. Add regression tests and document changed assumptions.

From the repository root with Python 3.12 and uv, run

```sh
uv sync --frozen
uvx ruff@0.17.8 check gpubridge tests
uvx ruff@0.17.8 format --check gpubridge tests
.venv/bin/python -m unittest discover -s tests -v
GPUBRIDGE_TEST_GPU=1 .venv/bin/python -m unittest discover -s tests -v
```

The first suite needs no physical GPU. The final command explicitly enables
hardware shader and subprocess tests. On Linux, set
`GPUBRIDGE_TEST_GPU=software` to allow a software Vulkan implementation for
correctness tests. Software results never establish hardware performance.

For performance changes follow [the procedural benchmark method](docs/benchmarks.md)
or [the chunk replay protocol](docs/chunks.md).
Keep negative runs, compare the same sample budget and report setup separately.
Do not put host aliases, personal device identifiers, private paths, raw JSON,
credentials or SSH configuration in patches. Submissions use the project's
[MIT license](LICENSE).
