# Reproducible benchmarks

`python benchmarks/stack_backend_benchmark.py --frames 8 --height 256 --width 256`
measures the same mean stack on CPU, CuPy (when a CUDA device is available),
and the native extension (when it is importable). It records environment,
backend availability, elapsed time, and output checksum in JSON.

Missing CUDA, Visual Studio, CMake, or the native extension is reported as
`unavailable`; it is never represented as a speedup or a completed benchmark.
