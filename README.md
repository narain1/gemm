# m5_gemm

A compact C++20 matrix-compute library optimized for Apple Silicon. It provides
threaded CPU GEMM kernels, Metal GPU kernels, and a benchmark with correctness
checks.

## Features

- Row-major `fp32`, `fp16`, and `bf16` GEMM
- Automatic Metal dispatch with a CPU fallback
- ARM64 NEON CPU microkernel with multithreading
- Metal Flash Attention with online softmax
- Arbitrary GEMM dimensions and row strides
- GPU timestamp and GFLOP/s reporting

Low-precision GEMM stores inputs and outputs in `fp16` or `bf16` and
accumulates in `fp32`. Flash Attention currently supports `fp32`, requires
Metal, and limits the head dimension to 128.

## How It Works

- CPU: B is packed once into 12-column panels and A into 6-row panels (converted to
  `fp32` for the low-precision types). An inline-assembly AArch64 NEON microkernel
  computes each 6x12 tile of C. Threads split the row panels with `std::thread`, and
  problems under 2M multiply-adds run on a single thread. Non-ARM64 targets use a scalar
  kernel.
- Metal `fp32`: the Metal source is compiled at runtime with
  `newLibraryWithSource`. The kernel uses 64x64 threadgroup tiles with a K step of 16,
  staged through threadgroup memory, and four simdgroups that each accumulate a 4x4
  grid of `simdgroup_float8x8` tiles. Inputs are copied into buffers padded to the
  tile shape.
- Metal `fp16`/`bf16`: one thread per output element, accumulating in `fp32`.
- Flash Attention: one threadgroup of 256 threads per query row. Each Q.K dot product
  is reduced in threadgroup memory, and a running max and sum (online softmax) rescale
  the output accumulator.
- GPU times come from `MTLCommandBuffer` `GPUStartTime`/`GPUEndTime`. CPU times are
  wall-clock (`std::chrono::steady_clock`).

## Requirements

- CMake 3.20 or newer
- A C++20 compiler
- macOS with Xcode Command Line Tools for Metal acceleration

The CPU implementation has a scalar fallback on non-ARM64 targets. The current
CMake project enables Objective-C++, so non-Apple builds also need an
Objective-C++ compiler or a small CMake adjustment.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

This creates the static library `m5_gemm` and the `m5_gemm_bench` executable.

On a non-Apple machine without an Objective-C++ compiler, the CPU path can be built
directly:

```sh
g++ -std=c++20 -O3 -pthread m5_gemm.cpp bench.cpp -o m5_gemm_bench
```

## Benchmark

Run the default 1024 x 1024 x 1024 `fp32` GEMM on Metal:

```sh
./build/m5_gemm_bench
```

Select dimensions, data type, and backend:

```sh
./build/m5_gemm_bench --m 512 --n 768 --k 256 --dtype fp16 --backend metal
./build/m5_gemm_bench --dim 512 --dtype bf16 --backend cpu --threads 8
```

GEMM options:

| Option | Default | Values |
| --- | ---: | --- |
| `--m`, `--n`, `--k` | `1024` | Individual matrix dimensions |
| `--dim` | `1024` | Sets dimensions not specified individually |
| `--dtype` | `fp32` | `fp32`, `fp16`, or `bf16` |
| `--backend` | `metal` | `metal` or `cpu`; `auto` is available for dispatch checks |
| `--threads` | automatic | CPU worker count; `0` selects automatically |
| `--trials` | `5` | Number of timed runs |

For `auto`, the library attempts Metal first and falls back to the CPU, but the
benchmark harness does not collect timing for this mode. Small problems
(dimensions up to 256) are checked against a scalar reference before timing.

Output format (one line per timed trial, then the best trial; `max_abs_error`
appears only when the reference check ran):

```text
CPU: <brand string>
ARM64=1 NEON=1 logical_threads=<n> Metal=1
Problem: gemm <m>x<n>x<k> trials=<t> backend=<backend> dtype=<dtype>
max_abs_error=<value>
trial 0: <ms> ms, <GFLOP/s> GFLOP/s
...
best: <ms> ms, <GFLOP/s> GFLOP/s
```

GFLOP/s is `2*m*n*k / seconds`. The warm-up run is not timed. The harness exits
with status 1 if validation fails (tolerance `2e-3` for `fp32`, `2e-2` for `fp16`,
`1.5e-1` for `bf16`, `2e-3` for Flash Attention) or if the requested backend is
unavailable.

Run Flash Attention:

```sh
./build/m5_gemm_bench --op flash --batch 1 --heads 8 --seq 1024 --head-dim 64
./build/m5_gemm_bench --op flash --seq-q 128 --seq-k 256 --causal --trials 10
```

Flash Attention options are `--batch`, `--heads`, `--seq`, `--seq-q`,
`--seq-k`, `--head-dim`, `--trials`, and `--causal`. It computes
`softmax(scale * Q * K^T) * V` without materializing the full score matrix.

## Library Usage

Include `m5_gemm.h` and link the `m5_gemm` CMake target:

```cpp
#include "m5_gemm.h"

#include <vector>

int main() {
  const int m = 2;
  const int n = 4;
  const int k = 3;

  std::vector<float> a(m * k, 1.0f);
  std::vector<float> b(k * n, 2.0f);
  std::vector<float> c(m * n, 0.0f);

  m5_gemm::sgemm(m, n, k,
                 1.0f, a.data(), k,
                 b.data(), n,
                 0.0f, c.data(), n);
}
```

All GEMM functions implement

```text
C[m, n] = alpha * A[m, k] * B[k, n] + beta * C[m, n]
```

Matrices are row-major. `lda`, `ldb`, and `ldc` are element strides between
consecutive rows. Use the `_cpu` or `_metal` entry points to force a backend;
the backend-neutral functions try Metal and otherwise execute on the CPU.

The public API also exposes `m5_gemm::fp16`, `m5_gemm::bf16`, `cpu_info()`,
and `metal_available()`.

## File Layout

| File | Contents |
| --- | --- |
| `m5_gemm.h` | Public API: GEMM entry points, `fp16`/`bf16` types, `cpu_info()`, `metal_available()` |
| `m5_gemm.cpp` | CPU packing and NEON microkernel, threading, Metal kernel source and host dispatch |
| `bench.cpp` | Benchmark and correctness harness for GEMM and Flash Attention |
| `CMakeLists.txt` | Builds the `m5_gemm` static library and `m5_gemm_bench` |
