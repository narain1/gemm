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