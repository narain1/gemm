#pragma once

#include <cstddef>
#include <cstdint>

namespace m5_gemm {

struct CpuInfo {
  bool arm64 = false;
  bool neon = false;
  unsigned logical_threads = 1;
  char brand[256] = {};
};

CpuInfo cpu_info();

bool metal_available();

struct fp16 {
  std::uint16_t bits = 0;

  fp16() = default;
  explicit fp16(float value);

  static fp16 from_bits(std::uint16_t raw) {
    fp16 value;
    value.bits = raw;
    return value;
  }

  float to_float() const;
  explicit operator float() const { return to_float(); }
};

struct bf16 {
  std::uint16_t bits = 0;

  bf16() = default;
  explicit bf16(float value);

  static bf16 from_bits(std::uint16_t raw) {
    bf16 value;
    value.bits = raw;
    return value;
  }

  float to_float() const;
  explicit operator float() const { return to_float(); }
};

// Row-major SGEMM on the Apple GPU through Metal. The implementation follows
// tinygrad's Metal path: compile a Metal source string at runtime, create a
// compute pipeline, allocate shared MTLBuffers, dispatch, wait, and use GPU
// timestamps for elapsed time. Handles arbitrary row-major dimensions by padding
// dispatches to the 64x64x16 simdgroup-matrix tile shape internally. Returns
// false if Metal is unavailable or command submission fails.
bool sgemm_metal(int m, int n, int k,
                 float alpha,
                 const float* A, int lda,
                 const float* B, int ldb,
                 float beta,
                 float* C, int ldc,
                 double* gpu_seconds = nullptr);

// Row-major fp16 GEMM on the Apple GPU through Metal. Accumulates in fp32 and
// rounds the final C values to fp16.
bool fp16_gemm_metal(int m, int n, int k,
                     float alpha,
                     const fp16* A, int lda,
                     const fp16* B, int ldb,
                     float beta,
                     fp16* C, int ldc,
                     double* gpu_seconds = nullptr);

// Row-major bf16 GEMM on the Apple GPU through Metal. Accumulates in fp32 and
// rounds the final C values to bf16.
bool bf16_gemm_metal(int m, int n, int k,
                     float alpha,
                     const bf16* A, int lda,
                     const bf16* B, int ldb,
                     float beta,
                     bf16* C, int ldc,
                     double* gpu_seconds = nullptr);

// Row-major fp32 Flash Attention forward on the Apple GPU through Metal:
//   O = softmax(scale * Q * K^T) * V
// Q/O layout: [batch, heads, seq_q, head_dim]
// K/V layout: [batch, heads, seq_k, head_dim]
// The implementation computes each query row in one threadgroup using online
// softmax, so it never materializes the seq_q x seq_k score matrix. head_dim
// must be <= 128.
bool flash_attention_metal(int batch, int heads,
                           int seq_q, int seq_k, int head_dim,
                           const float* Q,
                           const float* K,
                           const float* V,
                           float* O,
                           float scale,
                           bool causal = false,
                           double* gpu_seconds = nullptr);

// Row-major CPU fallback SGEMM:
//   C[m, n] = alpha * A[m, k] * B[k, n] + beta * C[m, n]
// lda/ldb/ldc are element strides between consecutive rows.
void sgemm_cpu(int m, int n, int k,
               float alpha,
               const float* A, int lda,
               const float* B, int ldb,
               float beta,
               float* C, int ldc,
               int num_threads = 0);

// Row-major CPU fp16 GEMM. A, B, and C are stored as fp16; accumulation is fp32.
void fp16_gemm_cpu(int m, int n, int k,
                   float alpha,
                   const fp16* A, int lda,
                   const fp16* B, int ldb,
                   float beta,
                   fp16* C, int ldc,
                   int num_threads = 0);

// Row-major CPU bf16 GEMM. A, B, and C are stored as bf16; accumulation is fp32.
void bf16_gemm_cpu(int m, int n, int k,
                   float alpha,
                   const bf16* A, int lda,
                   const bf16* B, int ldb,
                   float beta,
                   bf16* C, int ldc,
                   int num_threads = 0);

// Convenience wrapper: use Metal when supported, otherwise use the CPU path.
void sgemm(int m, int n, int k,
           float alpha,
           const float* A, int lda,
           const float* B, int ldb,
           float beta,
           float* C, int ldc,
           int num_threads = 0);

void fp16_gemm(int m, int n, int k,
               float alpha,
               const fp16* A, int lda,
               const fp16* B, int ldb,
               float beta,
               fp16* C, int ldc,
               int num_threads = 0);

void bf16_gemm(int m, int n, int k,
               float alpha,
               const bf16* A, int lda,
               const bf16* B, int ldb,
               float beta,
               bf16* C, int ldc,
               int num_threads = 0);

}  // namespace m5_gemm
