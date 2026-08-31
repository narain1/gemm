#include "m5_gemm.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <Foundation/Foundation.h>
#include <Metal/Metal.h>
#include <sys/sysctl.h>
#endif

namespace m5_gemm {
namespace {

constexpr int MR = 6;
constexpr int NR = 12;

int ceil_div(int x, int y) { return (x + y - 1) / y; }

std::uint32_t float_to_bits(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float bits_to_float(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::uint16_t float_to_fp16_bits(float value) {
  const std::uint32_t bits = float_to_bits(value);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t exponent = (bits >> 23) & 0xffu;
  const std::uint32_t mantissa = bits & 0x007fffffu;

  if (exponent == 0xffu) {
    if (mantissa == 0) return static_cast<std::uint16_t>(sign | 0x7c00u);
    std::uint16_t payload = static_cast<std::uint16_t>(mantissa >> 13);
    if (payload == 0) payload = 1;
    return static_cast<std::uint16_t>(sign | 0x7c00u | 0x0200u | payload);
  }

  const int half_exponent = static_cast<int>(exponent) - 127 + 15;
  if (half_exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);

  if (half_exponent <= 0) {
    if (half_exponent < -10) return sign;
    std::uint32_t significand = mantissa | 0x00800000u;
    const int shift = 14 - half_exponent;
    std::uint32_t half_mantissa = significand >> shift;
    const std::uint32_t remainder = significand & ((1u << shift) - 1u);
    const std::uint32_t halfway = 1u << (shift - 1);
    if (remainder > halfway || (remainder == halfway && (half_mantissa & 1u))) {
      ++half_mantissa;
    }
    return static_cast<std::uint16_t>(sign | half_mantissa);
  }

  std::uint32_t half_mantissa = mantissa >> 13;
  const std::uint32_t remainder = mantissa & 0x00001fffu;
  if (remainder > 0x00001000u || (remainder == 0x00001000u && (half_mantissa & 1u))) {
    ++half_mantissa;
    if (half_mantissa == 0x0400u) {
      half_mantissa = 0;
      if (half_exponent + 1 >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
      return static_cast<std::uint16_t>(sign | ((half_exponent + 1) << 10));
    }
  }

  return static_cast<std::uint16_t>(sign | (half_exponent << 10) | half_mantissa);
}

float fp16_bits_to_float(std::uint16_t value) {
  const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
  std::uint32_t exponent = (value >> 10) & 0x1fu;
  std::uint32_t mantissa = value & 0x03ffu;

  if (exponent == 0) {
    if (mantissa == 0) return bits_to_float(sign);
    int exp = -14;
    while ((mantissa & 0x0400u) == 0) {
      mantissa <<= 1;
      --exp;
    }
    mantissa &= 0x03ffu;
    return bits_to_float(sign | (static_cast<std::uint32_t>(exp + 127) << 23) |
                         (mantissa << 13));
  }

  if (exponent == 0x1fu) {
    return bits_to_float(sign | 0x7f800000u | (mantissa << 13));
  }

  exponent = exponent - 15 + 127;
  return bits_to_float(sign | (exponent << 23) | (mantissa << 13));
}

std::uint16_t float_to_bf16_bits(float value) {
  const std::uint32_t bits = float_to_bits(value);
  if ((bits & 0x7f800000u) == 0x7f800000u) {
    std::uint16_t top = static_cast<std::uint16_t>(bits >> 16);
    if ((bits & 0x007fffffu) != 0) top |= 0x0040u;
    return top;
  }
  const std::uint32_t rounded = bits + 0x00007fffu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(rounded >> 16);
}

float bf16_bits_to_float(std::uint16_t value) {
  return bits_to_float(static_cast<std::uint32_t>(value) << 16);
}

float load_scalar(float value) { return value; }
float load_scalar(fp16 value) { return value.to_float(); }
float load_scalar(bf16 value) { return value.to_float(); }

void store_scalar(float value, float* dst) { *dst = value; }
void store_scalar(float value, fp16* dst) { *dst = fp16(value); }
void store_scalar(float value, bf16* dst) { *dst = bf16(value); }

template <typename Scalar>
void scale_matrix(int m, int n, float beta, Scalar* C, int ldc) {
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      const std::size_t idx = static_cast<std::size_t>(r) * ldc + c;
      store_scalar(beta * load_scalar(C[idx]), C + idx);
    }
  }
}

static_assert(sizeof(fp16) == sizeof(std::uint16_t));
static_assert(sizeof(bf16) == sizeof(std::uint16_t));

void pack_a_panel(int rows, int k, const float* A, int lda, float* packed) {
  for (int p = 0; p < k; ++p) {
    for (int r = 0; r < MR; ++r) {
      packed[p * MR + r] = (r < rows) ? A[r * lda + p] : 0.0f;
    }
  }
}

void pack_b_panel(int cols, int k, const float* B, int ldb, float* packed) {
  for (int p = 0; p < k; ++p) {
    for (int c = 0; c < NR; ++c) {
      packed[p * NR + c] = (c < cols) ? B[p * ldb + c] : 0.0f;
    }
  }
}

template <typename Scalar>
void pack_a_panel_as_float(int rows, int k, const Scalar* A, int lda, float* packed) {
  for (int p = 0; p < k; ++p) {
    for (int r = 0; r < MR; ++r) {
      packed[p * MR + r] = (r < rows) ? load_scalar(A[r * lda + p]) : 0.0f;
    }
  }
}

template <typename Scalar>
void pack_b_panel_as_float(int cols, int k, const Scalar* B, int ldb, float* packed) {
  for (int p = 0; p < k; ++p) {
    for (int c = 0; c < NR; ++c) {
      packed[p * NR + c] = (c < cols) ? load_scalar(B[p * ldb + c]) : 0.0f;
    }
  }
}

void scalar_kernel(int rows, int cols, int k, float alpha,
                   const float* packed_a, const float* packed_b,
                   float beta, float* C, int ldc) {
  float acc[MR][NR] = {};
  for (int p = 0; p < k; ++p) {
    const float* a = packed_a + p * MR;
    const float* b = packed_b + p * NR;
    for (int r = 0; r < MR; ++r) {
      for (int c = 0; c < NR; ++c) acc[r][c] += a[r] * b[c];
    }
  }
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      C[r * ldc + c] = alpha * acc[r][c] + beta * C[r * ldc + c];
    }
  }
}

#if defined(__aarch64__)
void neon_asm_kernel(int rows, int cols, int k, float alpha,
                     const float* packed_a, const float* packed_b,
                     float beta, float* C, int ldc) {
  alignas(64) float acc[MR * NR];
  const float* ap = packed_a;
  const float* bp = packed_b;
  float* out = acc;
  std::uint64_t kc = static_cast<std::uint64_t>(std::max(k, 0));

  asm volatile(
      "movi v10.4s, #0\n"
      "movi v11.4s, #0\n"
      "movi v12.4s, #0\n"
      "movi v13.4s, #0\n"
      "movi v14.4s, #0\n"
      "movi v15.4s, #0\n"
      "movi v16.4s, #0\n"
      "movi v17.4s, #0\n"
      "movi v18.4s, #0\n"
      "movi v19.4s, #0\n"
      "movi v20.4s, #0\n"
      "movi v21.4s, #0\n"
      "movi v22.4s, #0\n"
      "movi v23.4s, #0\n"
      "movi v24.4s, #0\n"
      "movi v25.4s, #0\n"
      "movi v26.4s, #0\n"
      "movi v27.4s, #0\n"
      "cbz %[kc], 2f\n"
      "1:\n"
      "prfm pldl1keep, [%[ap], #192]\n"
      "prfm pldl1keep, [%[bp], #384]\n"
      "ld1 {v0.4s, v1.4s, v2.4s}, [%[bp]], #48\n"
      "ld1 {v3.4s}, [%[ap]], #16\n"
      "ld1 {v4.2s}, [%[ap]], #8\n"
      "fmla v10.4s, v0.4s, v3.s[0]\n"
      "fmla v11.4s, v1.4s, v3.s[0]\n"
      "fmla v12.4s, v2.4s, v3.s[0]\n"
      "fmla v13.4s, v0.4s, v3.s[1]\n"
      "fmla v14.4s, v1.4s, v3.s[1]\n"
      "fmla v15.4s, v2.4s, v3.s[1]\n"
      "fmla v16.4s, v0.4s, v3.s[2]\n"
      "fmla v17.4s, v1.4s, v3.s[2]\n"
      "fmla v18.4s, v2.4s, v3.s[2]\n"
      "fmla v19.4s, v0.4s, v3.s[3]\n"
      "fmla v20.4s, v1.4s, v3.s[3]\n"
      "fmla v21.4s, v2.4s, v3.s[3]\n"
      "fmla v22.4s, v0.4s, v4.s[0]\n"
      "fmla v23.4s, v1.4s, v4.s[0]\n"
      "fmla v24.4s, v2.4s, v4.s[0]\n"
      "fmla v25.4s, v0.4s, v4.s[1]\n"
      "fmla v26.4s, v1.4s, v4.s[1]\n"
      "fmla v27.4s, v2.4s, v4.s[1]\n"
      "subs %[kc], %[kc], #1\n"
      "b.ne 1b\n"
      "2:\n"
      "st1 {v10.4s, v11.4s, v12.4s}, [%[out]], #48\n"
      "st1 {v13.4s, v14.4s, v15.4s}, [%[out]], #48\n"
      "st1 {v16.4s, v17.4s, v18.4s}, [%[out]], #48\n"
      "st1 {v19.4s, v20.4s, v21.4s}, [%[out]], #48\n"
      "st1 {v22.4s, v23.4s, v24.4s}, [%[out]], #48\n"
      "st1 {v25.4s, v26.4s, v27.4s}, [%[out]], #48\n"
      : [ap] "+r"(ap), [bp] "+r"(bp), [kc] "+r"(kc), [out] "+r"(out)
      :
      : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v10", "v11",
        "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
        "v21", "v22", "v23", "v24", "v25", "v26", "v27");

  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      C[r * ldc + c] = alpha * acc[r * NR + c] + beta * C[r * ldc + c];
    }
  }
}
#else
void neon_asm_kernel(int rows, int cols, int k, float alpha,
                     const float* packed_a, const float* packed_b,
                     float beta, float* C, int ldc) {
  scalar_kernel(rows, cols, k, alpha, packed_a, packed_b, beta, C, ldc);
}
#endif

void compute_rows(int row_block_begin, int row_block_end, int m, int n, int k,
                  float alpha, const float* A, int lda,
                  const std::vector<float>& packed_b, float beta,
                  float* C, int ldc) {
  const int n_blocks = ceil_div(n, NR);
  std::vector<float> packed_a(static_cast<std::size_t>(k) * MR);

  for (int ib = row_block_begin; ib < row_block_end; ++ib) {
    const int row0 = ib * MR;
    const int rows = std::min(MR, m - row0);
    pack_a_panel(rows, k, A + row0 * lda, lda, packed_a.data());

    for (int jb = 0; jb < n_blocks; ++jb) {
      const int col0 = jb * NR;
      const int cols = std::min(NR, n - col0);
      const float* bp = packed_b.data() + static_cast<std::size_t>(jb) * k * NR;
      neon_asm_kernel(rows, cols, k, alpha, packed_a.data(), bp, beta,
                      C + row0 * ldc + col0, ldc);
    }
  }
}

template <typename Scalar>
void mixed_precision_kernel(int rows, int cols, int k, float alpha,
                            const float* packed_a, const float* packed_b,
                            float beta, Scalar* C, int ldc) {
  alignas(64) float tile[MR * NR] = {};
  neon_asm_kernel(rows, cols, k, alpha, packed_a, packed_b, 0.0f, tile, NR);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const std::size_t idx = static_cast<std::size_t>(r) * ldc + c;
      store_scalar(tile[r * NR + c] + beta * load_scalar(C[idx]), C + idx);
    }
  }
}

template <typename Scalar>
void compute_rows_lowp(int row_block_begin, int row_block_end, int m, int n, int k,
                       float alpha, const Scalar* A, int lda,
                       const std::vector<float>& packed_b, float beta,
                       Scalar* C, int ldc) {
  const int n_blocks = ceil_div(n, NR);
  std::vector<float> packed_a(static_cast<std::size_t>(k) * MR);

  for (int ib = row_block_begin; ib < row_block_end; ++ib) {
    const int row0 = ib * MR;
    const int rows = std::min(MR, m - row0);
    pack_a_panel_as_float(rows, k, A + row0 * lda, lda, packed_a.data());

    for (int jb = 0; jb < n_blocks; ++jb) {
      const int col0 = jb * NR;
      const int cols = std::min(NR, n - col0);
      const float* bp = packed_b.data() + static_cast<std::size_t>(jb) * k * NR;
      mixed_precision_kernel(rows, cols, k, alpha, packed_a.data(), bp, beta,
                             C + row0 * ldc + col0, ldc);
    }
  }
}

template <typename Scalar>
void gemm_cpu_lowp(int m, int n, int k, float alpha,
                   const Scalar* A, int lda, const Scalar* B, int ldb,
                   float beta, Scalar* C, int ldc, int num_threads) {
  if (m <= 0 || n <= 0) return;
  assert(A != nullptr || k == 0);
  assert(B != nullptr || k == 0);
  assert(C != nullptr);
  assert(lda >= std::max(1, k));
  assert(ldb >= std::max(1, n));
  assert(ldc >= std::max(1, n));

  if (k <= 0 || alpha == 0.0f) {
    scale_matrix(m, n, beta, C, ldc);
    return;
  }

  const int n_blocks = ceil_div(n, NR);
  std::vector<float> packed_b(static_cast<std::size_t>(n_blocks) * k * NR);
  for (int jb = 0; jb < n_blocks; ++jb) {
    const int col0 = jb * NR;
    const int cols = std::min(NR, n - col0);
    pack_b_panel_as_float(cols, k, B + col0, ldb,
                          packed_b.data() + static_cast<std::size_t>(jb) * k * NR);
  }

  const int row_blocks = ceil_div(m, MR);
  if (num_threads <= 0) {
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    num_threads = static_cast<int>(std::min<unsigned>(hw, row_blocks));
  }
  num_threads = std::max(1, std::min(num_threads, row_blocks));

  if (num_threads == 1 || static_cast<std::int64_t>(m) * n * k < 2'000'000) {
    compute_rows_lowp(0, row_blocks, m, n, k, alpha, A, lda, packed_b, beta, C, ldc);
    return;
  }

  std::vector<std::thread> workers;
  workers.reserve(num_threads - 1);
  for (int t = 1; t < num_threads; ++t) {
    const int begin = (row_blocks * t) / num_threads;
    const int end = (row_blocks * (t + 1)) / num_threads;
    workers.emplace_back(compute_rows_lowp<Scalar>, begin, end, m, n, k, alpha, A, lda,
                         std::cref(packed_b), beta, C, ldc);
  }
  compute_rows_lowp(0, row_blocks / num_threads, m, n, k, alpha, A, lda,
                    packed_b, beta, C, ldc);
  for (auto& w : workers) w.join();
}

#if defined(__APPLE__)
const char* metal_kernel_source() {
  return R"METAL(
#include <metal_simdgroup_matrix>
#include <metal_compute>
using namespace metal;

constant constexpr ushort SW = 2;
constant constexpr ushort SIMD_TILE = 4;
constant constexpr ushort TILE_K = 2;
constant constexpr ushort BM = SW * SIMD_TILE * 8;
constant constexpr ushort BN = SW * SIMD_TILE * 8;
constant constexpr ushort BK = TILE_K * 8;
constant constexpr ushort NTHREADS = SW * SW * 32;

template <ushort DIM>
inline void simdgroup_multiply_tile(threadgroup float *A, threadgroup float *B,
                                    ushort2 c_pos, thread simdgroup_float8x8 &acc) {
  simdgroup_float8x8 A_simd, B_simd;
#pragma clang loop unroll(full)
  for (ushort i = 0; i < DIM * 8; i += 8) {
    simdgroup_load(A_simd, A, DIM * 8, ulong2(i, c_pos.y));
    simdgroup_load(B_simd, B, BN, ulong2(c_pos.x, i));
    simdgroup_multiply_accumulate(acc, A_simd, B_simd, acc);
  }
}

template <ushort rows, ushort cols, ushort nthreads>
inline void load_tile(const device float *src, uint src_stride,
                      threadgroup float *dst, ushort tid) {
  constexpr ushort cols4 = cols / 4;
  constexpr ushort total4 = rows * cols4;
  auto src4 = reinterpret_cast<const device float4 *>(src);
  auto dst4 = reinterpret_cast<threadgroup float4 *>(dst);
  uint stride4 = src_stride / 4;
#pragma clang loop unroll(full)
  for (ushort i = 0; i < total4; i += nthreads) {
    ushort idx = i + tid;
    if (idx >= total4) break;
    ushort r = idx / cols4;
    ushort c = idx - r * cols4;
    dst4[idx] = src4[uint(r) * stride4 + c];
  }
}

inline float bf16_to_float(ushort value) {
  return as_type<float>(uint(value) << 16);
}

inline ushort float_to_bf16(float value) {
  const uint bits = as_type<uint>(value);
  if ((bits & 0x7f800000u) == 0x7f800000u) {
    ushort top = ushort(bits >> 16);
    if ((bits & 0x007fffffu) != 0u) top |= 0x0040u;
    return top;
  }
  return ushort((bits + 0x00007fffu + ((bits >> 16) & 1u)) >> 16);
}

kernel void __attribute__((max_total_threads_per_threadgroup(256)))
matmul_fp16(constant uint &rows, constant uint &inner, constant uint &cols,
            constant float &alpha, constant float &beta,
            const device half *A, const device half *B, device half *C,
            uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x;
  const uint row = gid.y;
  if (row >= rows || col >= cols) return;

  float acc = 0.0f;
  for (uint p = 0; p < inner; p++) {
    acc += float(A[row * inner + p]) * float(B[p * cols + col]);
  }
  const uint idx = row * cols + col;
  C[idx] = half(alpha * acc + beta * float(C[idx]));
}

kernel void __attribute__((max_total_threads_per_threadgroup(256)))
matmul_bf16(constant uint &rows, constant uint &inner, constant uint &cols,
            constant float &alpha, constant float &beta,
            const device ushort *A, const device ushort *B, device ushort *C,
            uint2 gid [[thread_position_in_grid]]) {
  const uint col = gid.x;
  const uint row = gid.y;
  if (row >= rows || col >= cols) return;

  float acc = 0.0f;
  for (uint p = 0; p < inner; p++) {
    acc += bf16_to_float(A[row * inner + p]) * bf16_to_float(B[p * cols + col]);
  }
  const uint idx = row * cols + col;
  C[idx] = float_to_bf16(alpha * acc + beta * bf16_to_float(C[idx]));
}

kernel void __attribute__((max_total_threads_per_threadgroup(SW * SW * 32)))
matmul(constant uint &n, constant uint &k, constant uint &m,
       constant float &alpha, constant float &beta,
       const device float *A, const device float *B, device float *C,
       ushort3 t_tg_pos [[thread_position_in_threadgroup]],
       ushort3 tg_pos [[threadgroup_position_in_grid]],
       ushort3 tg_size [[threads_per_threadgroup]]) {
  threadgroup float A_tg[BM * BK];
  threadgroup float B_tg[BK * BN];

  uint tg_row = uint(tg_pos.z) * BM;
  uint tg_col = uint(tg_pos.y) * BN;

  simdgroup_float8x8 acc[SIMD_TILE][SIMD_TILE];
  for (ushort i = 0; i < SIMD_TILE; i++)
    for (ushort j = 0; j < SIMD_TILE; j++) acc[i][j] = simdgroup_float8x8(0);

  ushort tid = (t_tg_pos.z * tg_size.y + t_tg_pos.y) * tg_size.x + t_tg_pos.x;
  ushort2 simd_origin = ushort2(t_tg_pos.y, t_tg_pos.z) * (8 * SIMD_TILE);

  uint k_tiles = k / BK;
  for (uint l = 0; l < k_tiles; l++) {
    uint k_off = l * BK;
    load_tile<BM, BK, NTHREADS>(A + tg_row * k + k_off, k, A_tg, tid);
    load_tile<BK, BN, NTHREADS>(B + k_off * m + tg_col, m, B_tg, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort i = 0; i < SIMD_TILE; i++)
      for (ushort j = 0; j < SIMD_TILE; j++)
        simdgroup_multiply_tile<TILE_K>(A_tg, B_tg,
            simd_origin + ushort2(i * 8, j * 8), acc[i][j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  uint c_row0 = tg_row + simd_origin.y;
  uint c_col0 = tg_col + simd_origin.x;
  simdgroup_float8x8 c_simd;
  for (ushort i = 0; i < SIMD_TILE; i++) {
    for (ushort j = 0; j < SIMD_TILE; j++) {
      ulong2 pos = ulong2(c_col0 + i * 8, c_row0 + j * 8);
      simdgroup_load(c_simd, C, m, pos);
      simdgroup_multiply(c_simd, c_simd, simdgroup_float8x8(beta));
      simdgroup_multiply_accumulate(c_simd, acc[i][j], simdgroup_float8x8(alpha), c_simd);
      simdgroup_store(c_simd, C, m, pos);
    }
  }
}

kernel void __attribute__((max_total_threads_per_threadgroup(256)))
flash_attention_fwd(constant uint &seq_q, constant uint &seq_k,
                    constant uint &head_dim, constant uint &heads,
                    constant float &scale, constant uint &causal,
                    const device float *Q, const device float *K,
                    const device float *V, device float *O,
                    uint tid [[thread_index_in_threadgroup]],
                    uint3 tg_pos [[threadgroup_position_in_grid]]) {
  threadgroup float partial[256];

  const uint q_idx = tg_pos.x;
  const uint head = tg_pos.y;
  const uint batch = tg_pos.z;
  const uint q_base = ((batch * heads + head) * seq_q + q_idx) * head_dim;
  const uint kv_base = ((batch * heads + head) * seq_k) * head_dim;

  float row_max = -3.402823466e+38f;
  float row_sum = 0.0f;
  float acc = 0.0f;

  for (uint key_idx = 0; key_idx < seq_k; key_idx++) {
    const bool masked = (causal != 0u) && (key_idx > q_idx);
    float dot = 0.0f;
    if (!masked) {
      for (uint d = tid; d < head_dim; d += 256u) {
        dot += Q[q_base + d] * K[kv_base + key_idx * head_dim + d];
      }
    }
    partial[tid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
      if (tid < stride) partial[tid] += partial[tid + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float score = masked ? -3.402823466e+38f : partial[0] * scale;
    const float new_max = max(row_max, score);
    const float old_scale = fast::exp(row_max - new_max);
    const float score_scale = fast::exp(score - new_max);
    if (tid < head_dim) {
      acc = acc * old_scale + score_scale * V[kv_base + key_idx * head_dim + tid];
    }
    row_sum = row_sum * old_scale + score_scale;
    row_max = new_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid < head_dim) {
    O[q_base + tid] = acc / row_sum;
  }
}
)METAL";
}

struct MetalState {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLComputePipelineState> sgemm_pipeline = nil;
  id<MTLComputePipelineState> fp16_gemm_pipeline = nil;
  id<MTLComputePipelineState> bf16_gemm_pipeline = nil;
  id<MTLComputePipelineState> flash_pipeline = nil;
  bool ok = false;
};

MetalState& metal_state() {
  static MetalState state;
  static std::once_flag once;
  std::call_once(once, [] {
    @autoreleasepool {
      state.device = MTLCreateSystemDefaultDevice();
      if (!state.device) return;
      state.queue = [state.device newCommandQueueWithMaxCommandBufferCount:1024];
      if (!state.queue) return;

      NSString* source = [NSString stringWithUTF8String:metal_kernel_source()];
      MTLCompileOptions* options = [MTLCompileOptions new];
      NSError* error = nil;
      id<MTLLibrary> library = [state.device newLibraryWithSource:source options:options error:&error];
      [options release];
      if (!library) return;

      id<MTLFunction> matmul_function = [library newFunctionWithName:@"matmul"];
      id<MTLFunction> fp16_matmul_function = [library newFunctionWithName:@"matmul_fp16"];
      id<MTLFunction> bf16_matmul_function = [library newFunctionWithName:@"matmul_bf16"];
      id<MTLFunction> flash_function = [library newFunctionWithName:@"flash_attention_fwd"];
      if (!matmul_function || !fp16_matmul_function || !bf16_matmul_function || !flash_function) {
        [matmul_function release];
        [fp16_matmul_function release];
        [bf16_matmul_function release];
        [flash_function release];
        [library release];
        return;
      }
      state.sgemm_pipeline = [state.device newComputePipelineStateWithFunction:matmul_function error:&error];
      state.fp16_gemm_pipeline = [state.device newComputePipelineStateWithFunction:fp16_matmul_function error:&error];
      state.bf16_gemm_pipeline = [state.device newComputePipelineStateWithFunction:bf16_matmul_function error:&error];
      state.flash_pipeline = [state.device newComputePipelineStateWithFunction:flash_function error:&error];
      [matmul_function release];
      [fp16_matmul_function release];
      [bf16_matmul_function release];
      [flash_function release];
      [library release];
      state.ok = (state.sgemm_pipeline != nil && state.fp16_gemm_pipeline != nil &&
                  state.bf16_gemm_pipeline != nil && state.flash_pipeline != nil);
    }
  });
  return state;
}

#endif

}  // namespace

fp16::fp16(float value) : bits(float_to_fp16_bits(value)) {}

float fp16::to_float() const { return fp16_bits_to_float(bits); }

bf16::bf16(float value) : bits(float_to_bf16_bits(value)) {}

float bf16::to_float() const { return bf16_bits_to_float(bits); }

CpuInfo cpu_info() {
  CpuInfo info;
#if defined(__aarch64__)
  info.arm64 = true;
  info.neon = true;
#endif
  info.logical_threads = std::max(1u, std::thread::hardware_concurrency());
#if defined(__APPLE__)
  std::size_t len = sizeof(info.brand);
  if (sysctlbyname("machdep.cpu.brand_string", info.brand, &len, nullptr, 0) != 0) {
    std::strncpy(info.brand, "Apple Silicon", sizeof(info.brand) - 1);
  }
#else
  std::strncpy(info.brand, "unknown", sizeof(info.brand) - 1);
#endif
  return info;
}

bool metal_available() {
#if defined(__APPLE__)
  return metal_state().ok;
#else
  return false;
#endif
}

bool sgemm_metal(int m, int n, int k, float alpha,
                 const float* A, int lda, const float* B, int ldb,
                 float beta, float* C, int ldc, double* gpu_seconds) {
#if defined(__APPLE__)
  if (m <= 0 || n <= 0) return true;
  if (!C) return false;
  if (k <= 0 || alpha == 0.0f) {
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) C[static_cast<std::size_t>(r) * ldc + c] *= beta;
    }
    if (gpu_seconds) *gpu_seconds = 0.0;
    return true;
  }
  if (!A || !B) return false;

  MetalState& st = metal_state();
  if (!st.ok) return false;

  @autoreleasepool {
    const int pm = ceil_div(m, 64) * 64;
    const int pn = ceil_div(n, 64) * 64;
    const int pk = ceil_div(k, 16) * 16;

    std::vector<float> a_pad(static_cast<std::size_t>(pm) * pk, 0.0f);
    std::vector<float> b_pad(static_cast<std::size_t>(pk) * pn, 0.0f);
    std::vector<float> c_pad(static_cast<std::size_t>(pm) * pn, 0.0f);

    for (int r = 0; r < m; ++r) {
      std::memcpy(a_pad.data() + static_cast<std::size_t>(r) * pk,
                  A + static_cast<std::size_t>(r) * lda,
                  static_cast<std::size_t>(k) * sizeof(float));
      std::memcpy(c_pad.data() + static_cast<std::size_t>(r) * pn,
                  C + static_cast<std::size_t>(r) * ldc,
                  static_cast<std::size_t>(n) * sizeof(float));
    }
    for (int r = 0; r < k; ++r) {
      std::memcpy(b_pad.data() + static_cast<std::size_t>(r) * pn,
                  B + static_cast<std::size_t>(r) * ldb,
                  static_cast<std::size_t>(n) * sizeof(float));
    }

    const std::size_t a_bytes = a_pad.size() * sizeof(float);
    const std::size_t b_bytes = b_pad.size() * sizeof(float);
    const std::size_t c_bytes = c_pad.size() * sizeof(float);

    id<MTLBuffer> a_buf = [st.device newBufferWithBytes:a_pad.data() length:a_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_buf = [st.device newBufferWithBytes:b_pad.data() length:b_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> c_buf = [st.device newBufferWithBytes:c_pad.data() length:c_bytes options:MTLResourceStorageModeShared];
    if (!a_buf || !b_buf || !c_buf) {
      [a_buf release]; [b_buf release]; [c_buf release];
      return false;
    }

    id<MTLCommandBuffer> command = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:st.sgemm_pipeline];

    const std::uint32_t mu = static_cast<std::uint32_t>(pm);
    const std::uint32_t ku = static_cast<std::uint32_t>(pk);
    const std::uint32_t nu = static_cast<std::uint32_t>(pn);
    [encoder setBytes:&mu length:sizeof(mu) atIndex:0];
    [encoder setBytes:&ku length:sizeof(ku) atIndex:1];
    [encoder setBytes:&nu length:sizeof(nu) atIndex:2];
    [encoder setBytes:&alpha length:sizeof(alpha) atIndex:3];
    [encoder setBytes:&beta length:sizeof(beta) atIndex:4];
    [encoder setBuffer:a_buf offset:0 atIndex:5];
    [encoder setBuffer:b_buf offset:0 atIndex:6];
    [encoder setBuffer:c_buf offset:0 atIndex:7];

    const NSUInteger tw = st.sgemm_pipeline.threadExecutionWidth;
    MTLSize grid = MTLSizeMake(1, static_cast<NSUInteger>(pn / 64), static_cast<NSUInteger>(pm / 64));
    MTLSize local = MTLSizeMake(tw, 2, 2);
    [encoder dispatchThreadgroups:grid threadsPerThreadgroup:local];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];

    if (command.error != nil) {
      [a_buf release]; [b_buf release]; [c_buf release];
      return false;
    }
    if (gpu_seconds) *gpu_seconds = command.GPUEndTime - command.GPUStartTime;

    const float* gpu_c = static_cast<const float*>(c_buf.contents);
    for (int r = 0; r < m; ++r) {
      std::memcpy(C + static_cast<std::size_t>(r) * ldc,
                  gpu_c + static_cast<std::size_t>(r) * pn,
                  static_cast<std::size_t>(n) * sizeof(float));
    }

    [a_buf release];
    [b_buf release];
    [c_buf release];
  }
  return true;
#else
  (void)m; (void)n; (void)k; (void)alpha; (void)A; (void)lda; (void)B;
  (void)ldb; (void)beta; (void)C; (void)ldc; (void)gpu_seconds;
  return false;
#endif
}

bool fp16_gemm_metal(int m, int n, int k, float alpha,
                     const fp16* A, int lda, const fp16* B, int ldb,
                     float beta, fp16* C, int ldc, double* gpu_seconds) {
#if defined(__APPLE__)
  if (m <= 0 || n <= 0) return true;
  if (!C) return false;
  if (k <= 0 || alpha == 0.0f) {
    scale_matrix(m, n, beta, C, ldc);
    if (gpu_seconds) *gpu_seconds = 0.0;
    return true;
  }
  if (!A || !B) return false;

  MetalState& st = metal_state();
  if (!st.ok || !st.fp16_gemm_pipeline) return false;

  @autoreleasepool {
    std::vector<fp16> a_packed(static_cast<std::size_t>(m) * k);
    std::vector<fp16> b_packed(static_cast<std::size_t>(k) * n);
    std::vector<fp16> c_packed(static_cast<std::size_t>(m) * n);

    for (int r = 0; r < m; ++r) {
      std::memcpy(a_packed.data() + static_cast<std::size_t>(r) * k,
                  A + static_cast<std::size_t>(r) * lda,
                  static_cast<std::size_t>(k) * sizeof(fp16));
      std::memcpy(c_packed.data() + static_cast<std::size_t>(r) * n,
                  C + static_cast<std::size_t>(r) * ldc,
                  static_cast<std::size_t>(n) * sizeof(fp16));
    }
    for (int r = 0; r < k; ++r) {
      std::memcpy(b_packed.data() + static_cast<std::size_t>(r) * n,
                  B + static_cast<std::size_t>(r) * ldb,
                  static_cast<std::size_t>(n) * sizeof(fp16));
    }

    const std::size_t a_bytes = a_packed.size() * sizeof(fp16);
    const std::size_t b_bytes = b_packed.size() * sizeof(fp16);
    const std::size_t c_bytes = c_packed.size() * sizeof(fp16);

    id<MTLBuffer> a_buf = [st.device newBufferWithBytes:a_packed.data() length:a_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_buf = [st.device newBufferWithBytes:b_packed.data() length:b_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> c_buf = [st.device newBufferWithBytes:c_packed.data() length:c_bytes options:MTLResourceStorageModeShared];
    if (!a_buf || !b_buf || !c_buf) {
      [a_buf release]; [b_buf release]; [c_buf release];
      return false;
    }

    id<MTLCommandBuffer> command = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:st.fp16_gemm_pipeline];

    const std::uint32_t rows = static_cast<std::uint32_t>(m);
    const std::uint32_t inner = static_cast<std::uint32_t>(k);
    const std::uint32_t cols = static_cast<std::uint32_t>(n);
    [encoder setBytes:&rows length:sizeof(rows) atIndex:0];
    [encoder setBytes:&inner length:sizeof(inner) atIndex:1];
    [encoder setBytes:&cols length:sizeof(cols) atIndex:2];
    [encoder setBytes:&alpha length:sizeof(alpha) atIndex:3];
    [encoder setBytes:&beta length:sizeof(beta) atIndex:4];
    [encoder setBuffer:a_buf offset:0 atIndex:5];
    [encoder setBuffer:b_buf offset:0 atIndex:6];
    [encoder setBuffer:c_buf offset:0 atIndex:7];

    MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(ceil_div(n, 16)),
                               static_cast<NSUInteger>(ceil_div(m, 16)), 1);
    MTLSize local = MTLSizeMake(16, 16, 1);
    [encoder dispatchThreadgroups:grid threadsPerThreadgroup:local];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];

    if (command.error != nil) {
      [a_buf release]; [b_buf release]; [c_buf release];
      return false;
    }
    if (gpu_seconds) *gpu_seconds = command.GPUEndTime - command.GPUStartTime;

    const fp16* gpu_c = static_cast<const fp16*>(c_buf.contents);
    for (int r = 0; r < m; ++r) {
      std::memcpy(C + static_cast<std::size_t>(r) * ldc,
                  gpu_c + static_cast<std::size_t>(r) * n,
                  static_cast<std::size_t>(n) * sizeof(fp16));
    }

    [a_buf release];
    [b_buf release];
    [c_buf release];
  }
  return true;
#else
  (void)m; (void)n; (void)k; (void)alpha; (void)A; (void)lda; (void)B;
  (void)ldb; (void)beta; (void)C; (void)ldc; (void)gpu_seconds;
  return false;
#endif
}

bool bf16_gemm_metal(int m, int n, int k, float alpha,
                     const bf16* A, int lda, const bf16* B, int ldb,
                     float beta, bf16* C, int ldc, double* gpu_seconds) {
#if defined(__APPLE__)
  if (m <= 0 || n <= 0) return true;
  if (!C) return false;
  if (k <= 0 || alpha == 0.0f) {
    scale_matrix(m, n, beta, C, ldc);
    if (gpu_seconds) *gpu_seconds = 0.0;
    return true;
  }
  if (!A || !B) return false;

  MetalState& st = metal_state();
  if (!st.ok || !st.bf16_gemm_pipeline) return false;

  @autoreleasepool {
    std::vector<bf16> a_packed(static_cast<std::size_t>(m) * k);
    std::vector<bf16> b_packed(static_cast<std::size_t>(k) * n);
    std::vector<bf16> c_packed(static_cast<std::size_t>(m) * n);

    for (int r = 0; r < m; ++r) {
      std::memcpy(a_packed.data() + static_cast<std::size_t>(r) * k,
                  A + static_cast<std::size_t>(r) * lda,
                  static_cast<std::size_t>(k) * sizeof(bf16));
      std::memcpy(c_packed.data() + static_cast<std::size_t>(r) * n,
                  C + static_cast<std::size_t>(r) * ldc,
                  static_cast<std::size_t>(n) * sizeof(bf16));
    }
    for (int r = 0; r < k; ++r) {
      std::memcpy(b_packed.data() + static_cast<std::size_t>(r) * n,
                  B + static_cast<std::size_t>(r) * ldb,
                  static_cast<std::size_t>(n) * sizeof(bf16));
    }

    const std::size_t a_bytes = a_packed.size() * sizeof(bf16);
    const std::size_t b_bytes = b_packed.size() * sizeof(bf16);
    const std::size_t c_bytes = c_packed.size() * sizeof(bf16);

    id<MTLBuffer> a_buf = [st.device newBufferWithBytes:a_packed.data() length:a_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_buf = [st.device newBufferWithBytes:b_packed.data() length:b_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> c_buf = [st.device newBufferWithBytes:c_packed.data() length:c_bytes options:MTLResourceStorageModeShared];
    if (!a_buf || !b_buf || !c_buf) {
      [a_buf release]; [b_buf release]; [c_buf release];
      return false;
    }

    id<MTLCommandBuffer> command = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:st.bf16_gemm_pipeline];

    const std::uint32_t rows = static_cast<std::uint32_t>(m);
    const std::uint32_t inner = static_cast<std::uint32_t>(k);
    const std::uint32_t cols = static_cast<std::uint32_t>(n);
    [encoder setBytes:&rows length:sizeof(rows) atIndex:0];
    [encoder setBytes:&inner length:sizeof(inner) atIndex:1];
    [encoder setBytes:&cols length:sizeof(cols) atIndex:2];
    [encoder setBytes:&alpha length:sizeof(alpha) atIndex:3];
    [encoder setBytes:&beta length:sizeof(beta) atIndex:4];
    [encoder setBuffer:a_buf offset:0 atIndex:5];
    [encoder setBuffer:b_buf offset:0 atIndex:6];
    [encoder setBuffer:c_buf offset:0 atIndex:7];

    MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(ceil_div(n, 16)),
                               static_cast<NSUInteger>(ceil_div(m, 16)), 1);
    MTLSize local = MTLSizeMake(16, 16, 1);
    [encoder dispatchThreadgroups:grid threadsPerThreadgroup:local];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];

    if (command.error != nil) {
      [a_buf release]; [b_buf release]; [c_buf release];
      return false;
    }
    if (gpu_seconds) *gpu_seconds = command.GPUEndTime - command.GPUStartTime;

    const bf16* gpu_c = static_cast<const bf16*>(c_buf.contents);
    for (int r = 0; r < m; ++r) {
      std::memcpy(C + static_cast<std::size_t>(r) * ldc,
                  gpu_c + static_cast<std::size_t>(r) * n,
                  static_cast<std::size_t>(n) * sizeof(bf16));
    }

    [a_buf release];
    [b_buf release];
    [c_buf release];
  }
  return true;
#else
  (void)m; (void)n; (void)k; (void)alpha; (void)A; (void)lda; (void)B;
  (void)ldb; (void)beta; (void)C; (void)ldc; (void)gpu_seconds;
  return false;
#endif
}

bool flash_attention_metal(int batch, int heads,
                           int seq_q, int seq_k, int head_dim,
                           const float* Q, const float* K, const float* V,
                           float* O, float scale, bool causal,
                           double* gpu_seconds) {
#if defined(__APPLE__)
  if (batch <= 0 || heads <= 0 || seq_q <= 0 || seq_k <= 0 || head_dim <= 0) return false;
  if (head_dim > 128) return false;
  if (!Q || !K || !V || !O) return false;

  MetalState& st = metal_state();
  if (!st.ok) return false;

  @autoreleasepool {
    const std::size_t q_bytes = static_cast<std::size_t>(batch) * heads * seq_q * head_dim * sizeof(float);
    const std::size_t kv_bytes = static_cast<std::size_t>(batch) * heads * seq_k * head_dim * sizeof(float);
    const std::size_t o_bytes = static_cast<std::size_t>(batch) * heads * seq_q * head_dim * sizeof(float);

    id<MTLBuffer> q_buf = [st.device newBufferWithBytes:Q length:q_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> k_buf = [st.device newBufferWithBytes:K length:kv_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> v_buf = [st.device newBufferWithBytes:V length:kv_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> o_buf = [st.device newBufferWithLength:o_bytes options:MTLResourceStorageModeShared];
    if (!q_buf || !k_buf || !v_buf || !o_buf) {
      [q_buf release]; [k_buf release]; [v_buf release]; [o_buf release];
      return false;
    }

    id<MTLCommandBuffer> command = [st.queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:st.flash_pipeline];

    const std::uint32_t sequ = static_cast<std::uint32_t>(seq_q);
    const std::uint32_t seqku = static_cast<std::uint32_t>(seq_k);
    const std::uint32_t hdu = static_cast<std::uint32_t>(head_dim);
    const std::uint32_t headsu = static_cast<std::uint32_t>(heads);
    const std::uint32_t causalu = causal ? 1u : 0u;
    [encoder setBytes:&sequ length:sizeof(sequ) atIndex:0];
    [encoder setBytes:&seqku length:sizeof(seqku) atIndex:1];
    [encoder setBytes:&hdu length:sizeof(hdu) atIndex:2];
    [encoder setBytes:&headsu length:sizeof(headsu) atIndex:3];
    [encoder setBytes:&scale length:sizeof(scale) atIndex:4];
    [encoder setBytes:&causalu length:sizeof(causalu) atIndex:5];
    [encoder setBuffer:q_buf offset:0 atIndex:6];
    [encoder setBuffer:k_buf offset:0 atIndex:7];
    [encoder setBuffer:v_buf offset:0 atIndex:8];
    [encoder setBuffer:o_buf offset:0 atIndex:9];

    MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(seq_q),
                               static_cast<NSUInteger>(heads),
                               static_cast<NSUInteger>(batch));
    MTLSize local = MTLSizeMake(256, 1, 1);
    [encoder dispatchThreadgroups:grid threadsPerThreadgroup:local];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];

    if (command.error != nil) {
      [q_buf release]; [k_buf release]; [v_buf release]; [o_buf release];
      return false;
    }
    if (gpu_seconds) *gpu_seconds = command.GPUEndTime - command.GPUStartTime;
    std::memcpy(O, o_buf.contents, o_bytes);

    [q_buf release];
    [k_buf release];
    [v_buf release];
    [o_buf release];
  }
  return true;
#else
  (void)batch; (void)heads; (void)seq_q; (void)seq_k; (void)head_dim;
  (void)Q; (void)K; (void)V; (void)O; (void)scale; (void)causal; (void)gpu_seconds;
  return false;
#endif
}

void sgemm_cpu(int m, int n, int k, float alpha,
               const float* A, int lda, const float* B, int ldb,
               float beta, float* C, int ldc, int num_threads) {
  if (m <= 0 || n <= 0) return;
  assert(A != nullptr || k == 0);
  assert(B != nullptr || k == 0);
  assert(C != nullptr);
  assert(lda >= std::max(1, k));
  assert(ldb >= std::max(1, n));
  assert(ldc >= std::max(1, n));

  if (k <= 0 || alpha == 0.0f) {
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) C[r * ldc + c] *= beta;
    }
    return;
  }

  const int n_blocks = ceil_div(n, NR);
  std::vector<float> packed_b(static_cast<std::size_t>(n_blocks) * k * NR);
  for (int jb = 0; jb < n_blocks; ++jb) {
    const int col0 = jb * NR;
    const int cols = std::min(NR, n - col0);
    pack_b_panel(cols, k, B + col0, ldb,
                 packed_b.data() + static_cast<std::size_t>(jb) * k * NR);
  }

  const int row_blocks = ceil_div(m, MR);
  if (num_threads <= 0) {
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    num_threads = static_cast<int>(std::min<unsigned>(hw, row_blocks));
  }
  num_threads = std::max(1, std::min(num_threads, row_blocks));

  if (num_threads == 1 || static_cast<std::int64_t>(m) * n * k < 2'000'000) {
    compute_rows(0, row_blocks, m, n, k, alpha, A, lda, packed_b, beta, C, ldc);
    return;
  }

  std::vector<std::thread> workers;
  workers.reserve(num_threads - 1);
  for (int t = 1; t < num_threads; ++t) {
    const int begin = (row_blocks * t) / num_threads;
    const int end = (row_blocks * (t + 1)) / num_threads;
    workers.emplace_back(compute_rows, begin, end, m, n, k, alpha, A, lda,
                         std::cref(packed_b), beta, C, ldc);
  }
  compute_rows(0, row_blocks / num_threads, m, n, k, alpha, A, lda,
               packed_b, beta, C, ldc);
  for (auto& w : workers) w.join();
}

void fp16_gemm_cpu(int m, int n, int k, float alpha,
                   const fp16* A, int lda, const fp16* B, int ldb,
                   float beta, fp16* C, int ldc, int num_threads) {
  gemm_cpu_lowp(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, num_threads);
}

void bf16_gemm_cpu(int m, int n, int k, float alpha,
                   const bf16* A, int lda, const bf16* B, int ldb,
                   float beta, bf16* C, int ldc, int num_threads) {
  gemm_cpu_lowp(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, num_threads);
}

void sgemm(int m, int n, int k, float alpha,
           const float* A, int lda, const float* B, int ldb,
           float beta, float* C, int ldc, int num_threads) {
  if (!sgemm_metal(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr)) {
    sgemm_cpu(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, num_threads);
  }
}

void fp16_gemm(int m, int n, int k, float alpha,
               const fp16* A, int lda, const fp16* B, int ldb,
               float beta, fp16* C, int ldc, int num_threads) {
  if (!fp16_gemm_metal(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr)) {
    fp16_gemm_cpu(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, num_threads);
  }
}

void bf16_gemm(int m, int n, int k, float alpha,
               const bf16* A, int lda, const bf16* B, int ldb,
               float beta, bf16* C, int ldc, int num_threads) {
  if (!bf16_gemm_metal(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, nullptr)) {
    bf16_gemm_cpu(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, num_threads);
  }
}

}  // namespace m5_gemm
