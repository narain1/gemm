#include "m5_gemm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

void reference_sgemm(int m, int n, int k, float alpha,
                     const float* A, int lda, const float* B, int ldb,
                     float beta, float* C, int ldc) {
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int p = 0; p < k; ++p) sum += A[i * lda + p] * B[p * ldb + j];
      C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
    }
  }
}

void reference_flash_attention(int batch, int heads, int seq_q, int seq_k, int head_dim,
                               const float* Q, const float* K, const float* V,
                               float* O, float scale, bool causal) {
  for (int b = 0; b < batch; ++b) {
    for (int h = 0; h < heads; ++h) {
      const std::size_t q_base_bh =
          (static_cast<std::size_t>(b) * heads + h) * seq_q * head_dim;
      const std::size_t kv_base_bh =
          (static_cast<std::size_t>(b) * heads + h) * seq_k * head_dim;
      for (int qi = 0; qi < seq_q; ++qi) {
        float max_score = -3.402823466e+38f;
        std::vector<float> scores(seq_k);
        for (int kj = 0; kj < seq_k; ++kj) {
          if (causal && kj > qi) {
            scores[kj] = -3.402823466e+38f;
            continue;
          }
          float dot = 0.0f;
          for (int d = 0; d < head_dim; ++d) {
            dot += Q[q_base_bh + static_cast<std::size_t>(qi) * head_dim + d] *
                   K[kv_base_bh + static_cast<std::size_t>(kj) * head_dim + d];
          }
          scores[kj] = dot * scale;
          max_score = std::max(max_score, scores[kj]);
        }

        float denom = 0.0f;
        for (int kj = 0; kj < seq_k; ++kj) denom += std::exp(scores[kj] - max_score);
        for (int d = 0; d < head_dim; ++d) {
          float acc = 0.0f;
          for (int kj = 0; kj < seq_k; ++kj) {
            const float p = std::exp(scores[kj] - max_score) / denom;
            acc += p * V[kv_base_bh + static_cast<std::size_t>(kj) * head_dim + d];
          }
          O[q_base_bh + static_cast<std::size_t>(qi) * head_dim + d] = acc;
        }
      }
    }
  }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float d = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
  return d;
}

float scalar_to_float(float value) { return value; }
float scalar_to_float(m5_gemm::fp16 value) { return value.to_float(); }
float scalar_to_float(m5_gemm::bf16 value) { return value.to_float(); }

template <typename Scalar>
std::vector<Scalar> convert_vector(const std::vector<float>& src) {
  std::vector<Scalar> dst(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) dst[i] = Scalar(src[i]);
  return dst;
}

template <>
std::vector<float> convert_vector<float>(const std::vector<float>& src) {
  return src;
}

template <typename Scalar>
void reference_gemm_typed(int m, int n, int k, float alpha,
                          const Scalar* A, int lda, const Scalar* B, int ldb,
                          float beta, float* C, int ldc) {
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int p = 0; p < k; ++p) {
        sum += scalar_to_float(A[i * lda + p]) * scalar_to_float(B[p * ldb + j]);
      }
      C[i * ldc + j] = alpha * sum + beta * C[i * ldc + j];
    }
  }
}

template <typename Scalar>
float max_abs_diff_typed(const std::vector<Scalar>& a, const std::vector<float>& b) {
  float d = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d = std::max(d, std::abs(scalar_to_float(a[i]) - b[i]));
  }
  return d;
}

bool gemm_metal_dispatch(int m, int n, int k, float alpha,
                         const m5_gemm::fp16* A, int lda,
                         const m5_gemm::fp16* B, int ldb,
                         float beta, m5_gemm::fp16* C, int ldc,
                         double* gpu_seconds) {
  return m5_gemm::fp16_gemm_metal(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                                  gpu_seconds);
}

bool gemm_metal_dispatch(int m, int n, int k, float alpha,
                         const m5_gemm::bf16* A, int lda,
                         const m5_gemm::bf16* B, int ldb,
                         float beta, m5_gemm::bf16* C, int ldc,
                         double* gpu_seconds) {
  return m5_gemm::bf16_gemm_metal(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                                  gpu_seconds);
}

void gemm_cpu_dispatch(int m, int n, int k, float alpha,
                       const m5_gemm::fp16* A, int lda,
                       const m5_gemm::fp16* B, int ldb,
                       float beta, m5_gemm::fp16* C, int ldc,
                       int threads) {
  m5_gemm::fp16_gemm_cpu(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, threads);
}

void gemm_cpu_dispatch(int m, int n, int k, float alpha,
                       const m5_gemm::bf16* A, int lda,
                       const m5_gemm::bf16* B, int ldb,
                       float beta, m5_gemm::bf16* C, int ldc,
                       int threads) {
  m5_gemm::bf16_gemm_cpu(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, threads);
}

void gemm_dispatch(int m, int n, int k, float alpha,
                   const m5_gemm::fp16* A, int lda,
                   const m5_gemm::fp16* B, int ldb,
                   float beta, m5_gemm::fp16* C, int ldc,
                   int threads) {
  m5_gemm::fp16_gemm(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, threads);
}

void gemm_dispatch(int m, int n, int k, float alpha,
                   const m5_gemm::bf16* A, int lda,
                   const m5_gemm::bf16* B, int ldb,
                   float beta, m5_gemm::bf16* C, int ldc,
                   int threads) {
  m5_gemm::bf16_gemm(m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, threads);
}

template <typename Scalar>
float validation_tolerance();

template <>
float validation_tolerance<m5_gemm::fp16>() { return 2e-2f; }

template <>
float validation_tolerance<m5_gemm::bf16>() { return 1.5e-1f; }

template <typename Scalar>
int run_lowp_gemm(int m, int n, int k, int trials, int threads,
                  const std::string& backend, const std::string& dtype) {
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> A_src(static_cast<std::size_t>(m) * k);
  std::vector<float> B_src(static_cast<std::size_t>(k) * n);
  std::vector<float> C0_src(static_cast<std::size_t>(m) * n);
  for (float& x : A_src) x = dist(rng);
  for (float& x : B_src) x = dist(rng);
  for (float& x : C0_src) x = dist(rng);

  std::vector<Scalar> A = convert_vector<Scalar>(A_src);
  std::vector<Scalar> B = convert_vector<Scalar>(B_src);
  std::vector<Scalar> C0 = convert_vector<Scalar>(C0_src);
  std::vector<Scalar> C(static_cast<std::size_t>(m) * n);
  std::vector<float> C_ref;

  const float alpha = 1.0f;
  const float beta = 0.25f;

  if (m <= 256 && n <= 256 && k <= 256) {
    C_ref.resize(C0.size());
    for (std::size_t i = 0; i < C0.size(); ++i) C_ref[i] = scalar_to_float(C0[i]);
    reference_gemm_typed(m, n, k, alpha, A.data(), k, B.data(), n, beta, C_ref.data(), n);
  }

  auto info = m5_gemm::cpu_info();
  std::cout << "CPU: " << info.brand << "\n";
  std::cout << "ARM64=" << info.arm64 << " NEON=" << info.neon
            << " logical_threads=" << info.logical_threads
            << " Metal=" << m5_gemm::metal_available() << "\n";
  std::cout << "Problem: gemm " << m << "x" << n << "x" << k
            << " trials=" << trials << " backend=" << backend
            << " dtype=" << dtype << "\n";

  auto run_once = [&](float beta_value, double* gpu_seconds) -> bool {
    if (backend == "metal") {
      return gemm_metal_dispatch(m, n, k, alpha, A.data(), k, B.data(), n,
                                 beta_value, C.data(), n, gpu_seconds);
    }
    if (backend == "cpu") {
      auto start = std::chrono::steady_clock::now();
      gemm_cpu_dispatch(m, n, k, alpha, A.data(), k, B.data(), n,
                        beta_value, C.data(), n, threads);
      auto stop = std::chrono::steady_clock::now();
      if (gpu_seconds) *gpu_seconds = std::chrono::duration<double>(stop - start).count();
      return true;
    }
    gemm_dispatch(m, n, k, alpha, A.data(), k, B.data(), n,
                  beta_value, C.data(), n, threads);
    if (gpu_seconds) *gpu_seconds = 0.0;
    return true;
  };

  C = C0;
  double warmup_gpu = 0.0;
  if (!run_once(beta, &warmup_gpu)) {
    std::cerr << "requested backend is unavailable or command submission failed\n";
    return 1;
  }
  if (!C_ref.empty()) {
    const float err = max_abs_diff_typed(C, C_ref);
    std::cout << "max_abs_error=" << err << "\n";
    if (err > validation_tolerance<Scalar>()) {
      std::cerr << "validation failed\n";
      return 1;
    }
  }

  double best = 1e100;
  for (int t = 0; t < trials; ++t) {
    std::fill(C.begin(), C.end(), Scalar(0.0f));
    double seconds = 0.0;
    if (!run_once(0.0f, &seconds)) return 1;
    best = std::min(best, seconds);
    double gflops = (2.0 * m * n * k) / seconds / 1e9;
    std::cout << "trial " << t << ": " << std::fixed << std::setprecision(3)
              << seconds * 1e3 << " ms, " << gflops << " GFLOP/s\n";
  }
  std::cout << "best: " << std::fixed << std::setprecision(3) << best * 1e3
            << " ms, " << (2.0 * m * n * k) / best / 1e9 << " GFLOP/s\n";
  return 0;
}

int arg_int(int argc, char** argv, const std::string& name, int fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) return std::atoi(argv[i + 1]);
  }
  return fallback;
}

std::string arg_string(int argc, char** argv, const std::string& name, const std::string& fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (argv[i] == name) return argv[i + 1];
  }
  return fallback;
}

bool arg_flag(int argc, char** argv, const std::string& name) {
  for (int i = 1; i < argc; ++i) {
    if (argv[i] == name) return true;
  }
  return false;
}

int run_gemm(int argc, char** argv) {
  const int m = arg_int(argc, argv, "--m", arg_int(argc, argv, "--dim", 1024));
  const int n = arg_int(argc, argv, "--n", arg_int(argc, argv, "--dim", 1024));
  const int k = arg_int(argc, argv, "--k", arg_int(argc, argv, "--dim", 1024));
  const int trials = arg_int(argc, argv, "--trials", 5);
  const int threads = arg_int(argc, argv, "--threads", 0);
  const std::string backend = arg_string(argc, argv, "--backend", "metal");
  const std::string dtype = arg_string(argc, argv, "--dtype", "fp32");

  if (dtype == "fp16" || dtype == "half") {
    return run_lowp_gemm<m5_gemm::fp16>(m, n, k, trials, threads, backend, "fp16");
  }
  if (dtype == "bf16" || dtype == "bfloat16") {
    return run_lowp_gemm<m5_gemm::bf16>(m, n, k, trials, threads, backend, "bf16");
  }
  if (dtype != "fp32" && dtype != "float" && dtype != "f32") {
    std::cerr << "unsupported dtype: " << dtype << "\n";
    return 1;
  }

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> A(static_cast<std::size_t>(m) * k);
  std::vector<float> B(static_cast<std::size_t>(k) * n);
  std::vector<float> C0(static_cast<std::size_t>(m) * n);
  std::vector<float> C(static_cast<std::size_t>(m) * n);
  std::vector<float> C_ref;
  for (float& x : A) x = dist(rng);
  for (float& x : B) x = dist(rng);
  for (float& x : C0) x = dist(rng);

  const float alpha = 1.0f;
  const float beta = 0.25f;

  if (m <= 256 && n <= 256 && k <= 256) {
    C_ref = C0;
    reference_sgemm(m, n, k, alpha, A.data(), k, B.data(), n, beta, C_ref.data(), n);
  }

  auto info = m5_gemm::cpu_info();
  std::cout << "CPU: " << info.brand << "\n";
  std::cout << "ARM64=" << info.arm64 << " NEON=" << info.neon
            << " logical_threads=" << info.logical_threads
            << " Metal=" << m5_gemm::metal_available() << "\n";
  std::cout << "Problem: gemm " << m << "x" << n << "x" << k
            << " trials=" << trials << " backend=" << backend
            << " dtype=fp32\n";

  auto run_once = [&](float beta_value, double* gpu_seconds) -> bool {
    if (backend == "metal") {
      return m5_gemm::sgemm_metal(m, n, k, alpha, A.data(), k, B.data(), n,
                                  beta_value, C.data(), n, gpu_seconds);
    }
    if (backend == "cpu") {
      auto start = std::chrono::steady_clock::now();
      m5_gemm::sgemm_cpu(m, n, k, alpha, A.data(), k, B.data(), n,
                         beta_value, C.data(), n, threads);
      auto stop = std::chrono::steady_clock::now();
      if (gpu_seconds) *gpu_seconds = std::chrono::duration<double>(stop - start).count();
      return true;
    }
    m5_gemm::sgemm(m, n, k, alpha, A.data(), k, B.data(), n,
                   beta_value, C.data(), n, threads);
    if (gpu_seconds) *gpu_seconds = 0.0;
    return true;
  };

  C = C0;
  double warmup_gpu = 0.0;
  if (!run_once(beta, &warmup_gpu)) {
    std::cerr << "requested backend is unavailable or command submission failed\n";
    return 1;
  }
  if (!C_ref.empty()) {
    const float err = max_abs_diff(C, C_ref);
    std::cout << "max_abs_error=" << err << "\n";
    if (err > 2e-3f) {
      std::cerr << "validation failed\n";
      return 1;
    }
  }

  double best = 1e100;
  for (int t = 0; t < trials; ++t) {
    std::fill(C.begin(), C.end(), 0.0f);
    double seconds = 0.0;
    if (!run_once(0.0f, &seconds)) return 1;
    best = std::min(best, seconds);
    double gflops = (2.0 * m * n * k) / seconds / 1e9;
    std::cout << "trial " << t << ": " << std::fixed << std::setprecision(3)
              << seconds * 1e3 << " ms, " << gflops << " GFLOP/s\n";
  }
  std::cout << "best: " << std::fixed << std::setprecision(3) << best * 1e3
            << " ms, " << (2.0 * m * n * k) / best / 1e9 << " GFLOP/s\n";
  return 0;
}

int run_flash(int argc, char** argv) {
  const int batch = arg_int(argc, argv, "--batch", 1);
  const int heads = arg_int(argc, argv, "--heads", 8);
  const int seq_q = arg_int(argc, argv, "--seq-q", arg_int(argc, argv, "--seq", 1024));
  const int seq_k = arg_int(argc, argv, "--seq-k", arg_int(argc, argv, "--seq", 1024));
  const int head_dim = arg_int(argc, argv, "--head-dim", 64);
  const int trials = arg_int(argc, argv, "--trials", 5);
  const bool causal = arg_flag(argc, argv, "--causal");
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const std::size_t q_size = static_cast<std::size_t>(batch) * heads * seq_q * head_dim;
  const std::size_t kv_size = static_cast<std::size_t>(batch) * heads * seq_k * head_dim;
  std::vector<float> Q(q_size), K(kv_size), V(kv_size), O(q_size), O_ref;
  for (float& x : Q) x = dist(rng);
  for (float& x : K) x = dist(rng);
  for (float& x : V) x = dist(rng);

  if (batch * heads <= 8 && seq_q <= 128 && seq_k <= 128 && head_dim <= 128) {
    O_ref.resize(q_size);
    reference_flash_attention(batch, heads, seq_q, seq_k, head_dim,
                              Q.data(), K.data(), V.data(), O_ref.data(), scale, causal);
  }

  auto info = m5_gemm::cpu_info();
  std::cout << "CPU: " << info.brand << "\n";
  std::cout << "ARM64=" << info.arm64 << " NEON=" << info.neon
            << " logical_threads=" << info.logical_threads
            << " Metal=" << m5_gemm::metal_available() << "\n";
  std::cout << "Problem: flash batch=" << batch << " heads=" << heads
            << " seq_q=" << seq_q << " seq_k=" << seq_k
            << " head_dim=" << head_dim << " causal=" << causal
            << " trials=" << trials << " backend=metal\n";

  double warmup_gpu = 0.0;
  if (!m5_gemm::flash_attention_metal(batch, heads, seq_q, seq_k, head_dim,
                                      Q.data(), K.data(), V.data(), O.data(),
                                      scale, causal, &warmup_gpu)) {
    std::cerr << "Metal Flash Attention is unavailable or command submission failed\n";
    return 1;
  }
  if (!O_ref.empty()) {
    const float err = max_abs_diff(O, O_ref);
    std::cout << "max_abs_error=" << err << "\n";
    if (err > 2e-3f) {
      std::cerr << "validation failed\n";
      return 1;
    }
  }

  double best = 1e100;
  for (int t = 0; t < trials; ++t) {
    double seconds = 0.0;
    if (!m5_gemm::flash_attention_metal(batch, heads, seq_q, seq_k, head_dim,
                                        Q.data(), K.data(), V.data(), O.data(),
                                        scale, causal, &seconds)) {
      return 1;
    }
    best = std::min(best, seconds);
    const double flops = 4.0 * batch * heads * seq_q * seq_k * head_dim;
    std::cout << "trial " << t << ": " << std::fixed << std::setprecision(3)
              << seconds * 1e3 << " ms, " << flops / seconds / 1e9 << " GFLOP/s\n";
  }
  const double flops = 4.0 * batch * heads * seq_q * seq_k * head_dim;
  std::cout << "best: " << std::fixed << std::setprecision(3) << best * 1e3
            << " ms, " << flops / best / 1e9 << " GFLOP/s\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string op = arg_string(argc, argv, "--op", "gemm");
  if (op == "flash" || op == "attention" || op == "flash-attention") return run_flash(argc, argv);
  return run_gemm(argc, argv);
}
