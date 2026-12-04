#include "m3_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace m3 {
namespace {

constexpr int kW1 = 64;    // att.w1 / a1 inner dim
constexpr int kV1 = 32;    // att.v1 inner dim
constexpr int kG1 = 128;   // att.g1 inner dim
constexpr float kLnEps = 1e-5f;
constexpr double kGroupEps = 64e-5;  // GroupNorm eps is a double in ATen

// M2 accumulates its small fp32 GEMM/BMM/WKV dots in float32 (matching
// PyTorch's MKL/ATen float32 kernels).  Keep the same Accum type here: the
// whole point of this file is bit-faithful reuse of M2's arithmetic.
using Accum = float;

uint64_t now_ns() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

// RAII scope timer: adds its wall time to `*dest` on destruction when enabled.
struct StageClock {
  const bool on;
  const uint64_t start_ns;
  uint64_t* const dest;
  StageClock(bool enabled, uint64_t* target)
      : on(enabled), start_ns(enabled ? now_ns() : 0), dest(target) {}
  ~StageClock() {
    if (on) *dest += now_ns() - start_ns;
  }
  StageClock(const StageClock&) = delete;
  StageClock& operator=(const StageClock&) = delete;
};

int checked_int(uint64_t value, const std::string& what) {
  if (value > uint64_t(1) << 31) fail(what + ": dimension overflow");
  return int(value);
}

uint64_t section_count(const r8rk::SectionEntry& entry) {
  uint64_t total = 1;
  for (uint32_t i = 0; i < entry.rank; ++i) total *= entry.dims[i];
  return total;
}

std::vector<float> read_fp32_vector(const r8rk::PackedFile& pack, const std::string& name,
                                    int expected) {
  const r8rk::SectionEntry& entry = pack.require(name);
  if (entry.dtype != uint32_t(r8rk::DType::Fp32) || entry.rank != 1)
    fail(name + ": expected rank-1 fp32");
  if (checked_int(section_count(entry), name) != expected)
    fail(name + ": unexpected element count");
  std::vector<float> out(static_cast<size_t>(expected));
  std::memcpy(out.data(), pack.data(entry), static_cast<size_t>(expected) * sizeof(float));
  return out;
}

m2::SmallMat read_small_matrix(const r8rk::PackedFile& pack, const std::string& name,
                               int rows, int cols) {
  const r8rk::SectionEntry& entry = pack.require(name);
  if (entry.dtype != uint32_t(r8rk::DType::Fp32) || entry.rank != 2)
    fail(name + ": expected rank-2 fp32");
  if (checked_int(entry.dims[0], name) != rows ||
      checked_int(entry.dims[1], name) != cols)
    fail(name + ": unexpected shape");
  m2::SmallMat out;
  out.rows = rows;
  out.cols = cols;
  out.v.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  std::memcpy(out.v.data(), pack.data(entry), out.v.size() * sizeof(float));
  return out;
}

// --- ATen CPU RowwiseMoments port, copied verbatim from M2. -----------------
struct Moments {
  float mean;
  float var;
};

int floor_log2_plus_one(int64_t value) {
  int result = 0;
  while (value > 0) {
    value >>= 1;
    ++result;
  }
  return result;
}

int ceil_log2(int64_t value) {
  if (value <= 2) return 1;
  return floor_log2_plus_one(value - 1);
}

void add_moments_vec(int64_t m0_add, const float* m1_add, const float* m2_add,
                     int64_t& m0, float* m1, float* m2, int lanes) {
  const int64_t n = m0 + m0_add;
  const float c = n == 0 ? 0.0f : float(m0_add) / float(n);
  float delta[16], m2_tmp[16], c_delta[16], m0_delta[16];
  for (int i = 0; i < lanes; ++i) {
    delta[i] = m1_add[i] - m1[i];
    m2_tmp[i] = m2[i] + m2_add[i];
    c_delta[i] = c * delta[i];
    m0_delta[i] = delta[i] * float(m0);
  }
  for (int i = 0; i < lanes; ++i) {
    m1[i] = m1[i] + c_delta[i];
    m2[i] = std::fma(m0_delta[i], c_delta[i], m2_tmp[i]);
  }
  m0 = n;
}

void add_moments_scalar(int64_t m0_add, float m1_add, float m2_add, int64_t& m0,
                        float& m1, float& m2) {
  const int64_t n = m0 + m0_add;
  const float c = n == 0 ? 0.0f : float(m0_add) / float(n);
  const float delta = m1_add - m1;
  m1 = std::fma(c, delta, m1);
  m2 = m2 + std::fma(delta * delta, c * float(m0), m2_add);
  m0 = n;
}

Moments rowwise_moments(const float* x, int n) {
  constexpr int kVec = 8;
  constexpr int kChunk = 16;
  const int64_t vectors = n / kVec;
  const int64_t chunks = (vectors + kChunk - 1) / kChunk;
  const int depth = ceil_log2(chunks);
  std::vector<int64_t> m0_stack(static_cast<size_t>(depth), 0);
  std::vector<float> m1_stack(static_cast<size_t>(depth) * kVec, 0.0f);
  std::vector<float> m2_stack(static_cast<size_t>(depth) * kVec, 0.0f);
  const float c_vecs[kChunk] = {
      1.0f / 1.0f,  1.0f / 2.0f,  1.0f / 3.0f,  1.0f / 4.0f,
      1.0f / 5.0f,  1.0f / 6.0f,  1.0f / 7.0f,  1.0f / 8.0f,
      1.0f / 9.0f,  1.0f / 10.0f, 1.0f / 11.0f, 1.0f / 12.0f,
      1.0f / 13.0f, 1.0f / 14.0f, 1.0f / 15.0f, 1.0f / 16.0f};

  for (int64_t chunk = 0; chunk < chunks; ++chunk) {
    const float* base = x + chunk * kChunk * kVec;
    const int count = int(std::min<int64_t>(kChunk, vectors - chunk * kChunk));
    float m1_vec[kVec] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m2_vec[kVec] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < count; ++j) {
      const float* xv = base + j * kVec;
      const float tmp = c_vecs[j];
      float delta[kVec], delta2[kVec];
      for (int lane = 0; lane < kVec; ++lane) {
        delta[lane] = xv[lane] - m1_vec[lane];
        m1_vec[lane] = std::fma(tmp, delta[lane], m1_vec[lane]);
        delta2[lane] = xv[lane] - m1_vec[lane];
        m2_vec[lane] = std::fma(delta[lane], delta2[lane], m2_vec[lane]);
      }
    }
    add_moments_vec(count, m1_vec, m2_vec, m0_stack[0], &m1_stack[0], &m2_stack[0], kVec);

    int64_t mask = chunk + 1;
    for (int level = 1; level < depth && (mask & 1) == 0; ++level) {
      float* m1_lower = &m1_stack[static_cast<size_t>(level - 1) * kVec];
      float* m2_lower = &m2_stack[static_cast<size_t>(level - 1) * kVec];
      float* m1_upper = &m1_stack[static_cast<size_t>(level) * kVec];
      float* m2_upper = &m2_stack[static_cast<size_t>(level) * kVec];
      add_moments_vec(m0_stack[level - 1], m1_lower, m2_lower, m0_stack[level], m1_upper,
                      m2_upper, kVec);
      m0_stack[level - 1] = 0;
      std::fill(m1_lower, m1_lower + kVec, 0.0f);
      std::fill(m2_lower, m2_lower + kVec, 0.0f);
      mask >>= 1;
    }
  }
  for (int level = 1; level < depth; ++level) {
    add_moments_vec(m0_stack[level], &m1_stack[static_cast<size_t>(level) * kVec],
                    &m2_stack[static_cast<size_t>(level) * kVec], m0_stack[0],
                    &m1_stack[0], &m2_stack[0], kVec);
  }

  int64_t m0 = 0;
  float m1 = 0.0f;
  float m2 = 0.0f;
  for (int i = int(vectors) * kVec; i < n; ++i) {
    const float value = x[i];
    const float delta = value - m1;
    ++m0;
    m1 += delta / float(m0);
    m2 += delta * (value - m1);
  }
  const int64_t m0_add = vectors * kVec / kVec;
  for (int lane = 0; lane < kVec; ++lane) {
    add_moments_scalar(m0_add, m1_stack[size_t(lane)], m2_stack[size_t(lane)], m0, m1, m2);
  }
  return Moments{m1, m2 / float(n)};
}

void layer_norm(const float* x, const float* weight, const float* bias, int n, float* out) {
  const Moments moments = rowwise_moments(x, n);
  const float rstd = 1.0f / std::sqrt(moments.var + kLnEps);
  const float bias_term = -moments.mean;
  for (int i = 0; i < n; ++i) {
    const float shifted = x[i] + bias_term;
    const float scaled = shifted * rstd;
    out[i] = std::fma(scaled, weight[i], bias[i]);
  }
}

void group_norm(const float* x, const float* weight, const float* bias, int groups,
                int group_size, float* out) {
  for (int g = 0; g < groups; ++g) {
    const float* source = x + g * group_size;
    float* target = out + g * group_size;
    const Moments moments = rowwise_moments(source, group_size);
    const float rstd =
        float(1.0 / std::sqrt(double(std::max(moments.var, 0.0f)) + kGroupEps));
    for (int j = 0; j < group_size; ++j) {
      const int channel = g * group_size + j;
      const float scale = rstd * weight[channel];
      const float offset = -scale * moments.mean + bias[channel];
      target[j] = scale * source[j] + offset;
    }
  }
}

// y[n] = sum_k x[k] * m[k][n] for the small fp32 LoRA / gate matrices.
//
// The old form looped n-outer and walked m with a k*N stride, i.e. one fresh
// cache line per multiply (~340 MB of needless traffic per decode token on the
// RK3588).  Sweeping the weights row by row instead streams them once and lets
// the inner n-loop vectorise.  For every output n the accumulation still runs
// k = 0..K-1 in ascending order, so the result is bit-identical to before.
// y[n] = sum_k x[k] * m[k][n] for the small fp32 LoRA / gate matrices.
//
// Weights are swept row by row (k outer, n inner): a fully sequential stream,
// which measured ~4x faster on the RK3588 than the old n-outer form whose
// k*N stride cost one cache line per multiply.  For every output n the
// accumulation still runs k = 0..K-1 ascending, so the result is bit-identical
// to the old order.  A register-tiled n-block variant was measured and is much
// slower here: the LoRA matrices (1.8 MB per layer) do not fit in cache, so the
// 64-byte-strided walk it needs turns a sequential stream into a random one.
void matvec(const float* x, const m2::SmallMat& matrix, float* y) {
  const int K = matrix.rows;
  const int N = matrix.cols;
  const float* w = matrix.v.data();
#if defined(__aarch64__)
  // k-outer / n-inner streaming sweep (see comment above) with a hand-written
  // 4-wide inner loop.  GCC does not vectorise the plain form of this loop
  // (possible y/weight aliasing), and the resulting scalar code was the last
  // real hot spot.  mul and add stay separate, so nothing changes numerically.
  for (int n = 0; n < N; ++n) y[n] = 0.0f;
  for (int k = 0; k < K; ++k) {
    const float32x4_t vx = vdupq_n_f32(x[k]);
    const float* row = w + static_cast<size_t>(k) * static_cast<size_t>(N);
    int n = 0;
    for (; n + 4 <= N; n += 4) {
      vst1q_f32(y + n, vaddq_f32(vld1q_f32(y + n), vmulq_f32(vx, vld1q_f32(row + n))));
    }
    for (; n < N; ++n) y[n] += x[k] * row[n];
  }
#else
  for (int n = 0; n < N; ++n) y[n] = 0.0f;
  for (int k = 0; k < K; ++k) {
    const float xk = x[k];
    const float* row = w + static_cast<size_t>(k) * static_cast<size_t>(N);
    for (int n = 0; n < N; ++n) y[n] += xk * row[n];
  }
#endif
}

// WKV7 state update for one head in O(HS^2) instead of O(HS^3).
//
// The M2 port updates the state through the dense HS x HS x HS product
//   next[i][j] = state[i][j]*decay[j] + (state @ ((-kk) (kk*a)^T))[i][j] + v[i]*k[j]
// whose middle term is rank 1: it equals sa[i]*(kk[j]*a[j]) with
//   sa[i] = sum_j state[i][j] * (-kk[j]).
// So the whole recurrence is
//   next[i][j] = state[i][j]*decay[j] + sa[i]*(kk[j]*a[j]) + v[i]*k[j]
//   out[i]     = sum_j next[i][j] * r[j]
// and can be done in place in one pass over j with no HS x HS temporaries.
// Only the summation order of sa[] and out[] differs from M2 (4 NEON lanes
// rather than one serial float accumulator), i.e. fp32 rounding level.
void wkv_head_update(float* state, const float* kk, const float* avec,
                     const float* k, const float* v, const float* r,
                     const float* decay, float* nkk, float* kka, float* sa,
                     int n, float* out) {
  for (int j = 0; j < n; ++j) {
    nkk[j] = -kk[j];
    kka[j] = kk[j] * avec[j];
  }
  for (int i = 0; i < n; ++i) {
    const float* row = state + static_cast<size_t>(i) * static_cast<size_t>(n);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int j = 0;
    for (; j + 4 <= n; j += 4) {
      a0 += row[j] * nkk[j];
      a1 += row[j + 1] * nkk[j + 1];
      a2 += row[j + 2] * nkk[j + 2];
      a3 += row[j + 3] * nkk[j + 3];
    }
    float sum = (a0 + a1) + (a2 + a3);
    for (; j < n; ++j) sum += row[j] * nkk[j];
    sa[i] = sum;
  }
  for (int i = 0; i < n; ++i) {
    float* row = state + static_cast<size_t>(i) * static_cast<size_t>(n);
    const float sai = sa[i];
    const float vi = v[i];
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    int j = 0;
    for (; j + 4 <= n; j += 4) {
      const float t0 = row[j] * decay[j] + sai * kka[j] + vi * k[j];
      const float t1 = row[j + 1] * decay[j + 1] + sai * kka[j + 1] + vi * k[j + 1];
      const float t2 = row[j + 2] * decay[j + 2] + sai * kka[j + 2] + vi * k[j + 2];
      const float t3 = row[j + 3] * decay[j + 3] + sai * kka[j + 3] + vi * k[j + 3];
      row[j] = t0;
      row[j + 1] = t1;
      row[j + 2] = t2;
      row[j + 3] = t3;
      b0 += t0 * r[j];
      b1 += t1 * r[j + 1];
      b2 += t2 * r[j + 2];
      b3 += t3 * r[j + 3];
    }
    float sum = (b0 + b1) + (b2 + b3);
    for (; j < n; ++j) {
      const float t = row[j] * decay[j] + sai * kka[j] + vi * k[j];
      row[j] = t;
      sum += t * r[j];
    }
    out[i] = sum;
  }
}

float sigmoid(float value) { return 1.0f / (1.0f + std::exp(-value)); }



}  // namespace

Model::Model(const r8rk::PackedFile& pack, const WeightTable& weights,
             MatMulBackend* backend, const m2::Model* reference, bool crosscheck)
    : dims_(pack.dims()), weights_(&weights), backend_(backend), reference_(reference),
      crosscheck_enabled_(crosscheck) {
  if (backend_ == nullptr) fail("M3 model: null backend");
  if (pack.header().n_cores != 3) fail("M3 model: pack is not a 3-core pack");
  if (weights.n_layer() != dims_.n_layer) fail("M3 model: weight table layer mismatch");
  if (crosscheck_enabled_ && reference_ == nullptr)
    fail("M3 model: crosscheck requires an M2 reference model");

  const int E = dims_.n_embd;
  const int F = dims_.ffn_hidden;
  for (int i = 0; i < 3; ++i) {
    qkv_qa_[i].assign(static_cast<size_t>(E), 0);
    qkv_acc_[i].assign(static_cast<size_t>(E), 0);
  }

  const r8rk::SectionEntry& emb_entry = pack.require("emb.f16");
  emb_ = pack.data(emb_entry);
  const r8rk::SectionEntry& deep_entry = pack.require("deepembed.f16");
  deep_ = pack.data(deep_entry);
  ln_out_w_ = read_fp32_vector(pack, "ln_out.weight", E);
  ln_out_b_ = read_fp32_vector(pack, "ln_out.bias", E);

  layers_.resize(static_cast<size_t>(dims_.n_layer));
  for (int layer = 0; layer < dims_.n_layer; ++layer) {
    LayerWeights& w = layers_[size_t(layer)];
    const std::string p = "L" + std::string(layer < 10 ? "0" : "") + std::to_string(layer);
    const std::string att = p + ".att.";
    const std::string ffn = p + ".ffn.";
    w.ln1_w = read_fp32_vector(pack, p + ".ln1.w", E);
    w.ln1_b = read_fp32_vector(pack, p + ".ln1.b", E);
    w.ln2_w = read_fp32_vector(pack, p + ".ln2.w", E);
    w.ln2_b = read_fp32_vector(pack, p + ".ln2.b", E);
    w.ln_x_w = read_fp32_vector(pack, p + ".att.ln_x.w", E);
    w.ln_x_b = read_fp32_vector(pack, p + ".att.ln_x.b", E);
    w.x_r = read_fp32_vector(pack, att + "x_r", E);
    w.x_w = read_fp32_vector(pack, att + "x_w", E);
    w.x_k = read_fp32_vector(pack, att + "x_k", E);
    w.x_v = read_fp32_vector(pack, att + "x_v", E);
    w.x_a = read_fp32_vector(pack, att + "x_a", E);
    w.x_g = read_fp32_vector(pack, att + "x_g", E);
    w.w0 = read_fp32_vector(pack, att + "w0", E);
    w.a0 = read_fp32_vector(pack, att + "a0", E);
    w.v0 = read_fp32_vector(pack, att + "v0", E);
    w.k_k = read_fp32_vector(pack, att + "k_k", E);
    w.k_a = read_fp32_vector(pack, att + "k_a", E);
    w.r_k = read_fp32_vector(pack, att + "r_k", E);
    w.ffn_x_k = read_fp32_vector(pack, ffn + "x_k", E);
    w.w1 = read_small_matrix(pack, att + "w1", E, kW1);
    w.w2 = read_small_matrix(pack, att + "w2", kW1, E);
    w.a1 = read_small_matrix(pack, att + "a1", E, kW1);
    w.a2 = read_small_matrix(pack, att + "a2", kW1, E);
    w.v1 = read_small_matrix(pack, att + "v1", E, kV1);
    w.v2 = read_small_matrix(pack, att + "v2", kV1, E);
    w.g1 = read_small_matrix(pack, att + "g1", E, kG1);
    w.g2 = read_small_matrix(pack, att + "g2", kG1, E);
    (void)F;
  }
}

void Model::reset_state(m2::State* state) const {
  if (state == nullptr) fail("M3 reset_state: null state");
  state->resize(static_cast<size_t>(dims_.n_layer));
  for (m2::LayerState& layer : *state)
    layer.reset(dims_.n_embd, dims_.n_head, dims_.head_size);
}

void Model::linear(int layer, int matrix_id, const float* x, float* out, int step,
                   m2::TraceWriter* trace) {
  const uint64_t timing_start = timing_enabled_ ? now_ns() : 0;
  const int slot = slot_of(layer, matrix_id, dims_.n_layer);
  const QuantSlices& q = weights_->at_slot(slot);
  std::vector<int8_t> qa;
  float act_scale = 0.0f;
  {
    StageClock clock(timing_enabled_, &timing_.quant_ns);
    act_scale = quantize_activation(x, q.K, &qa);
  }
  std::vector<int32_t> acc(static_cast<size_t>(q.N), 0);
  std::string error;
  bool ran = false;
  {
    StageClock clock(timing_enabled_, &timing_.dispatch_ns);
    ran = backend_->run(slot, qa.data(), acc.data(), &error);
  }
  if (!ran) fail("M3 matmul failed (slot=" + std::to_string(slot) + "): " + error);
  ++projections_.calls[matrix_id];
  ++projections_.rows[matrix_id];

  {
    StageClock clock(timing_enabled_, &timing_.dequant_ns);
    for (int n = 0; n < q.N; ++n) {
      const float dequantized = float(acc[size_t(n)]) * act_scale;
      out[n] = dequantized * q.scale[size_t(n)];
    }
  }
  if (trace != nullptr) {
    trace->record(step, layer, matrix_id, x, qa.data(), act_scale, acc.data(),
                  q.scale.data(), q.K, q.N);
  }
  if (timing_enabled_) {
    const uint64_t elapsed = now_ns() - timing_start;
    if (matrix_id == m2::kMatHead) {
      timing_.head_npu_ns += elapsed;
      ++timing_.head_calls;
    } else if (matrix_id == m2::kMatFfnKey || matrix_id == m2::kMatFfnValue) {
      timing_.channelmix_npu_ns += elapsed;
      ++timing_.channelmix_calls;
    } else {
      timing_.timemix_npu_ns += elapsed;
      ++timing_.timemix_calls;
    }
  }
  if (!crosscheck_enabled_) return;
  if (reference_ == nullptr) fail("M3 crosscheck: null reference");

  const m2::QuantMat& qm = reference_->matrix(layer, matrix_id);
  if (qm.K != q.K || qm.N != q.N) fail("M3 crosscheck: M2 matrix shape mismatch");
  std::vector<int32_t> cpu_acc(static_cast<size_t>(q.N), 0);
  for (int k = 0; k < q.K; ++k) {
    const int32_t lhs = int32_t(qa[size_t(k)]);
    const int8_t* row = qm.q.data() + size_t(k) * size_t(q.N);
    for (int n = 0; n < q.N; ++n) cpu_acc[size_t(n)] += lhs * int32_t(row[size_t(n)]);
  }
  std::vector<float> cpu_out(static_cast<size_t>(q.N), 0.0f);
  reference_->quantized_linear(qm, x, cpu_out.data(), step, layer, matrix_id, nullptr);

  ++crosscheck_.calls;
  bool int_bad = false;
  bool float_bad = false;
  for (int n = 0; n < q.N; ++n) {
    const int64_t delta = int64_t(acc[size_t(n)]) - int64_t(cpu_acc[size_t(n)]);
    const int64_t abs_delta = delta < 0 ? -delta : delta;
    if (abs_delta > crosscheck_.max_int_abs_err) crosscheck_.max_int_abs_err = abs_delta;
    if (abs_delta != 0) {
      ++crosscheck_.int_mismatch_values;
      if (!int_bad) {
        int_bad = true;
        if (!crosscheck_.has_first) {
          crosscheck_.has_first = true;
          crosscheck_.first_step = step;
          crosscheck_.first_layer = layer;
          crosscheck_.first_matrix = matrix_id;
          crosscheck_.first_n = n;
          crosscheck_.first_npu = acc[size_t(n)];
          crosscheck_.first_cpu = cpu_acc[size_t(n)];
        }
      }
    }
    const float float_delta = out[n] - cpu_out[size_t(n)];
    const double abs_float_delta = std::fabs(double(float_delta));
    if (abs_float_delta > crosscheck_.max_float_abs_err)
      crosscheck_.max_float_abs_err = abs_float_delta;
    if (std::memcmp(&out[n], &cpu_out[size_t(n)], sizeof(float)) != 0) {
      ++crosscheck_.float_mismatch_values;
      if (!float_bad) {
        float_bad = true;
        if (!crosscheck_.has_first) {
          crosscheck_.has_first = true;
          crosscheck_.first_step = step;
          crosscheck_.first_layer = layer;
          crosscheck_.first_matrix = matrix_id;
          crosscheck_.first_n = n;
          crosscheck_.first_npu = acc[size_t(n)];
          crosscheck_.first_cpu = cpu_acc[size_t(n)];
          crosscheck_.first_npu_float = out[n];
          crosscheck_.first_cpu_float = cpu_out[size_t(n)];
        }
      }
    }
  }
  if (int_bad) ++crosscheck_.int_mismatch_calls;
  if (float_bad) ++crosscheck_.float_mismatch_calls;
}

void Model::step(int token_id, m2::State* state, std::vector<float>* logits,
                 int step_index, m2::TraceWriter* trace) {
  const uint64_t step_start = timing_enabled_ ? now_ns() : 0;
  const int E = dims_.n_embd;
  const int H = dims_.n_head;
  const int HS = dims_.head_size;
  const int F = dims_.ffn_hidden;
  const int V = dims_.vocab_size;
  if (state == nullptr) fail("M3 step: null state");
  if (logits == nullptr) fail("M3 step: null logits");
  if (token_id < 0 || token_id >= V) fail("M3 step: token id out of range");

  const size_t e = static_cast<size_t>(E);
  const size_t f = static_cast<size_t>(F);
  const size_t hs = static_cast<size_t>(HS);
  // All decode scratch lives in scratch_ (sized once, reused per token).
  StepScratch& sc = scratch_;
  if (sc.x.size() != e) {
    sc.x.resize(e);
    sc.block_input.resize(e);
    sc.xx.resize(e);
    sc.shift.resize(e);
    sc.xr.resize(e);
    sc.xw.resize(e);
    sc.xk.resize(e);
    sc.xv.resize(e);
    sc.xa.resize(e);
    sc.xg.resize(e);
    sc.r.resize(e);
    sc.k.resize(e);
    sc.v.resize(e);
    sc.wvec.resize(e);
    sc.avec.resize(e);
    sc.gvec.resize(e);
    sc.kk.resize(e);
    sc.decay.resize(e);
    sc.gn.resize(e);
    sc.og.resize(e);
    sc.fx.resize(e);
    sc.fk.resize(e);
    sc.act.resize(f);
    sc.ffn_out.resize(e);
    sc.v_first.resize(e);
    sc.fkey_out.resize(f);
    sc.w1_out.resize(static_cast<size_t>(kW1));
    sc.a1_out.resize(static_cast<size_t>(kW1));
    sc.g1_out.resize(static_cast<size_t>(kG1));
    sc.v1_out.resize(static_cast<size_t>(kV1));
    sc.v2_out.resize(e);
    sc.wkv_nkk.resize(hs);
    sc.wkv_kka.resize(hs);
    sc.wkv_sa.resize(hs);
    sc.att_input.resize(e);
    sc.ffn_input.resize(e);
    sc.gate_v.resize(e);
  }
  std::vector<float>& x = sc.x;
  std::vector<float>& block_input = sc.block_input;
  std::vector<float>& xx = sc.xx;
  std::vector<float>& shift = sc.shift;
  std::vector<float>& xr = sc.xr;
  std::vector<float>& xw = sc.xw;
  std::vector<float>& xk = sc.xk;
  std::vector<float>& xv = sc.xv;
  std::vector<float>& xa = sc.xa;
  std::vector<float>& xg = sc.xg;
  std::vector<float>& r = sc.r;
  std::vector<float>& k = sc.k;
  std::vector<float>& v = sc.v;
  std::vector<float>& wvec = sc.wvec;
  std::vector<float>& avec = sc.avec;
  std::vector<float>& gvec = sc.gvec;
  std::vector<float>& kk = sc.kk;
  std::vector<float>& decay = sc.decay;
  std::vector<float>& gn = sc.gn;
  std::vector<float>& og = sc.og;
  std::vector<float>& fx = sc.fx;
  std::vector<float>& fk = sc.fk;
  std::vector<float>& act = sc.act;
  std::vector<float>& ffn_out = sc.ffn_out;
  std::vector<float>& v_first = sc.v_first;
  std::vector<float>& fkey_out = sc.fkey_out;
  std::vector<float>& w1_out = sc.w1_out;
  std::vector<float>& a1_out = sc.a1_out;
  std::vector<float>& g1_out = sc.g1_out;
  std::vector<float>& v1_out = sc.v1_out;
  std::vector<float>& v2_out = sc.v2_out;
  std::vector<float>& wkv_nkk = sc.wkv_nkk;
  std::vector<float>& wkv_kka = sc.wkv_kka;
  std::vector<float>& wkv_sa = sc.wkv_sa;
  std::vector<float>& gate_v = sc.gate_v;
  std::vector<float>& att_input = sc.att_input;
  std::vector<float>& ffn_input = sc.ffn_input;

  const uint8_t* emb_row = emb_ + size_t(token_id) * size_t(E) * 2u;
  {
    StageClock clock(timing_enabled_, &timing_.embed_ns);
    for (int i = 0; i < E; ++i) {
      uint16_t half;
      std::memcpy(&half, emb_row + size_t(i) * 2u, sizeof(half));
      x[size_t(i)] = r8rk::half_to_float(half);
    }
  }

  for (int layer = 0; layer < dims_.n_layer; ++layer) {
    const LayerWeights& lw = layers_[size_t(layer)];
    m2::LayerState& st = (*state)[size_t(layer)];
    {
      StageClock clock(timing_enabled_, &timing_.ln_ns);
      std::copy(x.begin(), x.end(), block_input.begin());
      layer_norm(x.data(), lw.ln1_w.data(), lw.ln1_b.data(), E, xx.data());
      att_input = xx;
    }
    {
      StageClock clock(timing_enabled_, &timing_.shift_ns);
      for (int i = 0; i < E; ++i) shift[size_t(i)] = st.att_prev[size_t(i)] - xx[size_t(i)];
      for (int i = 0; i < E; ++i) {
        const float s = shift[size_t(i)];
        xr[size_t(i)] = xx[size_t(i)] + s * lw.x_r[size_t(i)];
        xw[size_t(i)] = xx[size_t(i)] + s * lw.x_w[size_t(i)];
        xk[size_t(i)] = xx[size_t(i)] + s * lw.x_k[size_t(i)];
        xv[size_t(i)] = xx[size_t(i)] + s * lw.x_v[size_t(i)];
        xa[size_t(i)] = xx[size_t(i)] + s * lw.x_a[size_t(i)];
        xg[size_t(i)] = xx[size_t(i)] + s * lw.x_g[size_t(i)];
      }
    }

    // Zero-error overlap: the NPU starts on the three attention projections
    // while the CPU computes the w/a/g LoRA branches and the v-gate, none of
    // which depend on R/K/V.  No arithmetic order changes.
    const bool qkv_overlap = qkv_overlap_route(trace);
    if (qkv_overlap) {
      linear_qkv_begin(layer, xr.data(), xk.data(), xv.data(), r.data(), k.data(),
                       v.data(), step_index);
    } else if (qkv_merged_route(trace)) {
      linear_qkv(layer, xr.data(), xk.data(), xv.data(), r.data(), k.data(),
                 v.data(), step_index, trace);
    } else {
      linear(layer, m2::kMatR, xr.data(), r.data(), step_index, trace);
      linear(layer, m2::kMatK, xk.data(), k.data(), step_index, trace);
      linear(layer, m2::kMatV, xv.data(), v.data(), step_index, trace);
    }
    {
      StageClock clock(timing_enabled_, &timing_.lora_ns);
      matvec(xw.data(), lw.w1, w1_out.data());
    }
    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int i = 0; i < kW1; ++i) w1_out[size_t(i)] = std::tanh(w1_out[size_t(i)]);
    }
    {
      StageClock clock(timing_enabled_, &timing_.lora_ns);
      matvec(w1_out.data(), lw.w2, wvec.data());
    }

    {
      StageClock clock(timing_enabled_, &timing_.lora_ns);
      matvec(xa.data(), lw.a1, a1_out.data());
      matvec(a1_out.data(), lw.a2, v2_out.data());
    }
    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int i = 0; i < E; ++i)
        avec[size_t(i)] = sigmoid(lw.a0[size_t(i)] + v2_out[size_t(i)]);
    }

    {
      StageClock clock(timing_enabled_, &timing_.lora_ns);
      matvec(xg.data(), lw.g1, g1_out.data());
    }
    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int i = 0; i < kG1; ++i) g1_out[size_t(i)] = sigmoid(g1_out[size_t(i)]);
    }
    {
      StageClock clock(timing_enabled_, &timing_.lora_ns);
      matvec(g1_out.data(), lw.g2, gvec.data());
    }

    if (layer > 0) {
      StageClock clock(timing_enabled_, &timing_.lora_ns);
      matvec(xv.data(), lw.v1, v1_out.data());
      matvec(v1_out.data(), lw.v2, v2_out.data());
    }
    if (layer > 0) {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int i = 0; i < E; ++i) gate_v[size_t(i)] = sigmoid(lw.v0[size_t(i)] + v2_out[size_t(i)]);
    }

    if (qkv_overlap) linear_qkv_end(layer, r.data(), k.data(), v.data());
    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int h = 0; h < H; ++h) {
        double sum = 0.0;
        for (int j = 0; j < HS; ++j) {
          const int index = h * HS + j;
          const float value = k[size_t(index)] * lw.k_k[size_t(index)];
          kk[size_t(index)] = value;
          sum += double(value) * double(value);
        }
        const float norm = float(std::sqrt(sum));
        const float divisor = norm < 1e-12f ? 1e-12f : norm;
        for (int j = 0; j < HS; ++j) {
          const int index = h * HS + j;
          kk[size_t(index)] /= divisor;
        }
      }
      for (int i = 0; i < E; ++i) {
        k[size_t(i)] *= 1.0f + (avec[size_t(i)] - 1.0f) * lw.k_a[size_t(i)];
      }
    }


    if (layer == 0) {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      std::copy(v.begin(), v.end(), v_first.begin());
    } else {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int i = 0; i < E; ++i) {
        v[size_t(i)] = v[size_t(i)] + (v_first[size_t(i)] - v[size_t(i)]) * gate_v[size_t(i)];
      }
    }

    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int i = 0; i < E; ++i) {
        decay[size_t(i)] =
            std::exp(-0.606531f * sigmoid(lw.w0[size_t(i)] + wvec[size_t(i)]));
      }
    }

    const uint64_t wkv_start = timing_enabled_ ? now_ns() : 0;
    for (int h = 0; h < H; ++h) {
      const size_t off = static_cast<size_t>(h) * hs;
      wkv_head_update(st.wkv.data() + off * hs, kk.data() + off, avec.data() + off,
                      k.data() + off, v.data() + off, r.data() + off,
                      decay.data() + off, wkv_nkk.data(), wkv_kka.data(),
                      wkv_sa.data(), HS, xx.data() + off);
    }
    if (timing_enabled_) {
      timing_.wkv_cpu_ns += now_ns() - wkv_start;
      ++timing_.wkv_calls;
    }

    {
      StageClock clock(timing_enabled_, &timing_.gn_ns);
      group_norm(xx.data(), lw.ln_x_w.data(), lw.ln_x_b.data(), H, HS, gn.data());
    }
    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int h = 0; h < H; ++h) {
        Accum dot = Accum(0);
        for (int j = 0; j < HS; ++j) {
          const int index = h * HS + j;
          dot += Accum(r[size_t(index)]) * Accum(k[size_t(index)]) *
                 Accum(lw.r_k[size_t(index)]);
        }
        const float bonus = float(dot);
        for (int j = 0; j < HS; ++j) {
          const int index = h * HS + j;
          xx[size_t(index)] = gn[size_t(index)] + bonus * v[size_t(index)];
        }
      }
      for (int i = 0; i < E; ++i) og[size_t(i)] = xx[size_t(i)] * gvec[size_t(i)];
    }
    linear(layer, m2::kMatOut, og.data(), xx.data(), step_index, trace);
    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int i = 0; i < E; ++i) x[size_t(i)] = block_input[size_t(i)] + xx[size_t(i)];
      st.att_prev = att_input;
    }

    {
      StageClock clock(timing_enabled_, &timing_.ln_ns);
      layer_norm(x.data(), lw.ln2_w.data(), lw.ln2_b.data(), E, fx.data());
      ffn_input = fx;
    }
    {
      StageClock clock(timing_enabled_, &timing_.shift_ns);
      for (int i = 0; i < E; ++i) {
        fk[size_t(i)] = fx[size_t(i)] + (st.ffn_prev[size_t(i)] - fx[size_t(i)]) *
                                            lw.ffn_x_k[size_t(i)];
      }
    }
    linear(layer, m2::kMatFfnKey, fk.data(), fkey_out.data(), step_index, trace);
    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      for (int i = 0; i < F; ++i) {
        const float value = fkey_out[size_t(i)];
        act[size_t(i)] = value > 0.0f ? value * value : 0.0f;
      }
    }
    linear(layer, m2::kMatFfnValue, act.data(), ffn_out.data(), step_index, trace);
    const uint64_t deep_start = timing_enabled_ ? now_ns() : 0;
    const uint8_t* deep_row =
        deep_ + (size_t(token_id) * size_t(dims_.n_layer) + size_t(layer)) *
                    size_t(E) * 2u;
    for (int i = 0; i < E; ++i) {
      uint16_t half;
      std::memcpy(&half, deep_row + size_t(i) * 2u, sizeof(half));
      x[size_t(i)] += ffn_out[size_t(i)] * r8rk::half_to_float(half);
    }
    if (timing_enabled_) {
      timing_.deepembed_ns += now_ns() - deep_start;
      ++timing_.deepembed_calls;
    }
    {
      StageClock clock(timing_enabled_, &timing_.elem_ns);
      st.ffn_prev = ffn_input;
    }
  }

  {
    StageClock clock(timing_enabled_, &timing_.ln_ns);
    logits->resize(static_cast<size_t>(V));
    layer_norm(x.data(), ln_out_w_.data(), ln_out_b_.data(), E, fx.data());
  }
  linear(-1, m2::kMatHead, fx.data(), logits->data(), step_index, trace);
  if (timing_enabled_) {
    timing_.step_ns += now_ns() - step_start;
    ++timing_.steps;
  }
}

// M4: one real batched backend dispatch for all n rows of a matrix.
//
// Each row keeps its own per-token W8A8 activation scale, so the int8 codes are
// exactly the ones the M=1 path would produce for that row.  The rows are then
// packed as qa_rows = [n, K] and handed to MatMulBackend::run_batch(), which
// returns acc_rows = [n, N].  Dequantization is per row as well:
//   out[row, m] = acc[row, m] * act_scale[row] * weight_scale[m].
// No cross-row arithmetic is introduced anywhere in this helper.
// Option B: att.receptance / att.key / att.value in one backend dispatch.  The
// backend runs core c on matrix c with its FULL weight matrix; integer
// accumulation is exact, so the int32 accumulators and the fp32 output are
// bit-identical to three separate MK dispatches.  Quantisation and
// dequantisation stay per matrix (own act_scale, own per-channel scales), so
// the arithmetic is unchanged.
// Overlapped form.  begin(): quantise the three inputs and hand them to the
// backend, which starts the 3-core NPU job and returns immediately.  end():
// wait for the fence and dequantise.  Between the two the caller runs the w/a/g
// LoRA branches, which have no data dependency on R/K/V.
void Model::linear_qkv_begin(int layer, const float* xr, const float* xk,
                             const float* xv, float* r, float* k, float* v,
                             int step) {
  (void)r;
  (void)k;
  (void)v;
  (void)step;
  const uint64_t begin_ns = timing_enabled_ ? now_ns() : 0;
  const int ids[3] = {m2::kMatR, m2::kMatK, m2::kMatV};
  const float* inputs[3] = {xr, xk, xv};
  const int8_t* qa[3] = {nullptr, nullptr, nullptr};
  int32_t* acc[3] = {nullptr, nullptr, nullptr};
  for (int i = 0; i < 3; ++i) {
    qkv_slots_[i] = slot_of(layer, ids[i], dims_.n_layer);
    const QuantSlices& q = weights_->at_slot(qkv_slots_[i]);
    if (q.K > static_cast<int>(qkv_qa_[i].size()) ||
        q.N > static_cast<int>(qkv_acc_[i].size()))
      fail("M3 linear_qkv_begin: scratch too small");
    {
      StageClock clock(timing_enabled_, &timing_.quant_ns);
      qkv_act_scale_[i] = quantize_activation_into(inputs[i], q.K, qkv_qa_[i].data());
    }
    qa[i] = qkv_qa_[i].data();
    acc[i] = qkv_acc_[i].data();
  }
  const uint64_t submit_ns = timing_enabled_ ? now_ns() : 0;
  std::string error;
  bool submitted = false;
  {
    StageClock clock(timing_enabled_, &timing_.dispatch_ns);
    submitted = backend_->run_qkv_submit(qkv_slots_, qa, acc, &error);
  }
  if (!submitted) fail("M3 merged QKV submit failed: " + error);
  qkv_begin_ns_ = begin_ns;
  qkv_submit_ns_ = submit_ns;
}

void Model::linear_qkv_end(int layer, float* r, float* k, float* v) {
  (void)layer;
  const uint64_t wait_start = timing_enabled_ ? now_ns() : 0;
  std::string error;
  bool waited = false;
  {
    StageClock clock(timing_enabled_, &timing_.dispatch_ns);
    waited = backend_->run_qkv_wait(&error);
  }
  if (!waited) fail("M3 merged QKV wait failed: " + error);
  const uint64_t wait_done = timing_enabled_ ? now_ns() : 0;
  float* outputs[3] = {r, k, v};
  {
    StageClock clock(timing_enabled_, &timing_.dequant_ns);
    for (int i = 0; i < 3; ++i) {
      const QuantSlices& q = weights_->at_slot(qkv_slots_[i]);
      ++projections_.calls[q.matrix];
      ++projections_.rows[q.matrix];
      const float scale_act = qkv_act_scale_[i];
      for (int n = 0; n < q.N; ++n) {
        outputs[i][n] = (float(qkv_acc_[i][size_t(n)]) * scale_act) * q.scale[size_t(n)];
      }
    }
  }
  if (timing_enabled_) {
    const uint64_t done_ns = now_ns();
    // Only the blocked time lands in the timemix category, so the per-item
    // numbers still add up to step_ns; the hidden CPU work stays in its own
    // (lora/elem) buckets and the span is reported separately.
    timing_.timemix_npu_ns += (qkv_submit_ns_ - qkv_begin_ns_) +
                              (wait_done - wait_start) + (done_ns - wait_done);
    timing_.timemix_npu_span_ns += done_ns - qkv_begin_ns_;
    timing_.overlap_cpu_ns += wait_start - qkv_submit_ns_;
    timing_.timemix_calls += 3;
  }
}

void Model::linear_qkv(int layer, const float* xr, const float* xk,
                       const float* xv, float* r, float* k, float* v, int step,
                       m2::TraceWriter* trace) {
  if (trace != nullptr || crosscheck_enabled_) {
    linear(layer, m2::kMatR, xr, r, step, trace);
    linear(layer, m2::kMatK, xk, k, step, trace);
    linear(layer, m2::kMatV, xv, v, step, trace);
    return;
  }
  const uint64_t timing_start = timing_enabled_ ? now_ns() : 0;
  const int ids[3] = {m2::kMatR, m2::kMatK, m2::kMatV};
  const float* inputs[3] = {xr, xk, xv};
  float* outputs[3] = {r, k, v};
  int slots[3] = {0, 0, 0};
  const int8_t* qa[3] = {nullptr, nullptr, nullptr};
  int32_t* acc[3] = {nullptr, nullptr, nullptr};
  float act_scale[3] = {0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 3; ++i) {
    slots[i] = slot_of(layer, ids[i], dims_.n_layer);
    const QuantSlices& q = weights_->at_slot(slots[i]);
    if (q.K > static_cast<int>(qkv_qa_[i].size()) ||
        q.N > static_cast<int>(qkv_acc_[i].size()))
      fail("M3 linear_qkv: scratch too small");
    {
      StageClock clock(timing_enabled_, &timing_.quant_ns);
      act_scale[i] = quantize_activation_into(inputs[i], q.K, qkv_qa_[i].data());
    }
    qa[i] = qkv_qa_[i].data();
    acc[i] = qkv_acc_[i].data();
  }
  std::string error;
  bool ran = false;
  {
    StageClock clock(timing_enabled_, &timing_.dispatch_ns);
    ran = backend_->run_qkv(slots, qa, acc, &error);
  }
  if (!ran) fail("M3 merged QKV matmul failed: " + error);
  {
    StageClock clock(timing_enabled_, &timing_.dequant_ns);
    for (int i = 0; i < 3; ++i) {
      const QuantSlices& q = weights_->at_slot(slots[i]);
      ++projections_.calls[ids[i]];
      ++projections_.rows[ids[i]];
      const float scale_act = act_scale[i];
      for (int n = 0; n < q.N; ++n) {
        outputs[i][n] = (float(acc[i][n]) * scale_act) * q.scale[size_t(n)];
      }
    }
  }
  if (timing_enabled_) {
    timing_.timemix_npu_ns += now_ns() - timing_start;
    timing_.timemix_calls += 3;
  }
}

void Model::linear_batch(int layer, int matrix_id,
                         const std::vector<const float*>& x_rows,
                         const std::vector<float*>& out_rows, int step_index0,
                         m2::TraceWriter* trace) {
  const size_t rows = x_rows.size();
  if (rows != out_rows.size()) fail("M3 linear_batch: row count mismatch");
  if (rows == 0) fail("M3 linear_batch: empty batch");
  const int slot = slot_of(layer, matrix_id, dims_.n_layer);
  const QuantSlices& q = weights_->at_slot(slot);
  const size_t k = static_cast<size_t>(q.K);
  const size_t n = static_cast<size_t>(q.N);

  std::vector<int8_t> qa_rows(rows * k);
  std::vector<float> act_scale(rows);
  for (size_t row = 0; row < rows; ++row) {
    if (x_rows[row] == nullptr || out_rows[row] == nullptr)
      fail("M3 linear_batch: null row");
    act_scale[row] = quantize_activation_into(x_rows[row], q.K,
                                              qa_rows.data() + row * k);
  }

  std::vector<int32_t> acc_rows(rows * n);
  std::string error;
  if (!backend_->run_batch(slot, qa_rows.data(), static_cast<int>(rows),
                           acc_rows.data(), &error)) {
    fail("M3 batched matmul failed (slot=" + std::to_string(slot) +
         " rows=" + std::to_string(rows) + "): " + error);
  }
  ++projections_.calls[matrix_id];
  projections_.rows[matrix_id] += static_cast<uint64_t>(rows);
  ++projections_.batch_calls;
  projections_.batch_rows += static_cast<uint64_t>(rows);

  for (size_t row = 0; row < rows; ++row) {
    const int32_t* acc = acc_rows.data() + row * n;
    float* out = out_rows[row];
    for (int m = 0; m < q.N; ++m) {
      out[m] = (float(acc[m]) * act_scale[row]) * q.scale[static_cast<size_t>(m)];
    }
    if (trace != nullptr) {
      trace->record(step_index0 + static_cast<int>(row), layer, matrix_id,
                    x_rows[row], qa_rows.data() + row * k, act_scale[row], acc,
                    q.scale.data(), q.K, q.N);
    }
  }
}

void Model::step_batch(const int* token_ids, int n, m2::State* state,
                       std::vector<float>* logits, int step_index0,
                       m2::TraceWriter* trace) {
  if (state == nullptr) fail("M3 step_batch: null state");
  if (logits == nullptr) fail("M3 step_batch: null logits");
  if (token_ids == nullptr) fail("M3 step_batch: null token ids");
  if (n < 1 || n > kMaxBatch) fail("M3 step_batch: n out of range [1,16]");
  if (state->size() != static_cast<size_t>(dims_.n_layer))
    fail("M3 step_batch: state shape mismatch (call reset_state first)");

  const uint64_t step_start = timing_enabled_ ? now_ns() : 0;
  const int E = dims_.n_embd;
  const int H = dims_.n_head;
  const int HS = dims_.head_size;
  const int F = dims_.ffn_hidden;
  const int V = dims_.vocab_size;
  const size_t e = static_cast<size_t>(E);
  const size_t f = static_cast<size_t>(F);
  const size_t hs = static_cast<size_t>(HS);
  const size_t rows_n = static_cast<size_t>(n);
  for (int m = 0; m < n; ++m) {
    if (token_ids[m] < 0 || token_ids[m] >= V)
      fail("M3 step_batch: token id out of range");
  }

  auto make_rows = [rows_n](size_t width) {
    return std::vector<std::vector<float>>(rows_n, std::vector<float>(width, 0.0f));
  };
  std::vector<std::vector<float>> x = make_rows(e);
  std::vector<std::vector<float>> block_input = make_rows(e);
  std::vector<std::vector<float>> xx = make_rows(e);
  std::vector<std::vector<float>> xr = make_rows(e);
  std::vector<std::vector<float>> xw = make_rows(e);
  std::vector<std::vector<float>> xk = make_rows(e);
  std::vector<std::vector<float>> xv = make_rows(e);
  std::vector<std::vector<float>> xa = make_rows(e);
  std::vector<std::vector<float>> xg = make_rows(e);
  std::vector<std::vector<float>> r = make_rows(e);
  std::vector<std::vector<float>> k = make_rows(e);
  std::vector<std::vector<float>> v = make_rows(e);
  std::vector<std::vector<float>> wvec = make_rows(e);
  std::vector<std::vector<float>> avec = make_rows(e);
  std::vector<std::vector<float>> gvec = make_rows(e);
  std::vector<std::vector<float>> kk = make_rows(e);
  std::vector<std::vector<float>> decay = make_rows(e);
  std::vector<std::vector<float>> gn = make_rows(e);
  std::vector<std::vector<float>> og = make_rows(e);
  std::vector<std::vector<float>> fx = make_rows(e);
  std::vector<std::vector<float>> fk = make_rows(e);
  std::vector<std::vector<float>> act = make_rows(f);
  std::vector<std::vector<float>> ffn_out = make_rows(e);
  std::vector<std::vector<float>> v_first = make_rows(e);
  std::vector<std::vector<float>> fkey_out = make_rows(f);
  std::vector<std::vector<float>> w1_out = make_rows(static_cast<size_t>(kW1));
  std::vector<std::vector<float>> a1_out = make_rows(static_cast<size_t>(kW1));
  std::vector<std::vector<float>> g1_out = make_rows(static_cast<size_t>(kG1));
  std::vector<std::vector<float>> v1_out = make_rows(static_cast<size_t>(kV1));
  std::vector<std::vector<float>> v2_out = make_rows(e);
  // WKV is row-serial, so these scratch tensors are reused row by row exactly
  // like the M=1 path does token by token.
  std::vector<float> wkv_nkk(hs), wkv_kka(hs), wkv_sa(hs);
  std::vector<float> shift(e), prev_att(e), prev_ffn(e);

  for (int m = 0; m < n; ++m) {
    const uint8_t* emb_row = emb_ + size_t(token_ids[m]) * e * 2u;
    for (int i = 0; i < E; ++i) {
      uint16_t half;
      std::memcpy(&half, emb_row + size_t(i) * 2u, sizeof(half));
      x[size_t(m)][size_t(i)] = r8rk::half_to_float(half);
    }
  }

  for (int layer = 0; layer < dims_.n_layer; ++layer) {
    const LayerWeights& lw = layers_[static_cast<size_t>(layer)];
    m2::LayerState& st = (*state)[static_cast<size_t>(layer)];

    // Hand all n rows of one matrix to one batched backend dispatch.  Rows are
    // quantized independently (per-token act_scale) before the dispatch.
    auto project = [&](int matrix_id, std::vector<std::vector<float>>& input,
                       std::vector<std::vector<float>>& output) {
      std::vector<const float*> xs(rows_n);
      std::vector<float*> ys(rows_n);
      for (size_t m = 0; m < rows_n; ++m) {
        xs[m] = input[m].data();
        ys[m] = output[m].data();
      }
      linear_batch(layer, matrix_id, xs, ys, step_index0, trace);
    };

    // 1) Residual snapshot + LayerNorm for every row.  Layer-outer means all M
    //    rows are at the same residual-stream point here.
    for (size_t m = 0; m < rows_n; ++m) {
      std::copy(x[m].begin(), x[m].end(), block_input[m].begin());
      layer_norm(x[m].data(), lw.ln1_w.data(), lw.ln1_b.data(), E, xx[m].data());
    }

    // 2) Token shift for every row.  Row 0 uses the carried att_prev; row m>0
    //    uses row m-1's ln1 output, which is still in xx[m-1] here.  This is
    //    the within-chunk token shift; no padded row is ever consulted.
    prev_att = st.att_prev;
    for (size_t m = 0; m < rows_n; ++m) {
      const std::vector<float>& current = xx[m];
      for (int i = 0; i < E; ++i) {
        shift[static_cast<size_t>(i)] =
            prev_att[static_cast<size_t>(i)] - current[static_cast<size_t>(i)];
      }
      for (int i = 0; i < E; ++i) {
        const float s = shift[static_cast<size_t>(i)];
        const float value = current[static_cast<size_t>(i)];
        xr[m][static_cast<size_t>(i)] = value + s * lw.x_r[static_cast<size_t>(i)];
        xw[m][static_cast<size_t>(i)] = value + s * lw.x_w[static_cast<size_t>(i)];
        xk[m][static_cast<size_t>(i)] = value + s * lw.x_k[static_cast<size_t>(i)];
        xv[m][static_cast<size_t>(i)] = value + s * lw.x_v[static_cast<size_t>(i)];
        xa[m][static_cast<size_t>(i)] = value + s * lw.x_a[static_cast<size_t>(i)];
        xg[m][static_cast<size_t>(i)] = value + s * lw.x_g[static_cast<size_t>(i)];
      }
      prev_att = current;
    }
    // Commit from the last real row.  The value is last row's ln1 output,
    // identical to M2's `st.att_prev = att_input` for that token.
    st.att_prev = prev_att;

    // 3) R, K, V projections (all rows), then the small fp32 matvecs.
    project(m2::kMatR, xr, r);
    for (size_t m = 0; m < rows_n; ++m) {
      matvec(xw[m].data(), lw.w1, w1_out[m].data());
      for (int i = 0; i < kW1; ++i)
        w1_out[m][static_cast<size_t>(i)] =
            std::tanh(w1_out[m][static_cast<size_t>(i)]);
      matvec(w1_out[m].data(), lw.w2, wvec[m].data());
    }
    project(m2::kMatK, xk, k);
    project(m2::kMatV, xv, v);

    for (size_t m = 0; m < rows_n; ++m) {
      matvec(xa[m].data(), lw.a1, a1_out[m].data());
      matvec(a1_out[m].data(), lw.a2, v2_out[m].data());
      for (int i = 0; i < E; ++i) {
        avec[m][static_cast<size_t>(i)] =
            sigmoid(lw.a0[static_cast<size_t>(i)] + v2_out[m][static_cast<size_t>(i)]);
      }
      matvec(xg[m].data(), lw.g1, g1_out[m].data());
      for (int i = 0; i < kG1; ++i)
        g1_out[m][static_cast<size_t>(i)] =
            sigmoid(g1_out[m][static_cast<size_t>(i)]);
      matvec(g1_out[m].data(), lw.g2, gvec[m].data());
    }

    // kk = L2-normalize(k * k_k, per head), then the a-gated k rescale.
    for (size_t m = 0; m < rows_n; ++m) {
      for (int h = 0; h < H; ++h) {
        double sum = 0.0;
        for (int j = 0; j < HS; ++j) {
          const int index = h * HS + j;
          const float value = k[m][static_cast<size_t>(index)] *
                              lw.k_k[static_cast<size_t>(index)];
          kk[m][static_cast<size_t>(index)] = value;
          sum += double(value) * double(value);
        }
        const float norm = float(std::sqrt(sum));
        const float divisor = norm < 1e-12f ? 1e-12f : norm;
        for (int j = 0; j < HS; ++j) {
          const int index = h * HS + j;
          kk[m][static_cast<size_t>(index)] /= divisor;
        }
      }
      for (int i = 0; i < E; ++i) {
        k[m][static_cast<size_t>(i)] *=
            1.0f + (avec[m][static_cast<size_t>(i)] - 1.0f) *
                       lw.k_a[static_cast<size_t>(i)];
      }
    }

    for (size_t m = 0; m < rows_n; ++m) {
      if (layer == 0) {
        std::copy(v[m].begin(), v[m].end(), v_first[m].begin());
      } else {
        matvec(xv[m].data(), lw.v1, v1_out[m].data());
        matvec(v1_out[m].data(), lw.v2, v2_out[m].data());
        for (int i = 0; i < E; ++i) {
          const float gate =
              sigmoid(lw.v0[static_cast<size_t>(i)] + v2_out[m][static_cast<size_t>(i)]);
          v[m][static_cast<size_t>(i)] =
              v[m][static_cast<size_t>(i)] +
              (v_first[m][static_cast<size_t>(i)] - v[m][static_cast<size_t>(i)]) * gate;
        }
      }
      for (int i = 0; i < E; ++i) {
        decay[m][static_cast<size_t>(i)] =
            std::exp(-0.606531f *
                     sigmoid(lw.w0[static_cast<size_t>(i)] +
                             wvec[m][static_cast<size_t>(i)]));
      }
    }

    // 4) WKV7 recurrence: strictly row-serial.  Row m reads the state left by
    //    row m-1; the O(HS^2) rank-1 update is the same maths as the M=1 path.
    const uint64_t wkv_start = timing_enabled_ ? now_ns() : 0;
    for (size_t m = 0; m < rows_n; ++m) {
      for (int h = 0; h < H; ++h) {
        const size_t off = static_cast<size_t>(h) * hs;
        wkv_head_update(st.wkv.data() + off * hs, kk[m].data() + off,
                        avec[m].data() + off, k[m].data() + off, v[m].data() + off,
                        r[m].data() + off, decay[m].data() + off, wkv_nkk.data(),
                        wkv_kka.data(), wkv_sa.data(), HS, xx[m].data() + off);
      }
    }
    if (timing_enabled_) {
      timing_.wkv_cpu_ns += now_ns() - wkv_start;
      timing_.wkv_calls += static_cast<uint64_t>(rows_n);
    }

    for (size_t m = 0; m < rows_n; ++m) {
      group_norm(xx[m].data(), lw.ln_x_w.data(), lw.ln_x_b.data(), H, HS,
                 gn[m].data());
      for (int h = 0; h < H; ++h) {
        Accum dot = Accum(0);
        for (int j = 0; j < HS; ++j) {
          const int index = h * HS + j;
          dot += Accum(r[m][static_cast<size_t>(index)]) *
                 Accum(k[m][static_cast<size_t>(index)]) *
                 Accum(lw.r_k[static_cast<size_t>(index)]);
        }
        const float bonus = float(dot);
        for (int j = 0; j < HS; ++j) {
          const int index = h * HS + j;
          xx[m][static_cast<size_t>(index)] =
              gn[m][static_cast<size_t>(index)] +
              bonus * v[m][static_cast<size_t>(index)];
        }
      }
      for (int i = 0; i < E; ++i) {
        og[m][static_cast<size_t>(i)] =
            xx[m][static_cast<size_t>(i)] * gvec[m][static_cast<size_t>(i)];
      }
    }

    // att.output.w: one batched dispatch for all rows, exactly like R/K/V and
    // the ChannelMix matrices.  The WKV recurrence above is already complete,
    // so no cross-row dependency remains; the per-row arithmetic is unchanged.
    project(m2::kMatOut, og, xx);
    for (size_t m = 0; m < rows_n; ++m) {
      for (int i = 0; i < E; ++i) {
        x[m][static_cast<size_t>(i)] =
            block_input[m][static_cast<size_t>(i)] + xx[m][static_cast<size_t>(i)];
      }
    }

    // 5) ChannelMix + DeepEmbed, with the within-chunk ffn token shift built
    //    the same way as att_prev (row 0 carried, row m>0 previous row).
    prev_ffn = st.ffn_prev;
    for (size_t m = 0; m < rows_n; ++m) {
      layer_norm(x[m].data(), lw.ln2_w.data(), lw.ln2_b.data(), E, fx[m].data());
      for (int i = 0; i < E; ++i) {
        fk[m][static_cast<size_t>(i)] =
            fx[m][static_cast<size_t>(i)] +
            (prev_ffn[static_cast<size_t>(i)] - fx[m][static_cast<size_t>(i)]) *
                lw.ffn_x_k[static_cast<size_t>(i)];
      }
      prev_ffn = fx[m];
    }
    st.ffn_prev = prev_ffn;

    project(m2::kMatFfnKey, fk, fkey_out);
    for (size_t m = 0; m < rows_n; ++m) {
      for (int i = 0; i < F; ++i) {
        const float value = fkey_out[m][static_cast<size_t>(i)];
        act[m][static_cast<size_t>(i)] = value > 0.0f ? value * value : 0.0f;
      }
    }
    project(m2::kMatFfnValue, act, ffn_out);
    const uint64_t deep_start = timing_enabled_ ? now_ns() : 0;
    for (size_t m = 0; m < rows_n; ++m) {
      const uint8_t* deep_row =
          deep_ + (size_t(token_ids[m]) * size_t(dims_.n_layer) + size_t(layer)) *
                      e * 2u;
      for (int i = 0; i < E; ++i) {
        uint16_t half;
        std::memcpy(&half, deep_row + size_t(i) * 2u, sizeof(half));
        x[m][static_cast<size_t>(i)] +=
            ffn_out[m][static_cast<size_t>(i)] * r8rk::half_to_float(half);
      }
    }
    if (timing_enabled_) {
      timing_.deepembed_ns += now_ns() - deep_start;
      timing_.deepembed_calls += static_cast<uint64_t>(rows_n);
    }
  }

  // Head only for the last real row; the preceding rows still updated state.
  logits->resize(static_cast<size_t>(V));
  const size_t last = rows_n - 1;
  layer_norm(x[last].data(), ln_out_w_.data(), ln_out_b_.data(), E, fx[last].data());
  linear(-1, m2::kMatHead, fx[last].data(), logits->data(),
         step_index0 + n - 1, trace);
  if (timing_enabled_) {
    timing_.step_ns += now_ns() - step_start;
    timing_.steps += static_cast<uint64_t>(n);
  }
}

}  // namespace m3
