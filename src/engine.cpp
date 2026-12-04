#include "engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace m2 {
namespace {

// PyTorch's CPU small GEMMs/BMMs accumulate in float32 (MKL / ATen float
// kernels).  Matching that is required for bit-identical activation codes on
// the M1 pack: a double accumulator is *more accurate* but does not reproduce
// PyTorch's float32 rounding, which is what the int8 tie decisions depend on.
// Build with -DM2_DOUBLE_ACCUM only for the A/B diagnostic.
#ifdef M2_DOUBLE_ACCUM
using Accum = double;
#else
using Accum = float;
#endif

constexpr int kW1 = 64;    // att.w1 / a1 inner dim
constexpr int kV1 = 32;    // att.v1 inner dim
constexpr int kG1 = 128;   // att.g1 inner dim
constexpr float kLnEps = 1e-5f;
constexpr double kGroupEps = 64e-5;  // GroupNorm eps is a double in ATen

int checked_int(uint64_t value, const std::string& what) {
  if (value > uint64_t(1) << 31) r8rk::fail(what + ": dimension overflow");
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
    r8rk::fail(name + ": expected rank-1 fp32");
  if (checked_int(section_count(entry), name) != expected)
    r8rk::fail(name + ": unexpected element count");
  std::vector<float> out(static_cast<size_t>(expected));
  std::memcpy(out.data(), pack.data(entry), static_cast<size_t>(expected) * sizeof(float));
  return out;
}

SmallMat read_small_matrix(const r8rk::PackedFile& pack, const std::string& name, int rows,
                           int cols) {
  const r8rk::SectionEntry& entry = pack.require(name);
  if (entry.dtype != uint32_t(r8rk::DType::Fp32) || entry.rank != 2)
    r8rk::fail(name + ": expected rank-2 fp32");
  if (checked_int(entry.dims[0], name) != rows || checked_int(entry.dims[1], name) != cols)
    r8rk::fail(name + ": expected [" + std::to_string(rows) + "," + std::to_string(cols) + "]");
  SmallMat out;
  out.rows = rows;
  out.cols = cols;
  out.v.resize(static_cast<size_t>(rows) * static_cast<size_t>(cols));
  std::memcpy(out.v.data(), pack.data(entry), out.v.size() * sizeof(float));
  return out;
}

QuantMat read_quant_matrix(const r8rk::PackedFile& pack, const std::string& base) {
  QuantMat out;
  const r8rk::SectionEntry& first = pack.require(base + ".c0");
  const int n_sub = int(first.dims[0]) * 32;
  const int K = int(first.dims[1]) * 32;
  const int N = int(first.n_full);
  if (first.k_full != uint32_t(K)) r8rk::fail(base + ": k_full mismatch");
  if (n_sub * r8rk::kCores != N) r8rk::fail(base + ": N split mismatch");
  if (K % 32 != 0 || N % 32 != 0) r8rk::fail(base + ": K/N not 32 aligned");
  out.K = K;
  out.N = N;
  out.q.assign(static_cast<size_t>(K) * static_cast<size_t>(N), int8_t(0));
  out.scale.assign(static_cast<size_t>(N), 0.0f);
  const int kb_count = K / 32;
  const int nb_count = n_sub / 32;
  for (int core = 0; core < r8rk::kCores; ++core) {
    const r8rk::SectionEntry& entry = pack.require(base + ".c" + std::to_string(core));
    if (entry.quant != 1 || entry.dtype != uint32_t(r8rk::DType::Int8))
      r8rk::fail(base + ": not an int8 quantized section");
    if (int(entry.dims[0]) != nb_count || int(entry.dims[1]) != kb_count ||
        entry.dims[2] != 32 || entry.dims[3] != 32)
      r8rk::fail(base + ": unexpected NATIVE tile shape");
    if (entry.n_full != uint32_t(N) || entry.k_full != uint32_t(K))
      r8rk::fail(base + ": core slice disagrees on K/N");
    const uint8_t* packed = pack.data(entry);
    const size_t plane = size_t(kb_count) * 32u * 32u;
    for (int nb = 0; nb < nb_count; ++nb) {
      for (int kb = 0; kb < kb_count; ++kb) {
        const uint8_t* tile = packed + (size_t(nb) * plane + size_t(kb) * 32u * 32u);
        for (int ns = 0; ns < 32; ++ns) {
          const int n = core * n_sub + nb * 32 + ns;
          const uint8_t* row = tile + size_t(ns) * 32u;
          for (int ks = 0; ks < 32; ++ks) {
            const int k = kb * 32 + ks;
            out.q[size_t(k) * size_t(N) + size_t(n)] = static_cast<int8_t>(row[ks]);
          }
        }
      }
    }
    const float* scales = reinterpret_cast<const float*>(pack.scales(entry));
    if (scales == nullptr) r8rk::fail(base + ": missing scales");
    std::memcpy(out.scale.data() + size_t(core) * size_t(n_sub), scales,
                size_t(n_sub) * sizeof(float));
  }
  for (int n = 0; n < N; ++n) {
    if (!std::isfinite(out.scale[size_t(n)]) || out.scale[size_t(n)] <= 0.0f)
      r8rk::fail(base + ": invalid weight scale");
  }
  return out;
}

// ATen CPU `RowwiseMoments` (aten/src/ATen/native/cpu/moments_utils.h):
// AVX2 8-lane Welford with a 16-vector chunk cascade.  The exact operation
// order and the explicit FMAs matter: they determine the last float bits of
// mean/rstd, which decide INT8 activation ties downstream.
struct Moments {
  float mean;
  float var;
};

int floor_log2_plus_one(int64_t value) {  // ATen CeilLog2 for value > 2
  int result = 0;
  while (value > 0) {
    value >>= 1;
    ++result;
  }
  return result;  // for value = 5 -> 3, matching findLastSet(5)+1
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
  // GCC-contracted form observed in the ATen build:
  //   m1 += c * delta;  m2 += m2_add + delta*delta*c*m0;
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
    // PyTorch's AVX2 epilogue contracts the final multiply+add into an FMA.
    // Verified bit-exact against native_layer_norm on the M1 pack inputs.
    out[i] = std::fma(scaled, weight[i], bias[i]);
  }
}

void group_norm(const float* x, const float* weight, const float* bias, int groups,
                int group_size, float* out) {
  for (int g = 0; g < groups; ++g) {
    const float* source = x + g * group_size;
    float* target = out + g * group_size;
    const Moments moments = rowwise_moments(source, group_size);
    // GroupNorm's eps is a double parameter in ATen, so rstd is evaluated in
    // double and only then rounded to float (unlike LayerNorm).
    const float rstd =
        float(1.0 / std::sqrt(double(std::max(moments.var, 0.0f)) + kGroupEps));
    for (int j = 0; j < group_size; ++j) {
      const int channel = g * group_size + j;
      const float scale = rstd * weight[channel];
#ifdef M2_GN_FMA_EPILOGUE
      const float offset = std::fma(-scale, moments.mean, bias[channel]);
      target[j] = std::fma(scale, source[j], offset);
#else
      const float offset = -scale * moments.mean + bias[channel];
      target[j] = scale * source[j] + offset;
#endif
    }
  }
}

// y[n] = sum_k x[k] * W[k, n] for a row-major [K, N] fp32 matrix.
void matvec(const float* x, const SmallMat& matrix, float* y) {
  const int K = matrix.rows;
  const int N = matrix.cols;
  for (int n = 0; n < N; ++n) {
    Accum sum = Accum(0);
    for (int k = 0; k < K; ++k) {
      sum += Accum(x[k]) * Accum(matrix.v[size_t(k) * size_t(N) + size_t(n)]);
    }
    y[n] = float(sum);
  }
}

void matmul_square(const float* a, const float* b, int n, float* c) {
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      Accum sum = Accum(0);
      for (int k = 0; k < n; ++k) sum += Accum(a[i * n + k]) * Accum(b[k * n + j]);
      c[i * n + j] = float(sum);
    }
  }
}

float sigmoid(float value) { return 1.0f / (1.0f + std::exp(-value)); }

void write_bytes(std::FILE* stream, const void* data, size_t size, const std::string& what);

void dump_tensor(DebugDump* debug, const char* name, const float* data, int count) {
  if (debug == nullptr || debug->stream == nullptr) return;
  char label[16] = {0};
  std::strncpy(label, name, sizeof(label) - 1);
  const int32_t size = count;
  write_bytes(debug->stream, label, sizeof(label), "dump label");
  write_bytes(debug->stream, &size, sizeof(size), "dump size");
  write_bytes(debug->stream, data, static_cast<size_t>(count) * sizeof(float), "dump data");
}

void write_bytes(std::FILE* stream, const void* data, size_t size, const std::string& what) {
  if (size != 0 && std::fwrite(data, 1, size, stream) != size) {
    r8rk::fail("trace write failed: " + what);
  }
}

}  // namespace

const char* matrix_name(int matrix_id) {
  switch (matrix_id) {
    case kMatR:
      return "att.receptance.w";
    case kMatK:
      return "att.key.w";
    case kMatV:
      return "att.value.w";
    case kMatOut:
      return "att.output.w";
    case kMatFfnKey:
      return "ffn.key.w";
    case kMatFfnValue:
      return "ffn.value.w";
    case kMatHead:
      return "head.w";
    default:
      return "?";
  }
}

void LayerState::reset(int n_embd, int n_head, int head_size) {
  att_prev.assign(static_cast<size_t>(n_embd), 0.0f);
  ffn_prev.assign(static_cast<size_t>(n_embd), 0.0f);
  wkv.assign(static_cast<size_t>(n_head) * static_cast<size_t>(head_size) *
                 static_cast<size_t>(head_size),
             0.0f);
}

TraceWriter::TraceWriter(const std::string& path) {
  stream_ = std::fopen(path.c_str(), "wb");
  if (stream_ == nullptr) r8rk::fail("cannot create trace file: " + path);
  const char magic[4] = {'R', '8', 'T', 'R'};
  const uint32_t version = 1;
  const uint32_t count = 0;
  const uint32_t reserved = 0;
  write_bytes(stream_, magic, sizeof(magic), "header magic");
  write_bytes(stream_, &version, sizeof(version), "header version");
  count_offset_ = uint64_t(std::ftell(stream_));
  write_bytes(stream_, &count, sizeof(count), "header count");
  write_bytes(stream_, &reserved, sizeof(reserved), "header reserved");
}

TraceWriter::~TraceWriter() { close(); }

void TraceWriter::record(int step, int layer, int matrix, const float* x, const int8_t* qa,
                         float act_scale, const int32_t* acc, const float* weight_scale, int K,
                         int N) {
  if (stream_ == nullptr) r8rk::fail("trace stream is closed");
  const int32_t fields[5] = {step, layer, matrix, K, N};
  write_bytes(stream_, fields, sizeof(fields), "record header");
  write_bytes(stream_, &act_scale, sizeof(act_scale), "record act_scale");
  write_bytes(stream_, x, size_t(K) * sizeof(float), "record x");
  write_bytes(stream_, qa, size_t(K) * sizeof(int8_t), "record qa");
  write_bytes(stream_, acc, size_t(N) * sizeof(int32_t), "record acc");
  write_bytes(stream_, weight_scale, size_t(N) * sizeof(float), "record weight_scale");
  ++count_;
}

void TraceWriter::close() {
  if (stream_ == nullptr) return;
  if (std::fseek(stream_, static_cast<long>(count_offset_), SEEK_SET) != 0)
    r8rk::fail("trace seek failed");
  write_bytes(stream_, &count_, sizeof(count_), "record count");
  if (std::fclose(stream_) != 0) r8rk::fail("trace close failed");
  stream_ = nullptr;
}

Model::Model(const r8rk::PackedFile& pack) : dims_(pack.dims()) {
  const int E = dims_.n_embd;
  const int F = dims_.ffn_hidden;
  const int V = dims_.vocab_size;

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
    w.r = read_quant_matrix(pack, p + ".att.receptance.w");
    w.k = read_quant_matrix(pack, p + ".att.key.w");
    w.v = read_quant_matrix(pack, p + ".att.value.w");
    w.o = read_quant_matrix(pack, p + ".att.output.w");
    w.ffn_key = read_quant_matrix(pack, p + ".ffn.key.w");
    w.ffn_value = read_quant_matrix(pack, p + ".ffn.value.w");
    const auto check_shape = [&](const QuantMat& matrix, int K, int N, const char* what) {
      if (matrix.K != K || matrix.N != N)
        r8rk::fail(std::string(what) + ": unexpected K/N");
    };
    check_shape(w.r, E, E, "att.receptance.w");
    check_shape(w.k, E, E, "att.key.w");
    check_shape(w.v, E, E, "att.value.w");
    check_shape(w.o, E, E, "att.output.w");
    check_shape(w.ffn_key, E, F, "ffn.key.w");
    check_shape(w.ffn_value, F, E, "ffn.value.w");
  }
  head_ = read_quant_matrix(pack, "head.w");
  if (head_.K != E || head_.N != V) r8rk::fail("head.w: unexpected K/N");
}

void Model::reset_state(State* state) const {
  if (state == nullptr) r8rk::fail("reset_state: null state");
  state->resize(static_cast<size_t>(dims_.n_layer));
  for (LayerState& layer : *state) layer.reset(dims_.n_embd, dims_.n_head, dims_.head_size);
}

const QuantMat& Model::matrix(int layer, int matrix_id) const {
  if (matrix_id == kMatHead) return head_;
  if (layer < 0 || layer >= dims_.n_layer) r8rk::fail("matrix: bad layer");
  const LayerWeights& w = layers_[size_t(layer)];
  switch (matrix_id) {
    case kMatR:
      return w.r;
    case kMatK:
      return w.k;
    case kMatV:
      return w.v;
    case kMatOut:
      return w.o;
    case kMatFfnKey:
      return w.ffn_key;
    case kMatFfnValue:
      return w.ffn_value;
    default:
      r8rk::fail("matrix: bad matrix id");
  }
}

void Model::quantized_linear(const QuantMat& matrix, const float* x, float* out, int step,
                             int layer, int matrix_id, TraceWriter* trace,
                             const float* injected_x) const {
  if (injected_x != nullptr) x = injected_x;
  const int K = matrix.K;
  const int N = matrix.N;
  float amax = 0.0f;
  for (int k = 0; k < K; ++k) {
    const float value = std::fabs(x[k]);
    if (value > amax) amax = value;
  }
  const float act_scale = (amax == 0.0f) ? 1.0f : (amax / 127.0f);
  std::vector<int8_t> qa(static_cast<size_t>(K));
  for (int k = 0; k < K; ++k) {
    // IEEE round-half-to-even (FE_TONEAREST), exactly like numpy.rint/torch.round.
    float q = std::nearbyintf(x[k] / act_scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    qa[size_t(k)] = static_cast<int8_t>(q);
  }
  std::vector<int32_t> acc(static_cast<size_t>(N), 0);
  // Exact integer accumulation: order is irrelevant, so iterate K outer and N
  // inner to scan each [K, N] row sequentially and stay cache friendly.
  for (int k = 0; k < K; ++k) {
    const int32_t lhs = int32_t(qa[size_t(k)]);
    const int8_t* row = matrix.q.data() + size_t(k) * size_t(N);
    for (int n = 0; n < N; ++n) {
      acc[size_t(n)] += lhs * int32_t(row[size_t(n)]);
    }
  }
  for (int n = 0; n < N; ++n) {
    const float dequantized = float(acc[size_t(n)]) * act_scale;
    out[n] = dequantized * matrix.scale[size_t(n)];
  }
  if (trace != nullptr) {
    trace->record(step, layer, matrix_id, x, qa.data(), act_scale, acc.data(),
                  matrix.scale.data(), K, N);
  }
}

void Model::step(int token_id, State* state, std::vector<float>* logits, TraceWriter* trace,
                 int step_index, ActivationReplay* replay, DebugDump* debug) const {
  const int E = dims_.n_embd;
  const int H = dims_.n_head;
  const int HS = dims_.head_size;
  const int F = dims_.ffn_hidden;
  const int V = dims_.vocab_size;
  if (state == nullptr) r8rk::fail("step: null state");
  if (logits == nullptr) r8rk::fail("step: null logits");
  if (token_id < 0 || token_id >= V) r8rk::fail("step: token id out of range");

  const size_t e = static_cast<size_t>(E);
  const size_t f = static_cast<size_t>(F);
  const size_t hs2 = static_cast<size_t>(HS) * static_cast<size_t>(HS);
  std::vector<float> x(e), block_input(e), xx(e), shift(e);
  std::vector<float> xr(e), xw(e), xk(e), xv(e);
  std::vector<float> xa(e), xg(e);
  std::vector<float> r(e), k(e), v(e), wvec(e);
  std::vector<float> avec(e), gvec(e), kk(e), decay(e);
  std::vector<float> gn(e), og(e), fx(e), fk(e);
  std::vector<float> act(f), ffn_out(e), v_first(e);
  std::vector<float> fkey_out(f);
  std::vector<float> w1_out(static_cast<size_t>(kW1)), a1_out(static_cast<size_t>(kW1)),
      g1_out(static_cast<size_t>(kG1));
  std::vector<float> v1_out(static_cast<size_t>(kV1)), v2_out(e);
  std::vector<float> ab(hs2), state_ab(hs2);
  std::vector<float> vk(hs2), next_state(hs2);

  const uint8_t* emb_row = emb_ + size_t(token_id) * size_t(E) * 2u;
  for (int i = 0; i < E; ++i) {
    uint16_t half;
    std::memcpy(&half, emb_row + size_t(i) * 2u, sizeof(half));
    x[size_t(i)] = r8rk::half_to_float(half);
  }

  for (int layer = 0; layer < dims_.n_layer; ++layer) {
    const LayerWeights& lw = layers_[size_t(layer)];
    LayerState& st = (*state)[size_t(layer)];
    std::copy(x.begin(), x.end(), block_input.begin());
    const bool dump_here = debug != nullptr && debug->step == step_index && debug->layer == layer;
    if (dump_here) dump_tensor(debug, "x_in", block_input.data(), E);

    layer_norm(x.data(), lw.ln1_w.data(), lw.ln1_b.data(), E, xx.data());
    if (dump_here) dump_tensor(debug, "ln1", xx.data(), E);
    const std::vector<float> att_input = xx;  // state[layer*3] after this layer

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

    const float* injected_r =
        replay ? replay->next(step_index, layer, kMatR, lw.r.K, lw.r.N) : nullptr;
    if (dump_here) {
      dump_tensor(debug, "xr", xr.data(), E);
      dump_tensor(debug, "xw", xw.data(), E);
      dump_tensor(debug, "xk", xk.data(), E);
      dump_tensor(debug, "xv", xv.data(), E);
      dump_tensor(debug, "xa", xa.data(), E);
      dump_tensor(debug, "xg", xg.data(), E);
    }
    quantized_linear(lw.r, xr.data(), r.data(), step_index, layer, kMatR, trace, injected_r);
    if (dump_here) dump_tensor(debug, "r_lin", r.data(), E);
    matvec(xw.data(), lw.w1, w1_out.data());
    for (int i = 0; i < kW1; ++i) w1_out[size_t(i)] = std::tanh(w1_out[size_t(i)]);
    matvec(w1_out.data(), lw.w2, wvec.data());

    const float* injected_k =
        replay ? replay->next(step_index, layer, kMatK, lw.k.K, lw.k.N) : nullptr;
    quantized_linear(lw.k, xk.data(), k.data(), step_index, layer, kMatK, trace, injected_k);
    if (dump_here) dump_tensor(debug, "k_lin", k.data(), E);
    const float* injected_v =
        replay ? replay->next(step_index, layer, kMatV, lw.v.K, lw.v.N) : nullptr;
    quantized_linear(lw.v, xv.data(), v.data(), step_index, layer, kMatV, trace, injected_v);
    if (dump_here) dump_tensor(debug, "v_lin", v.data(), E);

    // M0: a = sigmoid(a0 + (xa @ a1) @ a2); sigmoid applies to the full sum.
    matvec(xa.data(), lw.a1, a1_out.data());
    matvec(a1_out.data(), lw.a2, v2_out.data());
    for (int i = 0; i < E; ++i) avec[size_t(i)] = sigmoid(lw.a0[size_t(i)] + v2_out[size_t(i)]);

    if (dump_here) dump_tensor(debug, "a_out", avec.data(), E);
    matvec(xg.data(), lw.g1, g1_out.data());
    for (int i = 0; i < kG1; ++i) g1_out[size_t(i)] = sigmoid(g1_out[size_t(i)]);
    matvec(g1_out.data(), lw.g2, gvec.data());

    // kk = L2-normalize(k * k_k, per head)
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

    if (layer == 0) {
      std::copy(v.begin(), v.end(), v_first.begin());
    } else {
      matvec(xv.data(), lw.v1, v1_out.data());
      matvec(v1_out.data(), lw.v2, v2_out.data());
      for (int i = 0; i < E; ++i) {
        const float gate = sigmoid(lw.v0[size_t(i)] + v2_out[size_t(i)]);
        v[size_t(i)] = v[size_t(i)] + (v_first[size_t(i)] - v[size_t(i)]) * gate;
      }
    }

    for (int i = 0; i < E; ++i) {
      decay[size_t(i)] = std::exp(-0.606531f * sigmoid(lw.w0[size_t(i)] + wvec[size_t(i)]));
    }

    for (int h = 0; h < H; ++h) {
      const float* old_state = st.wkv.data() + size_t(h) * size_t(HS) * size_t(HS);
      for (int i = 0; i < HS; ++i) {
        const float lhs = -kk[size_t(h * HS + i)];
        for (int j = 0; j < HS; ++j) {
          ab[size_t(i) * size_t(HS) + size_t(j)] =
              lhs * (kk[size_t(h * HS + j)] * avec[size_t(h * HS + j)]);
        }
      }
      matmul_square(old_state, ab.data(), HS, state_ab.data());
      for (int i = 0; i < HS; ++i) {
        for (int j = 0; j < HS; ++j) {
          vk[size_t(i) * size_t(HS) + size_t(j)] =
              v[size_t(h * HS + i)] * k[size_t(h * HS + j)];
        }
      }
      for (int i = 0; i < HS; ++i) {
        for (int j = 0; j < HS; ++j) {
          // M0: state * decay.view(H, 1, HS) broadcasts over rows, i.e. the
          // multiplier is decay[j] (the key/output column of the state matrix).
          const size_t index = size_t(i) * size_t(HS) + size_t(j);
          next_state[index] =
              old_state[index] * decay[size_t(h * HS + j)] + state_ab[index] + vk[index];
        }
      }
      float* new_state = st.wkv.data() + size_t(h) * size_t(HS) * size_t(HS);
      std::copy(next_state.begin(), next_state.end(), new_state);
      if (dump_here && h == 0) dump_tensor(debug, "wkv", st.wkv.data(), int(st.wkv.size()));
      for (int i = 0; i < HS; ++i) {
        Accum sum = Accum(0);
        for (int j = 0; j < HS; ++j) {
          sum += Accum(new_state[size_t(i) * size_t(HS) + size_t(j)]) *
                 Accum(r[size_t(h * HS + j)]);
        }
        xx[size_t(h * HS + i)] = float(sum);
      }
    }

    if (dump_here) {
      dump_tensor(debug, "w_out", wvec.data(), E);
      dump_tensor(debug, "xx_pre_gn", xx.data(), E);
    }
    group_norm(xx.data(), lw.ln_x_w.data(), lw.ln_x_b.data(), H, HS, gn.data());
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
    if (dump_here) {
      dump_tensor(debug, "gn", gn.data(), E);
      dump_tensor(debug, "xx_bonus", xx.data(), E);
    }
    for (int i = 0; i < E; ++i) og[size_t(i)] = xx[size_t(i)] * gvec[size_t(i)];
    const float* injected_o =
        replay ? replay->next(step_index, layer, kMatOut, lw.o.K, lw.o.N) : nullptr;
    quantized_linear(lw.o, og.data(), xx.data(), step_index, layer, kMatOut, trace, injected_o);
    for (int i = 0; i < E; ++i) x[size_t(i)] = block_input[size_t(i)] + xx[size_t(i)];
    if (dump_here) {
      dump_tensor(debug, "x_att", x.data(), E);
      dump_tensor(debug, "att_out", xx.data(), E);
      dump_tensor(debug, "og", og.data(), E);
      dump_tensor(debug, "gn", gn.data(), E);
      dump_tensor(debug, "decay", decay.data(), E);
      dump_tensor(debug, "g", gvec.data(), E);
      dump_tensor(debug, "a", avec.data(), E);
      dump_tensor(debug, "w", wvec.data(), E);
      dump_tensor(debug, "kk", kk.data(), E);
      dump_tensor(debug, "k_post", k.data(), E);
      dump_tensor(debug, "wkv", st.wkv.data(), int(st.wkv.size()));
    }
    st.att_prev = att_input;

    layer_norm(x.data(), lw.ln2_w.data(), lw.ln2_b.data(), E, fx.data());
    if (dump_here) dump_tensor(debug, "ln2", fx.data(), E);
    const std::vector<float> ffn_input = fx;
    for (int i = 0; i < E; ++i) {
      fk[size_t(i)] = fx[size_t(i)] + (st.ffn_prev[size_t(i)] - fx[size_t(i)]) *
                                          lw.ffn_x_k[size_t(i)];
    }
    const float* injected_fk =
        replay ? replay->next(step_index, layer, kMatFfnKey, lw.ffn_key.K, lw.ffn_key.N) : nullptr;
    if (dump_here) dump_tensor(debug, "ffn_key", fk.data(), E);
    quantized_linear(lw.ffn_key, fk.data(), fkey_out.data(), step_index, layer, kMatFfnKey,
                     trace, injected_fk);
    if (dump_here) dump_tensor(debug, "fkey_out", fkey_out.data(), F);
    for (int i = 0; i < F; ++i) {
      const float value = fkey_out[size_t(i)];
      act[size_t(i)] = value > 0.0f ? value * value : 0.0f;
    }
    if (dump_here) dump_tensor(debug, "act", act.data(), F);
    const float* injected_fv = replay ? replay->next(step_index, layer, kMatFfnValue,
                                                     lw.ffn_value.K, lw.ffn_value.N)
                                      : nullptr;
    quantized_linear(lw.ffn_value, act.data(), ffn_out.data(), step_index, layer, kMatFfnValue,
                     trace, injected_fv);
    if (dump_here) dump_tensor(debug, "fval_out", ffn_out.data(), E);
    const uint8_t* deep_row =
        deep_ + (size_t(token_id) * size_t(dims_.n_layer) + size_t(layer)) * size_t(E) * 2u;
    for (int i = 0; i < E; ++i) {
      uint16_t half;
      std::memcpy(&half, deep_row + size_t(i) * 2u, sizeof(half));
      x[size_t(i)] += ffn_out[size_t(i)] * r8rk::half_to_float(half);
    }
    if (dump_here) dump_tensor(debug, "x_out", x.data(), E);
    st.ffn_prev = ffn_input;
  }

  logits->resize(static_cast<size_t>(V));
  layer_norm(x.data(), ln_out_w_.data(), ln_out_b_.data(), E, fx.data());
  const float* injected_head =
      replay ? replay->next(step_index, -1, kMatHead, head_.K, head_.N) : nullptr;
  quantized_linear(head_, fx.data(), logits->data(), step_index, -1, kMatHead, trace,
                   injected_head);
}

}  // namespace m2
