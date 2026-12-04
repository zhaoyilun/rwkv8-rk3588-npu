// M2 (RWKV-8 / RK3588) -- portable C++17 W8A8 CPU reference engine.
//
// Scope: load an M1 `.r8rk` v1 pack and run the complete RWKV-8 step()
// (TimeMix / WKV7 + ChannelMix DeepEmbed + head) with
//   * fp32 LayerNorm / GroupNorm / token shift / LoRA / WKV state,
//   * per-tensor symmetric INT8 activations, per-output-channel INT8 weights,
//   * exact INT8 x INT8 -> INT32 accumulation,
//   * fp32 dequantization acc * act_scale * weight_scale[n].
//
// This is the M2 *reference* engine.  M3 (RKNN) is intentionally out of scope.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "r8rk.hpp"

namespace m2 {

enum MatrixId : int {
  kMatR = 0,
  kMatK = 1,
  kMatV = 2,
  kMatOut = 3,
  kMatFfnKey = 4,
  kMatFfnValue = 5,
  kMatHead = 6,
  kMatCount = 7,
};

const char* matrix_name(int matrix_id);

struct SmallMat {
  int rows = 0;
  int cols = 0;
  std::vector<float> v;  // row-major [rows, cols]
};

struct QuantMat {
  int K = 0;
  int N = 0;
  std::vector<int8_t> q;    // row-major [K, N], N = full output dimension
  std::vector<float> scale; // per output channel [N]
};

struct LayerWeights {
  std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b, ln_x_w, ln_x_b;
  std::vector<float> x_r, x_w, x_k, x_v, x_a, x_g;
  std::vector<float> w0, a0, v0;
  SmallMat w1, w2, a1, a2, v1, v2, g1, g2;
  std::vector<float> k_k, k_a, r_k, ffn_x_k;
  QuantMat r, k, v, o, ffn_key, ffn_value;
};

struct LayerState {
  std::vector<float> att_prev;  // [n_embd]
  std::vector<float> ffn_prev;  // [n_embd]
  std::vector<float> wkv;       // [n_head, head_size, head_size]
  void reset(int n_embd, int n_head, int head_size);
};

using State = std::vector<LayerState>;  // one entry per layer

// Binary trace of every big W8A8 matmul, in execution order.
// Header: "R8TR", u32 version=1, u32 n_records, u32 reserved.
// Record: i32 step,i32 layer,i32 matrix,i32 K,i32 N,
//         f32 act_scale, f32 x[K], i8 qa[K], i32 acc[N], f32 wscale[N].
class TraceWriter {
 public:
  explicit TraceWriter(const std::string& path);
  ~TraceWriter();
  TraceWriter(const TraceWriter&) = delete;
  TraceWriter& operator=(const TraceWriter&) = delete;

  void record(int step, int layer, int matrix, const float* x, const int8_t* qa,
              float act_scale, const int32_t* acc, const float* weight_scale, int K, int N);
  uint32_t count() const { return count_; }
  void close();

 private:
  std::FILE* stream_ = nullptr;
  uint32_t count_ = 0;
  uint64_t count_offset_ = 0;
};

// Optional per-op fp32 dump for one (step, layer); used only by diagnostics.
struct DebugDump {
  int step = -1;
  int layer = -1;
  std::FILE* stream = nullptr;
};

// Optional source of exact fp32 activation rows for diagnostics: every big
// matmul consumes one row in execution order, so a Python Fake-W8A8 trace can
// drive the C++ recurrence with bit-identical activation inputs.
class ActivationReplay {
 public:
  virtual ~ActivationReplay() = default;
  virtual const float* next(int step, int layer, int matrix, int K, int N) = 0;
};

class Model {
 public:
  explicit Model(const r8rk::PackedFile& pack);

  const r8rk::ModelDims& dims() const { return dims_; }
  int n_cores() const { return r8rk::kCores; }

  void reset_state(State* state) const;

  // Complete one RWKV-8 step.  `logits` receives [vocab_size] fp32 values.
  void step(int token_id, State* state, std::vector<float>* logits,
            TraceWriter* trace = nullptr, int step_index = 0,
            ActivationReplay* replay = nullptr, DebugDump* debug = nullptr) const;

  // Exact W8A8 linear: quantize x (per-tensor, nearbyintf ties-to-even),
  // INT8xINT8->INT32 accumulation, then fp32 dequantization.
  void quantized_linear(const QuantMat& matrix, const float* x, float* out,
                        int step, int layer, int matrix_id, TraceWriter* trace,
                        const float* injected_x = nullptr) const;

  const QuantMat& matrix(int layer, int matrix_id) const;

 private:
  r8rk::ModelDims dims_{};
  std::vector<LayerWeights> layers_;
  QuantMat head_;
  std::vector<float> ln_out_w_, ln_out_b_;
  const uint8_t* emb_ = nullptr;   // fp16 [vocab, n_embd]
  const uint8_t* deep_ = nullptr;  // fp16 [vocab, n_layer, n_embd]
};

}  // namespace m2
