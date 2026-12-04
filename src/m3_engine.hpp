// M3 -- NPU-backed RWKV-8 step.  This is a faithful port of M2's
// m2::Model::step(): every fp32 operation (LayerNorm/GroupNorm Welford,
// token shift, LoRA matvecs, WKV7 recurrence, relu^2, residual adds) keeps the
// exact operation order and float32 accumulation used by M2.  The only change
// is that the seven big W8A8 matmuls go through MatMulBackend instead of M2's
// CPU int8 loop.
//
// Exception (decode-performance step 1): the WKV7 state update now uses the
// exact rank-1 factorization of its dense HS x HS x HS product, i.e. O(HS^2)
// instead of O(HS^3).  It is the same maths, but the summation order of sa[]
// and of the r-dot differs from M2, so results agree only to fp32 rounding
// (~1e-5 on logits, verified on the RK3588 board) instead of bit-exactly.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "backend.hpp"
#include "common.hpp"
#include "engine.hpp"  // m2::Model, m2::State, m2::TraceWriter
#include "r8rk.hpp"

namespace m3 {

struct LayerWeights {
  std::vector<float> ln1_w, ln1_b, ln2_w, ln2_b, ln_x_w, ln_x_b;
  std::vector<float> x_r, x_w, x_k, x_v, x_a, x_g;
  std::vector<float> w0, a0, v0;
  m2::SmallMat w1, w2, a1, a2, v1, v2, g1, g2;
  std::vector<float> k_k, k_a, r_k, ffn_x_k;
};

// Wall-clock instrumentation for the M3 benchmark.  NPU categories time the
// whole `linear()` call (activation quant + backend dispatch/run + dequant),
// WKV is the WKV7 recurrence block, DeepEmbed is the per-layer fp16 row read +
// residual add.  `step_ns` is the whole step; `other_cpu` is derived by the
// caller as step_ns - the listed categories.
struct StageTiming {
  uint64_t timemix_npu_ns = 0;
  uint64_t channelmix_npu_ns = 0;
  uint64_t head_npu_ns = 0;
  uint64_t wkv_cpu_ns = 0;
  uint64_t deepembed_ns = 0;
  uint64_t step_ns = 0;
  // Decode-CPU breakdown (step 2).  These are the components of `other_cpu`
  // plus the CPU work that currently sits inside the NPU categories
  // (quantize_activation / output dequant) and the raw backend dispatch.
  uint64_t embed_ns = 0;   // fp16 token embedding row -> float
  uint64_t ln_ns = 0;      // layer_norm (ln1/ln2/ln_out) + residual snapshot copies
  uint64_t shift_ns = 0;   // token shift (att) + ffn token shift
  uint64_t lora_ns = 0;    // the 8 small fp32 matvecs w1/w2 a1/a2 v1/v2 g1/g2
  uint64_t gn_ns = 0;      // att.ln_x group norm
  uint64_t elem_ns = 0;    // sigmoids, exp(decay), tanh, kk norm, bonuses, relu^2, adds
  uint64_t quant_ns = 0;   // activation INT8 quantization (inside linear())
  uint64_t dequant_ns = 0; // output dequantization (inside linear())
  uint64_t dispatch_ns = 0;  // backend_->run() only (inside linear())
  // Overlapped merged-QKV route: `timemix_npu_ns` counts only the time the main
  // thread is BLOCKED on the NPU (quant + submit + fence + dequant), so the
  // per-item numbers still sum to step_ns.  `timemix_npu_span_ns` is the whole
  // begin->dequant span and `overlap_cpu_ns` is the CPU work hidden inside it.
  uint64_t timemix_npu_span_ns = 0;
  uint64_t overlap_cpu_ns = 0;
  uint64_t timemix_calls = 0;
  uint64_t channelmix_calls = 0;
  uint64_t head_calls = 0;
  uint64_t wkv_calls = 0;
  uint64_t deepembed_calls = 0;
  uint64_t steps = 0;
  void reset() { *this = StageTiming{}; }
};

// Per-matrix projection accounting for the M4 functional report.  `calls` is
// the number of backend dispatches (M=1 run() or one batched run_batch()); for
// a chunk of n rows every matrix must be dispatched exactly once, regardless of
// n.  `rows` is the number of true activation rows processed (n, or 1 for the
// head).  `batch_calls/batch_rows` count only run_batch() dispatches.
struct ProjectionStats {
  uint64_t calls[m2::kMatCount] = {};
  uint64_t rows[m2::kMatCount] = {};
  uint64_t batch_calls = 0;
  uint64_t batch_rows = 0;
  void reset() { *this = ProjectionStats{}; }
};

struct CrosscheckStats {
  uint64_t calls = 0;
  uint64_t int_mismatch_calls = 0;
  uint64_t float_mismatch_calls = 0;
  uint64_t int_mismatch_values = 0;
  uint64_t float_mismatch_values = 0;
  int64_t max_int_abs_err = 0;
  double max_float_abs_err = 0.0;
  bool has_first = false;
  int first_step = -1;
  int first_layer = -999;
  int first_matrix = -1;
  int first_n = -1;
  int32_t first_npu = 0;
  int32_t first_cpu = 0;
  float first_npu_float = 0.0f;
  float first_cpu_float = 0.0f;
};

class Model {
 public:
  Model(const r8rk::PackedFile& pack, const WeightTable& weights, MatMulBackend* backend,
        const m2::Model* reference, bool crosscheck);

  const r8rk::ModelDims& dims() const { return dims_; }
  void reset_state(m2::State* state) const;

  void step(int token_id, m2::State* state, std::vector<float>* logits, int step_index,
            m2::TraceWriter* trace = nullptr);

  // M4 same-sequence chunked prefill.
  //
  // Processes `n` consecutive tokens of ONE sequence as a chunk, layer-outer:
  // at each layer all n rows are at the same residual-stream point before the
  // projection GEMMs.  The WKV7 recurrence is still executed row-serial, in
  // exactly the same fp32 operation order as the M=1 path.  Within a chunk the
  // token shift of row m>0 uses row m-1's activation in the same layer; row 0
  // uses the carried m2::LayerState::att_prev / ffn_prev.  At the end of the
  // chunk att_prev / ffn_prev hold the last real row (no padded rows are ever
  // introduced: ragged tails shorten n).  Logits are emitted only for the
  // last real row, exactly as required for chunked prefill.
  //
  // Each projection row keeps its own per-token W8A8 activation scale.  All n
  // independently quantized rows of a matrix are handed to one
  // MatMulBackend::run_batch() call; an NPU backend may pad n to its fixed M
  // internally but only true output rows are written.  There is exactly one
  // projection dispatch per matrix per chunk (plus one head dispatch).
  //
  // Trace records are emitted layer-outer for n > 1.  For n == 1 the call
  // order (and therefore the R8TR stream) is identical to step().
  static constexpr int kMaxBatch = 16;
  void step_batch(const int* token_ids, int n, m2::State* state,
                  std::vector<float>* logits, int step_index0,
                  m2::TraceWriter* trace = nullptr);

  const CrosscheckStats& crosscheck_stats() const { return crosscheck_; }
  const ProjectionStats& projection_stats() const { return projections_; }

  // Benchmark instrumentation.  Enable only around the decode loop; disable
  // while prefilling so the accumulators describe decode steps only.
  void set_timing_enabled(bool enabled) { timing_enabled_ = enabled; }
  void set_qkv_merged(bool enabled) { qkv_merged_ = enabled; }
  void set_npu_overlap(bool enabled) { npu_overlap_ = enabled; }
  bool npu_overlap_enabled() const { return npu_overlap_; }
  bool qkv_merged_enabled() const { return qkv_merged_; }
  void reset_timing() { timing_.reset(); }
  const StageTiming& timing() const { return timing_; }

 private:
  void linear(int layer, int matrix_id, const float* x, float* out, int step,
              m2::TraceWriter* trace);

  // One backend dispatch for att.receptance / att.key / att.value (option B).
  // When the backend can merge them (one matrix per NPU core) this replaces
  // three dispatches per layer with one.  Falls back to three linear() calls
  // whenever R8TR records or the per-call crosscheck are active.
  void linear_qkv(int layer, const float* xr, const float* xk, const float* xv,
                  float* r, float* k, float* v, int step, m2::TraceWriter* trace);
  // Overlapped form: quantise + submit immediately, do CPU work, then wait and
  // dequantise.  Same NPU calls with the same data, so the result is identical.
  void linear_qkv_begin(int layer, const float* xr, const float* xk, const float* xv,
                        float* r, float* k, float* v, int step);
  void linear_qkv_end(int layer, float* r, float* k, float* v);
  bool qkv_overlap_route(m2::TraceWriter* trace) const {
    return npu_overlap_ && qkv_merged_route(trace) && backend_ != nullptr &&
           backend_->qkv_async_available();
  }
  bool qkv_merged_route(m2::TraceWriter* trace) const {
    return qkv_merged_ && trace == nullptr && !crosscheck_enabled_ &&
           backend_ != nullptr && backend_->qkv_merged_available();
  }

  // Batch projection for step_batch: each row is quantized independently
  // (per-token act_scale) and all rows are passed to one backend run_batch().
  void linear_batch(int layer, int matrix_id,
                    const std::vector<const float*>& x_rows,
                    const std::vector<float*>& out_rows, int step_index0,
                    m2::TraceWriter* trace);

  // Decode-step scratch, sized once and reused.  step() used to build ~34
  // vectors per token (two of them per layer for the token-shift snapshots).
  struct StepScratch {
    std::vector<float> x, block_input, xx, shift;
    std::vector<float> xr, xw, xk, xv, xa, xg;
    std::vector<float> r, k, v, wvec, avec, gvec, kk, decay;
    std::vector<float> gn, og, fx, fk, act, ffn_out, v_first, fkey_out;
    std::vector<float> w1_out, a1_out, g1_out, v1_out, v2_out;
    std::vector<float> wkv_nkk, wkv_kka, wkv_sa;
    std::vector<float> att_input, ffn_input, gate_v;
  };
  StepScratch scratch_;

  r8rk::ModelDims dims_{};
  std::vector<LayerWeights> layers_;
  std::vector<float> ln_out_w_, ln_out_b_;
  const uint8_t* emb_ = nullptr;   // fp16 [vocab, n_embd]
  const uint8_t* deep_ = nullptr;  // fp16 [vocab, n_layer, n_embd]
  const WeightTable* weights_ = nullptr;
  MatMulBackend* backend_ = nullptr;
  const m2::Model* reference_ = nullptr;
  bool crosscheck_enabled_ = false;
  CrosscheckStats crosscheck_;
  ProjectionStats projections_;
  bool timing_enabled_ = false;
  StageTiming timing_;
  // Merged-QKV route (option B) scratch: one quantized row and one int32
  // accumulator per attention matrix.
  bool qkv_merged_ = true;
  bool npu_overlap_ = true;
  uint64_t qkv_begin_ns_ = 0;
  uint64_t qkv_submit_ns_ = 0;
  std::vector<int8_t> qkv_qa_[3];
  std::vector<int32_t> qkv_acc_[3];
  int qkv_slots_[3] = {0, 0, 0};
  float qkv_act_scale_[3] = {0.0f, 0.0f, 0.0f};
};

}  // namespace m3
