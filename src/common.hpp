// M3 (RWKV-8 / RK3588) -- shared helpers.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "engine.hpp"  // m2::MatrixId, m2::SmallMat, m2::State
#include "r8rk.hpp"

namespace m3 {

[[noreturn]] void fail(const std::string& message);

// Slot = layer*6 + matrix for layer matrices; n_layer*6 for head.w.
int slot_of(int layer, int matrix, int n_layer);
void slot_key(int slot, int n_layer, int* layer, int* matrix);

// Per-token per-tensor symmetric INT8 quantization, bit-identical to M2:
// scale = amax/127 (1.0 if amax == 0), qa = clamp(nearbyintf(x/scale), -127, 127).
// Returns act_scale.
float quantize_activation(const float* x, int K, std::vector<int8_t>* qa);

// Same quantization written into a caller-owned [K] int8 buffer.  Used by the
// M4 batch path to quantize each row independently into a [n_rows, K] matrix.
float quantize_activation_into(const float* x, int K, int8_t* qa);

// Exact INT8 x INT8 -> INT32 over one M1 NATIVE core slice, in K-outer order
// (order is irrelevant for exact int32; the K<=3072 bound guarantees no overflow).
void exact_int32_slice(const uint8_t* native, int K, int n_sub, const int8_t* qa,
                       int32_t* acc);

// Exact full-N int32 from the three NATIVE slices.
void exact_int32(const struct QuantSlices& q, const int8_t* qa, std::vector<int32_t>* acc);

struct QuantSlices {
  int layer = 0;
  int matrix = 0;
  int slot = 0;
  int K = 0;
  int N = 0;
  int n_sub = 0;
  const uint8_t* native[3] = {nullptr, nullptr, nullptr};
  uint32_t nbytes[3] = {0, 0, 0};
  std::vector<float> scale;  // [N], per output channel (M1 fp32 scales)
};

class WeightTable {
 public:
  WeightTable() = default;
  void load(const r8rk::PackedFile& pack, const r8rk::ModelDims& dims);

  int n_layer() const { return n_layer_; }
  int n_slots() const { return static_cast<int>(slots_.size()); }
  const QuantSlices& at(int layer, int matrix) const;
  const QuantSlices& at_slot(int slot) const { return slots_.at(static_cast<size_t>(slot)); }
  const std::vector<QuantSlices>& all() const { return slots_; }

 private:
  int n_layer_ = 0;
  std::vector<QuantSlices> slots_;
};

}  // namespace m3
