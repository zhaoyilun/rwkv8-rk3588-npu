// M3 -- host CPU backend.  It decodes the exact M1 NATIVE tile bytes (the same
// bytes the NPU receives) and performs the exact int32 dot product.  This is
// the host regression path: if M3 under this backend does not reproduce M2
// bit-for-bit, the M3 port or the NATIVE indexing is wrong, independently of
// any RKNN question.
#pragma once

#include "backend.hpp"
#include "common.hpp"

namespace m3 {

class SimBackend : public MatMulBackend {
 public:
  explicit SimBackend(const WeightTable& weights) : weights_(weights) {}
  const char* name() const override { return "sim-native-int32"; }
  bool init(std::string* error) override;
  bool run(int slot, const int8_t* qa, int32_t* acc, std::string* error) override;
  // M4 host path: rows are still exact int32 and independent; the host has no
  // fixed-M DMA context, so the batch is row-serial internally.
  bool run_batch(int slot, const int8_t* qa_rows, int n_rows, int32_t* acc_rows,
                 std::string* error) override;
  int max_batch_rows() const override { return 1; }
  std::string dispatch_summary() const override {
    return "sim dispatch: run_batch is row-serial exact int32 (no fixed-M context)";
  }
  std::string describe() const override;

 private:
  const WeightTable& weights_;
};

}  // namespace m3
