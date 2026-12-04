#include "sim_backend.hpp"

#include <sstream>

namespace m3 {

bool SimBackend::init(std::string* error) {
  if (weights_.n_slots() != weights_.n_layer() * 6 + 1) {
    if (error != nullptr) *error = "sim: unexpected weight slot count";
    return false;
  }
  return true;
}

bool SimBackend::run(int slot, const int8_t* qa, int32_t* acc, std::string* error) {
  if (slot < 0 || slot >= weights_.n_slots()) {
    if (error != nullptr) *error = "sim: slot out of range";
    return false;
  }
  const QuantSlices& q = weights_.at_slot(slot);
  for (int core = 0; core < 3; ++core) {
    exact_int32_slice(q.native[core], q.K, q.n_sub, qa,
                      acc + size_t(core) * size_t(q.n_sub));
  }
  return true;
}

bool SimBackend::run_batch(int slot, const int8_t* qa_rows, int n_rows, int32_t* acc_rows,
                           std::string* error) {
  if (slot < 0 || slot >= weights_.n_slots()) {
    if (error != nullptr) *error = "sim: slot out of range";
    return false;
  }
  if (n_rows < 1) {
    if (error != nullptr) *error = "sim: batch row count must be >= 1";
    return false;
  }
  if (qa_rows == nullptr || acc_rows == nullptr) {
    if (error != nullptr) *error = "sim: null batch buffer";
    return false;
  }
  const QuantSlices& q = weights_.at_slot(slot);
  for (int row = 0; row < n_rows; ++row) {
    const int8_t* qa = qa_rows + size_t(row) * size_t(q.K);
    int32_t* acc = acc_rows + size_t(row) * size_t(q.N);
    for (int core = 0; core < 3; ++core) {
      exact_int32_slice(q.native[core], q.K, q.n_sub, qa,
                        acc + size_t(core) * size_t(q.n_sub));
    }
  }
  return true;
}

std::string SimBackend::describe() const {
  std::ostringstream out;
  out << "sim-native-int32: 3 core slices x 32x32 NATIVE tiles, exact int32; "
         "run_batch is row-serial exact int32 (host path)";
  return out.str();
}

}  // namespace m3
