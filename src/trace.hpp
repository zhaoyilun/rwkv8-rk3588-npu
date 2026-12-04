// M3 -- R8TR trace reader and per-call replay verifier.
//
// The R8TR layout is M2's TraceWriter format:
//   header: "R8TR", u32 version=1, u32 count, u32 reserved
//   record: i32 step, layer, matrix, K, N; f32 act_scale;
//           f32 x[K]; i8 qa[K]; i32 acc[N]; f32 wscale[N]
//
// For every record we (a) verify the pack's per-channel scales match the trace,
// (b) recompute qa from x and compare to the trace qa (platform fp32 check),
// (c) compute exact int32 from the M1 NATIVE sections and compare to the trace
// acc (pack self-consistency), and (d) run the backend on the trace qa and
// compare its int32 to the trace acc (the actual NPU gate).
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "backend.hpp"
#include "common.hpp"

namespace m3 {

struct TraceRecord {
  int32_t step = 0;
  int32_t layer = 0;
  int32_t matrix = 0;
  int32_t K = 0;
  int32_t N = 0;
  float act_scale = 0.0f;
  std::vector<float> x;
  std::vector<int8_t> qa;
  std::vector<int32_t> acc;
  std::vector<float> wscale;
};

class TraceReader {
 public:
  ~TraceReader();
  bool open(const std::string& path, std::string* error);
  uint32_t count() const { return count_; }
  bool next(TraceRecord* record, std::string* error);

 private:
  std::FILE* stream_ = nullptr;
  uint32_t count_ = 0;
  uint32_t index_ = 0;
};

struct ReplayStats {
  uint32_t records = 0;
  uint64_t qa_bad_records = 0;
  uint64_t qa_bad_values = 0;
  uint64_t wscale_bad_records = 0;
  uint64_t wscale_bad_values = 0;
  uint64_t pack_bad_records = 0;
  uint64_t pack_bad_values = 0;
  int64_t pack_max_abs_err = 0;
  uint64_t npu_bad_records = 0;
  uint64_t npu_bad_values = 0;
  int64_t npu_max_abs_err = 0;
  int64_t core_max_abs_err[3] = {0, 0, 0};
  int first_npu_record = -1;
  int first_npu_n = -1;
  int32_t first_npu_value = 0;
  int32_t first_trace_value = 0;
  int64_t per_matrix_records[7] = {0, 0, 0, 0, 0, 0, 0};
  int64_t per_matrix_npu_max[7] = {0, 0, 0, 0, 0, 0, 0};
  int64_t per_matrix_pack_max[7] = {0, 0, 0, 0, 0, 0, 0};

  bool npu_ok() const { return npu_bad_records == 0 && npu_max_abs_err == 0; }
  bool pack_ok() const { return pack_bad_records == 0 && pack_max_abs_err == 0; }
};

// Replays `limit` records (0 = all).  Appends a per-record line to `log` when
// non-null.  Returns false only for malformed input or a backend failure; the
// numeric verdict is in `stats`.
bool replay_trace(const WeightTable& weights, MatMulBackend* backend,
                  const std::string& trace_path, int limit, bool verbose,
                  std::FILE* log, ReplayStats* stats, std::string* error);

}  // namespace m3
