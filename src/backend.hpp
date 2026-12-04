// M3 -- abstract INT8 matmul backend.
#pragma once

#include <cstdint>
#include <string>

namespace m3 {

class MatMulBackend {
 public:
  virtual ~MatMulBackend() = default;
  virtual const char* name() const = 0;
  virtual bool init(std::string* error) = 0;
  // qa[K] int8 -> acc[N] int32 (three core slices concatenated in N order).
  virtual bool run(int slot, const int8_t* qa, int32_t* acc, std::string* error) = 0;
  // Batched variant for M4 same-sequence chunked prefill.  n_rows independent
  // activation rows of the SAME matrix: qa_rows is [n_rows, K] row-major and
  // acc_rows is [n_rows, N] row-major, both with the same K/N as run().  Every
  // row was quantized with its own activation scale by the caller, so the
  // backend must keep row r's int32 accumulator exactly at acc_rows[r*N + n];
  // no cross-row arithmetic is permitted.
  //
  // An implementation may internally pad to a fixed M (see max_batch_rows())
  // but must copy back exactly n_rows output rows.  run() and run_batch() may
  // share the same weight buffers; run_batch() MUST NOT duplicate B.
  virtual bool run_batch(int slot, const int8_t* qa_rows, int n_rows, int32_t* acc_rows,
                         std::string* error) = 0;
  // Fixed NPU M used by run_batch when ragged rows are padded.  1 means the
  // backend has no native batched context and run_batch is row-serial.
  virtual int max_batch_rows() const = 0;
  // The three 768x768 attention projections share one shape.  The default runs
  // them as three independent dispatches; a backend may override this to run
  // them as a single dispatch (one matrix per core).  Integer accumulation is
  // exact, so either route yields bit-identical int32 results.
  virtual bool run_qkv(const int slots[3], const int8_t* qa[3], int32_t* acc[3],
                       std::string* error) {
    for (int i = 0; i < 3; ++i) {
      if (!run(slots[i], qa[i], acc[i], error)) return false;
    }
    return true;
  }
  virtual bool qkv_merged_available() const { return false; }

  // Split form of run_qkv so the caller can do CPU work while the NPU runs:
  // submit() enqueues and returns, wait() blocks.  Default: both perform the
  // whole call in submit(), which keeps single-threaded backends identical.
  virtual bool qkv_async_available() const { return false; }
  virtual bool run_qkv_submit(const int slots[3], const int8_t* qa[3], int32_t* acc[3],
                              std::string* error) {
    return run_qkv(slots, qa, acc, error);
  }
  virtual bool run_qkv_wait(std::string* error) {
    (void)error;
    return true;
  }

  // Optional functional evidence about which native M actually executed.
  // Empty when the backend has nothing to report.
  virtual std::string dispatch_summary() const { return std::string(); }
  // Rows presented to fixed-M hardware beyond the true rows (0 for row-serial
  // backends).  Used only for the functional batch report.
  virtual uint64_t padded_rows() const { return 0; }
  virtual std::string describe() const = 0;

  // Optional decode-dispatch profiler (bench only).  Backends that can split a
  // dispatch into phases return true from dispatch_profiling(); the sim backend
  // has no such phases and keeps the defaults.
  virtual bool dispatch_profiling(bool enable) {
    (void)enable;
    return false;
  }
  virtual void reset_dispatch_profile() {}
  virtual std::string dispatch_profile_report(int decode_steps) const {
    (void)decode_steps;
    return std::string();
  }
};

}  // namespace m3
