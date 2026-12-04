// M3 -- RK3588 backend: three independent rknn_matmul_ctx bound to CORE_0/1/2,
// M1 NATIVE B sections uploaded verbatim, persistent 3-thread worker pool.
//
// M4: every matmul context is created once per (K, N_sub) shape through the
// dynamic-shape API with two supported M values: M=1 (run(), real single-row
// decode) and M=kBatchM (run_batch(), ragged rows zero-padded).  A/C are
// allocated once at the maximum M and bound with the per-M io attr, while B is
// still the one existing per-slot NATIVE section bound at run time, so the B
// DMA footprint is never duplicated or multiplied by M.
#pragma once

#ifdef HAVE_RKNN

#include <atomic>
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "backend.hpp"
#include "common.hpp"
#include "rknn_matmul_api.h"

namespace m3 {

class RknnBackend : public MatMulBackend {
 public:
  explicit RknnBackend(const WeightTable& weights);
  ~RknnBackend() override;

  // Dynamic-shape context buckets: M=1 for decode, then 4/8/16 for chunks.
  // A chunk is padded up to the smallest bucket >= its true row count.
  static constexpr int kBatchM = 16;
  static constexpr int kVariants = 4;
  static constexpr int kBucketM[kVariants] = {1, 4, 8, 16};
  static constexpr int kVariantM1 = 0;

  const char* name() const override { return "rknn-int8-native-3core"; }
  bool init(std::string* error) override;
  bool run(int slot, const int8_t* qa, int32_t* acc, std::string* error) override;
  bool run_batch(int slot, const int8_t* qa_rows, int n_rows, int32_t* acc_rows,
                 std::string* error) override;
  bool run_qkv(const int slots[3], const int8_t* qa[3], int32_t* acc[3],
               std::string* error) override;
  bool qkv_merged_available() const override { return !qkv_.empty(); }
  bool qkv_async_available() const override { return !qkv_.empty(); }
  bool run_qkv_submit(const int slots[3], const int8_t* qa[3], int32_t* acc[3],
                      std::string* error) override;
  bool run_qkv_wait(std::string* error) override;
  int max_batch_rows() const override { return kBatchM; }
  std::string dispatch_summary() const override;
  uint64_t padded_rows() const override;
  std::string describe() const override;

  // Decode-dispatch profiler: phase split accumulated per matrix kind (7) and
  // per worker core (3).  `wait` is the main-thread fence wait; the other
  // phases are worker-side and run concurrently on the three cores.
  struct PhaseTotals {
    uint64_t wait_ns = 0;
    uint64_t memset_ns = 0;
    uint64_t copy_a_ns = 0;
    uint64_t shape_ns = 0;
    uint64_t io_ns = 0;
    uint64_t sync_a_ns = 0;
    uint64_t run_ns = 0;
    uint64_t sync_c_ns = 0;
    uint64_t copy_c_ns = 0;
    uint64_t calls = 0;
  };
  bool dispatch_profiling(bool enable) override;
  void reset_dispatch_profile() override;
  std::string dispatch_profile_report(int decode_steps) const override;

 private:
  struct ShapeKey {
    int K = 0;
    int N_sub = 0;
    bool operator<(const ShapeKey& other) const {
      if (K != other.K) return K < other.K;
      return N_sub < other.N_sub;
    }
  };

  struct ContextSet {
    int K = 0;
    int N_sub = 0;
    rknn_matmul_shape shapes[kVariants]{};
    rknn_matmul_ctx ctx[3] = {0, 0, 0};
    rknn_matmul_io_attr io[3][kVariants]{};
    // One A/C allocation per core at the maximum variant size; each dispatch
    // binds it with the io attr of the M actually being run.  B lives in
    // SlotBuffers: exactly one buffer per slot per core for all M.
    rknn_tensor_mem* a_mem[3] = {nullptr, nullptr, nullptr};
    rknn_tensor_mem* c_mem[3] = {nullptr, nullptr, nullptr};
    uint32_t a_bytes[3] = {0, 0, 0};
    uint32_t c_bytes[3] = {0, 0, 0};
    int create_rc[3] = {1, 1, 1};
    int mask_rc[3] = {1, 1, 1};
    // Variant currently bound to A/B/C for this core; -1 = unbound.  Because
    // each slot owns its contexts, A/B/C addresses never change, so a bound
    // variant needs no set_dynamic_shape/set_io_mem at all.
    int bound_variant[3] = {-1, -1, -1};
    bool valid = false;
  };

  struct SlotBuffers {
    int shape_index = -1;
    rknn_tensor_mem* b_mem[3] = {nullptr, nullptr, nullptr};
  };

  // Merged R/K/V route (option B): one fixed-shape M=1 K=768 N=768 context per
  // (layer, core), where core c holds matrix c's FULL weight matrix.  Its B is
  // the plain concatenation of the three N=256 native slices, which is byte for
  // byte the N=768 native layout.
  struct QkvSet {
    rknn_matmul_ctx ctx[3] = {0, 0, 0};
    rknn_matmul_io_attr io[3]{};
    rknn_tensor_mem* a_mem[3] = {nullptr, nullptr, nullptr};
    rknn_tensor_mem* b_mem[3] = {nullptr, nullptr, nullptr};
    rknn_tensor_mem* c_mem[3] = {nullptr, nullptr, nullptr};
    uint32_t a_bytes[3] = {0, 0, 0};
    uint32_t c_bytes[3] = {0, 0, 0};
    bool valid = false;
  };

  // Three NPU worker threads.  Decode submits one job per matmul (~85 per
  // token), so the wake/fence latency is on the critical path: workers spin
  // briefly on the generation counter and only park on the condvar when the
  // gap between dispatches is large, and the submitting thread spins on the
  // completion counter instead of taking a mutex.
  class Pool {
   public:
    Pool() = default;
    ~Pool();
    void start();
    void stop();
    void submit(const std::function<void(int)>& job);
    // Split form used by the overlapped decode path.
    void enqueue(const std::function<void(int)>& job);
    void wait();

   private:
    void loop(int core);
    // Raw futex handoff on the low word of generation_.  Unlike a condition
    // variable this cannot lose a wakeup: FUTEX_WAIT re-checks the word value
    // atomically in the kernel and returns EAGAIN if it already changed.
    void park_until_next_generation(uint64_t seen);
    void wake_workers();
    std::function<void(int)> job_;
    std::atomic<uint64_t> generation_{0};
    // Monotonic count of finished (generation, core) jobs.  Never reset: a
    // separate done_=0 store cannot be ordered against the generation bump, and
    // a reset that lands after a worker already counted would deadlock.
    std::atomic<uint64_t> completed_{0};
    std::atomic<int> parked_{0};
    // Diagnostics only: 0 = spinning, 1 = parked, 2 = running a job.
    std::atomic<int> worker_state_[3];
    std::atomic<uint64_t> worker_seen_[3];
    std::atomic<uint64_t> worker_gen_[3];
    std::atomic<bool> stop_{false};
    uint64_t pending_target_ = 0;
    std::thread threads_[3];
    bool started_ = false;
  };

  bool create_contexts(std::string* error);
  bool upload_weights(std::string* error);
  // Binds the M=1 variant on every (slot, core) once, so the decode path never
  // issues set_dynamic_shape / set_io_mem.
  bool bind_decode_variant(std::string* error);
  bool create_qkv_contexts(std::string* error);
  void destroy();

  // Shared implementation: qa_rows is [rows, K] and acc_rows is [rows, N];
  // `variant` selects dynamic M=1 (rows==1) or M=kBatchM (rows<=kBatchM).  A
  // rows beyond `rows` are zero-padded, C rows beyond `rows` are not copied.
  bool dispatch(int slot, const int8_t* qa_rows, int rows, int variant,
                int32_t* acc_rows, std::string* error);

  const WeightTable& weights_;
  // One context set per weight slot (73), so each slot's B stays bound.
  std::vector<ContextSet> contexts_;
  std::vector<SlotBuffers> slots_;
  std::vector<QkvSet> qkv_;  // one per layer
  // Pending merged-QKV dispatch (overlapped route).  Stored as members because
  // the worker job outlives run_qkv_submit().
  int pending_slots_[3] = {0, 0, 0};
  const int8_t* pending_qa_[3] = {nullptr, nullptr, nullptr};
  int32_t* pending_acc_[3] = {nullptr, nullptr, nullptr};
  int pending_layer_ = -1;
  int pending_rcs_[3] = {1, 1, 1};
  uint64_t pending_start_ns_ = 0;
  bool pending_active_ = false;
  Pool pool_;
  bool contexts_ready_ = false;
  bool weights_ready_ = false;
  uint64_t b_bytes_total_ = 0;
  // Functional counters: prove which native M buckets actually ran.
  uint64_t bucket_calls_[kVariants] = {};
  uint64_t bucket_true_rows_[kVariants] = {};
  std::string description_;
  // Per-core so the three workers never contend on one struct.
  PhaseTotals phases_[3][7];
  bool profiling_ = false;
};

}  // namespace m3

#endif  // HAVE_RKNN
