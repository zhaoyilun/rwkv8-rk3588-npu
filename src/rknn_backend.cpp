#include "rknn_backend.hpp"

#ifdef HAVE_RKNN

#include <chrono>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <sched.h>
#include <cerrno>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace m3 {
namespace {

constexpr int kCores = 3;

uint64_t ns_now() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
}

void init_log(const char* format, ...) {
  va_list args;
  va_start(args, format);
  std::vfprintf(stderr, format, args);
  va_end(args);
  std::fputc('\n', stderr);
  std::fflush(stderr);
}

// A non-null rknn_tensor_mem with a null virt_addr or short size is not safe to
// memset/memcpy; treat it as an init error instead of crashing.
bool valid_mem(const char* tag, const rknn_tensor_mem* mem, uint32_t need) {
  if (mem == nullptr) {
    init_log("[init] %s FAIL: rknn_create_mem returned null", tag);
    return false;
  }
  if (mem->virt_addr == nullptr || mem->size < need) {
    init_log("[init] %s FAIL: mem=%p virt=%p size=%u need=%u", tag,
             static_cast<const void*>(mem), mem->virt_addr, mem->size, need);
    return false;
  }
  return true;
}
const char* kMatrixNames[7] = {"att.receptance.w", "att.key.w",   "att.value.w",
                               "att.output.w",     "ffn.key.w",   "ffn.value.w",
                               "head.w"};

const rknn_core_mask kMasks[kCores] = {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1,
                                      RKNN_NPU_CORE_2};

uint64_t matmul_dims_product(const rknn_matmul_tensor_attr& attr) {
  if (attr.n_dims == 0 || attr.n_dims > RKNN_MAX_DIMS) return 0;
  uint64_t product = 1;
  for (uint32_t i = 0; i < attr.n_dims; ++i) product *= attr.dims[i];
  return product;
}

// A/C are created with AC_layout=NORM, so they must describe exactly `rows`
// normal-layout rows of `cols` elements.  Some runtime versions flatten the
// dims to a single product (n_dims==1); accept that, but if the dims are
// explicit they must be (rows, cols) with any trailing extent equal to 1.
bool normal_rows_attr_ok(const rknn_matmul_tensor_attr& attr, uint64_t rows,
                         uint64_t cols) {
  if (matmul_dims_product(attr) != rows * cols) return false;
  if (attr.n_dims >= 2) {
    if (attr.dims[0] != uint32_t(rows) || attr.dims[1] != uint32_t(cols))
      return false;
    for (uint32_t i = 2; i < attr.n_dims; ++i) {
      if (attr.dims[i] != 1) return false;
    }
  }
  return true;
}

std::string rc_string(int rc) {
  switch (rc) {
    case RKNN_SUCC:
      return "RKNN_SUCC";
    case RKNN_ERR_FAIL:
      return "RKNN_ERR_FAIL";
    case RKNN_ERR_TIMEOUT:
      return "RKNN_ERR_TIMEOUT";
    case RKNN_ERR_DEVICE_UNAVAILABLE:
      return "RKNN_ERR_DEVICE_UNAVAILABLE";
    case RKNN_ERR_MALLOC_FAIL:
      return "RKNN_ERR_MALLOC_FAIL";
    case RKNN_ERR_PARAM_INVALID:
      return "RKNN_ERR_PARAM_INVALID";
    case RKNN_ERR_CTX_INVALID:
      return "RKNN_ERR_CTX_INVALID";
    case RKNN_ERR_INPUT_INVALID:
      return "RKNN_ERR_INPUT_INVALID";
    case RKNN_ERR_OUTPUT_INVALID:
      return "RKNN_ERR_OUTPUT_INVALID";
    case RKNN_ERR_DEVICE_UNMATCH:
      return "RKNN_ERR_DEVICE_UNMATCH";
    default:
      return "rc=" + std::to_string(rc);
  }
}

}  // namespace

RknnBackend::Pool::~Pool() { stop(); }

namespace {
// Spin budget: one iteration is a relaxed load plus YIELD, so 30000 iterations
// is roughly 40-100 us -- long enough to cover the CPU work between two NPU
// dispatches, short enough that an idle pool stops burning cores.
constexpr int kSpinWorker = 30000;
constexpr int kSpinSubmit = 400000;
constexpr uint64_t kSubmitTimeoutNs = 5000000000ull;  // far beyond any dispatch
inline void cpu_relax() { asm volatile("yield" ::: "memory"); }
}  // namespace

void RknnBackend::Pool::park_until_next_generation(uint64_t seen) {
  // The low 32 bits of the generation counter are the futex word.  The kernel
  // compares and sleeps atomically, and futex_wake() from submit() observes the
  // same word, so a wakeup cannot be lost the way a lost condvar notify can.
  uint32_t* word = reinterpret_cast<uint32_t*>(&generation_);
  const uint32_t expected = static_cast<uint32_t>(seen);
  while (true) {
    const long rc = syscall(SYS_futex, word, FUTEX_WAIT_PRIVATE, expected, nullptr,
                            nullptr, 0);
    if (rc == -1) {
      const int err = errno;
      if (err == EAGAIN || err == EINTR) return;  // value changed / interrupted
    } else {
      return;
    }
    if (static_cast<uint32_t>(generation_.load(std::memory_order_acquire)) != expected)
      return;
  }
}

void RknnBackend::Pool::wake_workers() {
  uint32_t* word = reinterpret_cast<uint32_t*>(&generation_);
  syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

void RknnBackend::Pool::start() {
  if (started_) return;
  generation_.store(0, std::memory_order_relaxed);
  completed_.store(0, std::memory_order_relaxed);
  parked_.store(0, std::memory_order_relaxed);
  stop_.store(false, std::memory_order_relaxed);
  job_ = nullptr;
  for (int core = 0; core < kCores; ++core) {
    worker_state_[core].store(0, std::memory_order_relaxed);
    worker_seen_[core].store(0, std::memory_order_relaxed);
    worker_gen_[core].store(0, std::memory_order_relaxed);
  }
  started_ = true;
  for (int core = 0; core < kCores; ++core) {
    threads_[core] = std::thread([this, core] { loop(core); });
  }
}

void RknnBackend::Pool::stop() {
  if (!started_) return;
  stop_.store(true, std::memory_order_release);
  wake_workers();
  for (int core = 0; core < kCores; ++core) {
    if (threads_[core].joinable()) threads_[core].join();
  }
  generation_.store(0, std::memory_order_relaxed);
  completed_.store(0, std::memory_order_relaxed);
  parked_.store(0, std::memory_order_relaxed);
  stop_.store(false, std::memory_order_relaxed);
  job_ = nullptr;
  started_ = false;
}

void RknnBackend::Pool::loop(int core) {
  uint64_t seen = 0;
  for (;;) {
    uint64_t g = generation_.load(std::memory_order_acquire);
    if (g == seen) {
      int spins = 0;
      while ((g = generation_.load(std::memory_order_acquire)) == seen) {
        if (stop_.load(std::memory_order_relaxed)) return;
        if (++spins > kSpinWorker) {
          worker_state_[core].store(1, std::memory_order_relaxed);
          parked_.fetch_add(1, std::memory_order_relaxed);
          park_until_next_generation(seen);
          parked_.fetch_sub(1, std::memory_order_relaxed);
          worker_state_[core].store(0, std::memory_order_relaxed);
          g = generation_.load(std::memory_order_acquire);
          break;
        }
        cpu_relax();
      }
    }
    if (stop_.load(std::memory_order_relaxed)) return;
    seen = g;
    worker_state_[core].store(2, std::memory_order_relaxed);
    worker_seen_[core].store(seen, std::memory_order_relaxed);
    worker_gen_[core].store(0, std::memory_order_relaxed);
    job_(core);
    worker_gen_[core].store(seen, std::memory_order_relaxed);
    worker_state_[core].store(0, std::memory_order_relaxed);
    completed_.fetch_add(1, std::memory_order_acq_rel);
  }
}

void RknnBackend::Pool::enqueue(const std::function<void(int)>& job) {
  job_ = job;
  const uint64_t generation = generation_.fetch_add(1, std::memory_order_release) + 1;
  wake_workers();
  pending_target_ = generation * uint64_t(kCores);
}

void RknnBackend::Pool::wait() {
  const uint64_t target = pending_target_;
  int spins = 0;
  uint64_t yields = 0;
  const uint64_t start_ns = ns_now();
  while (completed_.load(std::memory_order_acquire) < target) {
    if (++spins > kSpinSubmit) {
      sched_yield();
      spins = 0;
      if ((++yields & 0x3ffu) == 0 && ns_now() - start_ns > kSubmitTimeoutNs) {
        std::fprintf(stderr,
                     "[pool] submit timeout after %llu ms: generation=%llu "
                     "completed=%llu target=%llu parked=%d stop=%d\n",
                     static_cast<unsigned long long>((ns_now() - start_ns) / 1000000ull),
                     static_cast<unsigned long long>(generation_.load()),
                     static_cast<unsigned long long>(completed_.load()),
                     static_cast<unsigned long long>(target), parked_.load(),
                     int(stop_.load()));
        for (int c = 0; c < kCores; ++c) {
          std::fprintf(stderr, "[pool]   core=%d state=%d seen=%llu finished_gen=%llu\n",
                       c, worker_state_[c].load(),
                       static_cast<unsigned long long>(worker_seen_[c].load()),
                       static_cast<unsigned long long>(worker_gen_[c].load()));
        }
        std::fflush(stderr);
        std::abort();
      }
    } else {
      cpu_relax();
    }
  }
}

void RknnBackend::Pool::submit(const std::function<void(int)>& job) {
  enqueue(job);
  wait();
}

RknnBackend::RknnBackend(const WeightTable& weights) : weights_(weights) {
  slots_.resize(static_cast<size_t>(weights_.n_slots()));
}

RknnBackend::~RknnBackend() { destroy(); }

bool RknnBackend::init(std::string* error) {
  init_log("[init] begin RknnBackend::init");
  if (contexts_ready_ || weights_ready_) destroy();
  // destroy() clears slots_; a second init() must rebuild the per-slot array.
  slots_.assign(static_cast<size_t>(weights_.n_slots()), SlotBuffers{});
  for (int v = 0; v < kVariants; ++v) {
    bucket_calls_[v] = 0;
    bucket_true_rows_[v] = 0;
  }
  b_bytes_total_ = 0;
  description_.clear();
  init_log("[init] slots=%zu", slots_.size());
  if (!create_contexts(error)) {
    destroy();
    return false;
  }
  if (!upload_weights(error)) {
    destroy();
    return false;
  }
  if (!bind_decode_variant(error)) {
    destroy();
    return false;
  }
  if (!create_qkv_contexts(error)) {
    destroy();
    return false;
  }
  init_log("[init] pool start before");
  pool_.start();
  init_log("[init] pool start after");
  // NOTE: on the RK3588 musl/static-libstdc++ build, numeric insertion via
  // std::ostringstream is truncated (pre-existing; the old board e2e log shows
  // the same).  snprintf numeric formatting is known-good there, so the
  // human-readable summary uses it.
  {
    char buffer[512];
    std::snprintf(
        buffer, sizeof(buffer),
        "rknn-int8-native-3core: %zu unique shapes x 3 independent contexts "
        "(CORE_0/1/2), dynamic M={1,4,8,16} buckets (decode runs real M=1; a "
        "chunk pads up to the smallest bucket >= its true rows), A/C allocated "
        "at max M, one shared B per slot, B_quant_type=PER_LAYER_SYM "
        "(2.4.1b0 raw-accumulator workaround), B bytes=%llu",
        contexts_.size(), static_cast<unsigned long long>(b_bytes_total_));
    description_ = buffer;
  }
  init_log("[init] done contexts=%zu b_bytes=%llu", contexts_.size(),
           static_cast<unsigned long long>(b_bytes_total_));
  return true;
}

bool RknnBackend::create_contexts(std::string* error) {
  init_log("[init] create_contexts begin");
  contexts_.clear();
  // Mark contexts as owning resources immediately: if anything below fails,
  // destroy() must clean up the partially created contexts/mems.
  contexts_ready_ = true;
  // One context set per weight slot.  Sharing one context per (K, N_sub) shape
  // forced rknn_matmul_set_io_mem(B) on every dispatch, which the board profile
  // showed costs O(B bytes) (42 us for a 768x768 slice, 868 us for the head,
  // ~5.2 ms per decode token in total).  A slot-private context keeps A/B/C
  // bound for the whole decode run instead.
  const int n_slots = weights_.n_slots();
  contexts_.resize(static_cast<size_t>(n_slots));
  for (int slot = 0; slot < n_slots; ++slot) {
    const QuantSlices& q = weights_.at_slot(slot);
    ContextSet& set = contexts_[static_cast<size_t>(slot)];
    set.K = q.K;
    set.N_sub = q.n_sub;
    for (int v = 0; v < kVariants; ++v) {
      set.shapes[v].M = kBucketM[v];
      set.shapes[v].K = q.K;
      set.shapes[v].N = q.n_sub;
    }
  }

  init_log("[init] create_contexts slots=%d; one dynamic-shape context set per "
           "slot with M={1,4,8,16}; A/C at max M, one B per slot",
           n_slots);
  uint64_t ac_bytes = 0;
  for (int slot = 0; slot < n_slots; ++slot) {
    ContextSet& set = contexts_[static_cast<size_t>(slot)];
    for (int core = 0; core < kCores; ++core) {
      rknn_matmul_info info{};
      // create_dynamic_shape ignores info.M/K/N (vendor docs); the supported
      // M list is carried by set.shapes[].  K/N are equal for both variants.
      info.type = RKNN_INT8_MM_INT8_TO_INT32;
      info.B_layout = RKNN_MM_LAYOUT_NATIVE;
      info.AC_layout = RKNN_MM_LAYOUT_NORM;
      // M1 weights are per-output-channel INT8, but librknnrt 2.4.1b0's
      // PER_CHANNEL_SYM + INT8_MM_INT8_TO_INT32 path returns all-zero C on the
      // RK3588 board (create/mask/sync/io/run/c_sync all rc=0).  Measured
      // 2026-12-04: raw_perchannel max_abs_err=186010, abs_sum=0, while the
      // identical qA/qB with PER_LAYER_SYM is exact.  Since this matmul type
      // only needs the raw int32 accumulator and M1's per-channel scales are
      // applied on the CPU (same as M2), PER_LAYER_SYM is used here as the
      // raw-accumulator execution mode.  It does not change the weight bytes,
      // the scales, or the math.  The same mode is kept for all dynamic
      // buckets so run() (M=1) and run_batch() (M in {4,8,16}) share one
      // accumulated-int32 contract.
      info.B_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
      info.AC_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
      info.iommu_domain_id = 0;

      init_log("[ctx] create_dynamic_shape before slot=%d K=%d N_sub=%d "
               "core=%d M={1,4,8,16}",
               slot, set.K, set.N_sub, core);
      rknn_matmul_io_attr io[kVariants]{};
      set.create_rc[core] = rknn_matmul_create_dynamic_shape(
          &set.ctx[core], &info, kVariants, set.shapes, io);
      init_log("[ctx] create_dynamic_shape after  slot=%d K=%d N_sub=%d "
               "core=%d rc=%d ctx=%llu",
               slot, set.K, set.N_sub, core, set.create_rc[core],
               static_cast<unsigned long long>(set.ctx[core]));
      if (set.create_rc[core] != RKNN_SUCC) {
        if (error != nullptr) {
          *error = "rknn_matmul_create_dynamic_shape failed for K=" +
                   std::to_string(set.K) + " N_sub=" + std::to_string(set.N_sub) +
                   " core=" + std::to_string(core) + ": " +
                   rc_string(set.create_rc[core]);
        }
        return false;
      }
      for (int v = 0; v < kVariants; ++v) set.io[core][v] = io[v];

      for (int v = 0; v < kVariants; ++v) {
        const rknn_matmul_io_attr& vio = set.io[core][v];
        const uint64_t m = uint64_t(set.shapes[v].M);
        const uint64_t expect_a = m * uint64_t(set.K);
        const uint64_t expect_b = uint64_t(set.K) * uint64_t(set.N_sub);
        const uint64_t expect_c = m * uint64_t(set.N_sub);
        const bool attr_ok =
            vio.A.type == RKNN_TENSOR_INT8 && vio.A.size >= expect_a &&
            normal_rows_attr_ok(vio.A, m, uint64_t(set.K)) &&
            vio.B.type == RKNN_TENSOR_INT8 && vio.B.size >= expect_b &&
            vio.B.n_dims == 4 &&
            vio.B.dims[0] == uint32_t(set.N_sub / 32) &&
            vio.B.dims[1] == uint32_t(set.K / 32) && vio.B.dims[2] == 32 &&
            vio.B.dims[3] == 32 && matmul_dims_product(vio.B) == expect_b &&
            vio.C.type == RKNN_TENSOR_INT32 &&
            vio.C.size >= expect_c * sizeof(int32_t) &&
            normal_rows_attr_ok(vio.C, m, uint64_t(set.N_sub));
        if (!attr_ok) {
          if (error != nullptr) {
            std::ostringstream msg;
            msg << "unexpected dynamic matmul io attr for K=" << set.K
                << " N_sub=" << set.N_sub << " M=" << m << " variant=" << v
                << " core=" << core << ": A=" << vio.A.size << "/"
                << int(vio.A.type) << " prod=" << matmul_dims_product(vio.A)
                << " dims=" << vio.A.n_dims << ":" << vio.A.dims[0] << ","
                << vio.A.dims[1] << " (want " << expect_a << " as (" << m << ","
                << set.K << ")) B=" << vio.B.size << "/" << int(vio.B.type)
                << " dims=" << vio.B.n_dims << ":" << vio.B.dims[0] << ","
                << vio.B.dims[1] << "," << vio.B.dims[2] << "," << vio.B.dims[3]
                << " (want " << (set.N_sub / 32) << "," << (set.K / 32)
                << ",32,32, " << expect_b << " bytes) C=" << vio.C.size << "/"
                << int(vio.C.type) << " prod=" << matmul_dims_product(vio.C)
                << " dims=" << vio.C.n_dims << ":" << vio.C.dims[0] << ","
                << vio.C.dims[1] << " (want " << expect_c << " as (" << m << ","
                << set.N_sub << "))";
            *error = msg.str();
          }
          return false;
        }
        if (vio.B.size != expect_b) {
          std::printf(
              "[rknn] note: B size %u != K*N_sub=%llu for K=%d N_sub=%d core=%d "
              "variant=%d; tail is zero-padded\n",
              vio.B.size, static_cast<unsigned long long>(expect_b), set.K,
              set.N_sub, core, v);
        }
        init_log("[ctx] variant M=%llu core=%d A=%u(%d) B=%u(%d) C=%u(%d) "
                 "A_dims=%u:%u,%u C_dims=%u:%u,%u",
                 static_cast<unsigned long long>(m), core, vio.A.size,
                 int(vio.A.type), vio.B.size, int(vio.B.type), vio.C.size,
                 int(vio.C.type), vio.A.n_dims, vio.A.dims[0], vio.A.dims[1],
                 vio.C.n_dims, vio.C.dims[0], vio.C.dims[1]);
      }
      if (set.io[core][0].B.size != set.io[core][1].B.size ||
          matmul_dims_product(set.io[core][0].B) !=
              matmul_dims_product(set.io[core][1].B)) {
        if (error != nullptr)
          *error = "dynamic variants disagree on B attr (single B buffer reused)";
        return false;
      }

      init_log("[ctx] mask before slot=%d K=%d N_sub=%d core=%d ctx=%llu",
               slot, set.K, set.N_sub, core,
               static_cast<unsigned long long>(set.ctx[core]));
      set.mask_rc[core] = rknn_matmul_set_core_mask(set.ctx[core], kMasks[core]);
      init_log("[ctx] mask after  slot=%d K=%d N_sub=%d core=%d rc=%d",
               slot, set.K, set.N_sub, core, set.mask_rc[core]);
      if (set.mask_rc[core] != RKNN_SUCC) {
        if (error != nullptr) {
          *error = "rknn_matmul_set_core_mask failed for core=" +
                   std::to_string(core) + ": " + rc_string(set.mask_rc[core]);
        }
        return false;
      }

      uint32_t a_size = 0;
      uint32_t c_size = 0;
      for (int v = 0; v < kVariants; ++v) {
        if (set.io[core][v].A.size > a_size) a_size = set.io[core][v].A.size;
        if (set.io[core][v].C.size > c_size) c_size = set.io[core][v].C.size;
      }
      set.a_bytes[core] = a_size;
      set.c_bytes[core] = c_size;
      init_log("[ctx] memA/C before slot=%d core=%d A=%u C=%u ac_bytes_before=%llu",
               slot, core, a_size, c_size,
               static_cast<unsigned long long>(ac_bytes));
      set.a_mem[core] = rknn_create_mem(set.ctx[core], a_size);
      set.c_mem[core] = rknn_create_mem(set.ctx[core], c_size);
      {
        const std::string tag = "A slot=" + std::to_string(slot) +
                                " K=" + std::to_string(set.K) +
                                " N_sub=" + std::to_string(set.N_sub) +
                                " core=" + std::to_string(core);
        if (!valid_mem(tag.c_str(), set.a_mem[core], a_size)) return false;
      }
      {
        const std::string tag = "C slot=" + std::to_string(slot) +
                                " K=" + std::to_string(set.K) +
                                " N_sub=" + std::to_string(set.N_sub) +
                                " core=" + std::to_string(core);
        if (!valid_mem(tag.c_str(), set.c_mem[core], c_size)) return false;
      }
      std::memset(set.a_mem[core]->virt_addr, 0, a_size);
      std::memset(set.c_mem[core]->virt_addr, 0, c_size);

      // Probe both variants at init: this validates that the max-size A/C
      // allocations are accepted with the per-M attr and that the dynamic
      // shape switch itself works.  Each dispatch repeats the switch.
      for (int v = 0; v < kVariants; ++v) {
        const int shape_rc =
            rknn_matmul_set_dynamic_shape(set.ctx[core], &set.shapes[v]);
        const int a_rc = shape_rc == RKNN_SUCC
                             ? rknn_matmul_set_io_mem(set.ctx[core], set.a_mem[core],
                                                      &set.io[core][v].A)
                             : shape_rc;
        const int c_rc = a_rc == RKNN_SUCC
                             ? rknn_matmul_set_io_mem(set.ctx[core], set.c_mem[core],
                                                      &set.io[core][v].C)
                             : a_rc;
        init_log("[ctx] probe variant M=%d core=%d shape_rc=%d a_rc=%d c_rc=%d",
                 set.shapes[v].M, core, shape_rc, a_rc, c_rc);
        if (shape_rc != RKNN_SUCC || a_rc != RKNN_SUCC || c_rc != RKNN_SUCC) {
          if (error != nullptr) {
            std::ostringstream msg;
            msg << "dynamic-shape io probe failed for K=" << set.K
                << " N_sub=" << set.N_sub << " M=" << set.shapes[v].M
                << " core=" << core << ": shape_rc=" << rc_string(shape_rc)
                << " a_rc=" << rc_string(a_rc) << " c_rc=" << rc_string(c_rc);
            *error = msg.str();
          }
          return false;
        }
      }
      ac_bytes += uint64_t(a_size) + uint64_t(c_size);
      set.bound_variant[core] = -1;
    }
    set.valid = true;
  }
  init_log("[init] create_contexts done contexts=%zu ac_bytes=%llu", contexts_.size(),
           static_cast<unsigned long long>(ac_bytes));
  return true;
}

bool RknnBackend::upload_weights(std::string* error) {
  init_log("[init] upload_weights begin slots=%d", weights_.n_slots());
  b_bytes_total_ = 0;
  // Same reasoning as create_contexts(): allow partial cleanup on failure.
  weights_ready_ = true;
  for (int slot = 0; slot < weights_.n_slots(); ++slot) {
    const QuantSlices& q = weights_.at_slot(slot);
    SlotBuffers& buffers = slots_[static_cast<size_t>(slot)];
    buffers.shape_index = slot;
    ContextSet& set = contexts_[static_cast<size_t>(slot)];
    for (int core = 0; core < kCores; ++core) {
      uint32_t b_size = 0;
      for (int v = 0; v < kVariants; ++v) {
        if (set.io[core][v].B.size > b_size) b_size = set.io[core][v].B.size;
      }
      if (q.nbytes[core] > b_size) {
        init_log("[memB] FAIL slot=%d core=%d source_bytes=%u B_size=%u", slot, core,
                 q.nbytes[core], b_size);
        if (error != nullptr) {
          *error = "B source bytes exceed io.B.size for slot=" + std::to_string(slot) +
                   " core=" + std::to_string(core);
        }
        return false;
      }
      init_log("[memB] create before slot=%d layer=%d matrix=%s K=%d "
               "N_sub=%d core=%d size=%u total_before=%llu",
               slot, q.layer, kMatrixNames[q.matrix], q.K, q.n_sub, core,
               b_size, static_cast<unsigned long long>(b_bytes_total_));
      buffers.b_mem[core] = rknn_create_mem(set.ctx[core], b_size);
      init_log("[memB] create after  slot=%d core=%d mem=%p virt=%p size=%u",
               slot, core, static_cast<void*>(buffers.b_mem[core]),
               buffers.b_mem[core] != nullptr ? buffers.b_mem[core]->virt_addr : nullptr,
               buffers.b_mem[core] != nullptr ? buffers.b_mem[core]->size : 0u);
      {
        const std::string tag = "B slot=" + std::to_string(slot) +
                                " layer=" + std::to_string(q.layer) +
                                " matrix=" + kMatrixNames[q.matrix] +
                                " core=" + std::to_string(core);
        if (!valid_mem(tag.c_str(), buffers.b_mem[core], b_size)) return false;
      }
      uint8_t* dst = static_cast<uint8_t*>(buffers.b_mem[core]->virt_addr);
      init_log("[memB] copy before slot=%d core=%d src=%p dst=%p bytes=%u pad=%u",
               slot, core, static_cast<const void*>(q.native[core]),
               static_cast<void*>(dst), q.nbytes[core],
               b_size > q.nbytes[core] ? b_size - q.nbytes[core] : 0u);
      std::memcpy(dst, q.native[core], q.nbytes[core]);
      if (b_size > q.nbytes[core]) {
        std::memset(dst + q.nbytes[core], 0, b_size - q.nbytes[core]);
      }
      init_log("[memB] copy after  slot=%d core=%d total_after=%llu", slot, core,
               static_cast<unsigned long long>(b_bytes_total_ + q.nbytes[core]));
      init_log("[memB] sync before slot=%d core=%d mem=%p", slot, core,
               static_cast<void*>(buffers.b_mem[core]));
      const int sync_rc =
          rknn_mem_sync(set.ctx[core], buffers.b_mem[core], RKNN_MEMORY_SYNC_TO_DEVICE);
      init_log("[memB] sync after  slot=%d core=%d rc=%d", slot, core, sync_rc);
      if (sync_rc != RKNN_SUCC) {
        if (error != nullptr) {
          *error = "rknn_mem_sync(B) failed for slot=" + std::to_string(slot) +
                   " core=" + std::to_string(core) + ": " + rc_string(sync_rc);
        }
        return false;
      }
      b_bytes_total_ += q.nbytes[core];
    }
  }
  init_log("[init] upload_weights done b_bytes=%llu",
           static_cast<unsigned long long>(b_bytes_total_));
  return true;
}

// Bind the M=1 variant on every (slot, core) once.  Each slot has its own
// contexts and its A/B/C addresses never change, so the whole decode run then
// issues no set_dynamic_shape / set_io_mem at all.
bool RknnBackend::bind_decode_variant(std::string* error) {
  for (size_t slot = 0; slot < contexts_.size(); ++slot) {
    ContextSet& set = contexts_[slot];
    SlotBuffers& buffers = slots_[slot];
    for (int core = 0; core < kCores; ++core) {
      rknn_matmul_io_attr& vio = set.io[core][kVariantM1];
      int rc = rknn_matmul_set_dynamic_shape(set.ctx[core], &set.shapes[kVariantM1]);
      if (rc == RKNN_SUCC)
        rc = rknn_matmul_set_io_mem(set.ctx[core], set.a_mem[core], &vio.A);
      if (rc == RKNN_SUCC)
        rc = rknn_matmul_set_io_mem(set.ctx[core], buffers.b_mem[core], &vio.B);
      if (rc == RKNN_SUCC)
        rc = rknn_matmul_set_io_mem(set.ctx[core], set.c_mem[core], &vio.C);
      if (rc != RKNN_SUCC) {
        if (error != nullptr)
          *error = "bind M=1 failed for slot=" + std::to_string(slot) +
                   " core=" + std::to_string(core) + ": " + rc_string(rc);
        return false;
      }
      set.bound_variant[core] = kVariantM1;
    }
  }
  init_log("[init] bind_decode_variant done slots=%zu", contexts_.size());
  return true;
}

// One fixed-shape M=1/K=768/N=768 context per (layer, core): core c computes
// matrix c (0=att.receptance, 1=att.key, 2=att.value) over ALL 768 output
// channels.  This collapses the three 768x768 dispatches of a layer into one,
// which matters because rknn_matmul_run costs ~130 us of fixed latency.
bool RknnBackend::create_qkv_contexts(std::string* error) {
  qkv_.clear();
  const int n_layer = weights_.n_layer();
  const int E = weights_.at_slot(0).N;  // 768 output channels per att matrix
  qkv_.resize(static_cast<size_t>(n_layer));
  bool ok = true;
  for (int layer = 0; layer < n_layer; ++layer) {
    QkvSet& set = qkv_[static_cast<size_t>(layer)];
    for (int core = 0; core < kCores; ++core) {
      const QuantSlices& q = weights_.at_slot(layer * 6 + core);  // R, K, V
      if (q.K != E || q.N != E) {
        if (error != nullptr) *error = "merged QKV route: unexpected att shape";
        return false;
      }
      rknn_matmul_info info{};
      info.M = 1;
      info.K = q.K;
      info.N = q.N;
      info.type = RKNN_INT8_MM_INT8_TO_INT32;
      info.B_layout = RKNN_MM_LAYOUT_NATIVE;
      info.AC_layout = RKNN_MM_LAYOUT_NORM;
      info.B_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
      info.AC_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
      info.iommu_domain_id = 0;
      rknn_matmul_io_attr io{};
      const int create_rc = rknn_matmul_create(&set.ctx[core], &info, &io);
      if (create_rc != RKNN_SUCC) {
        if (error != nullptr)
          *error = "merged QKV rknn_matmul_create failed layer=" +
                   std::to_string(layer) + " core=" + std::to_string(core) + ": " +
                   rc_string(create_rc);
        return false;
      }
      set.io[core] = io;
      const uint64_t expect_a = uint64_t(q.K);
      const uint64_t expect_b = uint64_t(q.K) * uint64_t(q.N);
      const uint64_t expect_c = uint64_t(q.N) * sizeof(int32_t);
      if (io.A.size < expect_a || io.B.size < expect_b || io.C.size < expect_c) {
        if (error != nullptr)
          *error = "merged QKV io attr too small layer=" + std::to_string(layer) +
                   " core=" + std::to_string(core) + ": A=" +
                   std::to_string(io.A.size) + "/" + std::to_string(expect_a) +
                   " B=" + std::to_string(io.B.size) + "/" +
                   std::to_string(expect_b) + " C=" + std::to_string(io.C.size) +
                   "/" + std::to_string(expect_c);
        return false;
      }
      const int mask_rc = rknn_matmul_set_core_mask(set.ctx[core], kMasks[core]);
      if (mask_rc != RKNN_SUCC) {
        if (error != nullptr)
          *error = "merged QKV core mask failed layer=" + std::to_string(layer) +
                   ": " + rc_string(mask_rc);
        return false;
      }
      set.a_bytes[core] = io.A.size;
      set.c_bytes[core] = io.C.size;
      set.a_mem[core] = rknn_create_mem(set.ctx[core], set.a_bytes[core]);
      set.b_mem[core] = rknn_create_mem(set.ctx[core], io.B.size);
      set.c_mem[core] = rknn_create_mem(set.ctx[core], set.c_bytes[core]);
      const std::string tag = "merged QKV layer=" + std::to_string(layer) +
                              " core=" + std::to_string(core);
      if (!valid_mem(tag.c_str(), set.a_mem[core], set.a_bytes[core])) return false;
      if (!valid_mem(tag.c_str(), set.b_mem[core], io.B.size)) return false;
      if (!valid_mem(tag.c_str(), set.c_mem[core], set.c_bytes[core])) return false;
      // B: the three N=256 native slices concatenated are exactly the N=768
      // native layout, so a straight copy of the slot's three slices is valid.
      uint8_t* b_dst = static_cast<uint8_t*>(set.b_mem[core]->virt_addr);
      size_t offset = 0;
      for (int part = 0; part < kCores; ++part) {
        if (q.nbytes[part] + offset > io.B.size) {
          if (error != nullptr) *error = "merged QKV B overflow";
          return false;
        }
        std::memcpy(b_dst + offset, q.native[part], q.nbytes[part]);
        offset += q.nbytes[part];
      }
      if (offset < io.B.size)
        std::memset(b_dst + offset, 0, io.B.size - offset);
      std::memset(set.a_mem[core]->virt_addr, 0, set.a_bytes[core]);
      std::memset(set.c_mem[core]->virt_addr, 0, set.c_bytes[core]);
      int rc = rknn_matmul_set_io_mem(set.ctx[core], set.a_mem[core], &set.io[core].A);
      if (rc == RKNN_SUCC)
        rc = rknn_matmul_set_io_mem(set.ctx[core], set.b_mem[core], &set.io[core].B);
      if (rc == RKNN_SUCC)
        rc = rknn_matmul_set_io_mem(set.ctx[core], set.c_mem[core], &set.io[core].C);
      if (rc == RKNN_SUCC)
        rc = rknn_mem_sync(set.ctx[core], set.b_mem[core], RKNN_MEMORY_SYNC_TO_DEVICE);
      if (rc != RKNN_SUCC) {
        if (error != nullptr)
          *error = "merged QKV bind/sync failed layer=" + std::to_string(layer) +
                   " core=" + std::to_string(core) + ": " + rc_string(rc);
        return false;
      }
    }
    set.valid = true;
  }
  init_log("[init] create_qkv_contexts done layers=%d bytes=%llu", n_layer,
           static_cast<unsigned long long>(uint64_t(n_layer) * 3ull *
                                           uint64_t(E) * uint64_t(E)));
  (void)ok;
  return true;
}

bool RknnBackend::run_qkv(const int slots[3], const int8_t* qa[3], int32_t* acc[3],
                          std::string* error) {
  if (!run_qkv_submit(slots, qa, acc, error)) return false;
  return run_qkv_wait(error);
}

bool RknnBackend::run_qkv_submit(const int slots[3], const int8_t* qa[3],
                                 int32_t* acc[3], std::string* error) {
  if (!contexts_ready_ || !weights_ready_ || qkv_.empty()) {
    if (error != nullptr) *error = "rknn backend: merged QKV route unavailable";
    return false;
  }
  if (pending_active_) {
    if (error != nullptr) *error = "rknn backend: merged QKV submit still pending";
    return false;
  }
  const int layer = weights_.at_slot(slots[0]).layer;
  if (layer < 0 || layer >= static_cast<int>(qkv_.size())) {
    if (error != nullptr) *error = "rknn backend: merged QKV layer out of range";
    return false;
  }
  for (int i = 0; i < 3; ++i) {
    pending_slots_[i] = slots[i];
    pending_qa_[i] = qa[i];
    pending_acc_[i] = acc[i];
    pending_rcs_[i] = RKNN_SUCC;
  }
  pending_layer_ = layer;
  pending_active_ = true;
  pending_start_ns_ = ns_now();
  pool_.enqueue([this](int core) {
    QkvSet& set = qkv_[static_cast<size_t>(pending_layer_)];
    const QuantSlices& q0 = weights_.at_slot(pending_slots_[0]);
    const size_t k = static_cast<size_t>(q0.K);
    const size_t row_c = static_cast<size_t>(q0.N) * sizeof(int32_t);
    std::memcpy(set.a_mem[core]->virt_addr, pending_qa_[core], k);
    int rc = rknn_mem_sync(set.ctx[core], set.a_mem[core], RKNN_MEMORY_SYNC_TO_DEVICE);
    if (rc == RKNN_SUCC) rc = rknn_matmul_run(set.ctx[core]);
    if (rc == RKNN_SUCC)
      rc = rknn_mem_sync(set.ctx[core], set.c_mem[core], RKNN_MEMORY_SYNC_FROM_DEVICE);
    if (rc == RKNN_SUCC) {
      std::memcpy(pending_acc_[core], set.c_mem[core]->virt_addr, row_c);
    }
    pending_rcs_[core] = rc;
  });
  return true;
}

bool RknnBackend::run_qkv_wait(std::string* error) {
  if (!pending_active_) {
    if (error != nullptr) *error = "rknn backend: no pending merged QKV dispatch";
    return false;
  }
  pool_.wait();
  pending_active_ = false;
  if (profiling_) {
    const QuantSlices& q0 = weights_.at_slot(pending_slots_[0]);
    phases_[kCores - 1][q0.matrix].wait_ns += ns_now() - pending_start_ns_;
  }
  ++bucket_calls_[kVariantM1];
  bucket_true_rows_[kVariantM1] += 3;
  for (int core = 0; core < kCores; ++core) {
    if (pending_rcs_[core] != RKNN_SUCC) {
      if (error != nullptr)
        *error = "merged QKV run failed layer=" + std::to_string(pending_layer_) +
                 " core=" + std::to_string(core) + ": " +
                 rc_string(pending_rcs_[core]);
      return false;
    }
  }
  return true;
}

void RknnBackend::destroy() {
  init_log("[destroy] begin contexts_ready=%d weights_ready=%d contexts=%zu slots=%zu",
           int(contexts_ready_), int(weights_ready_), contexts_.size(), slots_.size());
  pool_.stop();
  if (weights_ready_) {
    for (int slot = 0; slot < static_cast<int>(slots_.size()); ++slot) {
      SlotBuffers& buffers = slots_[static_cast<size_t>(slot)];
      if (buffers.shape_index < 0 ||
          buffers.shape_index >= static_cast<int>(contexts_.size())) {
        continue;
      }
      ContextSet& set = contexts_[static_cast<size_t>(buffers.shape_index)];
      for (int core = 0; core < kCores; ++core) {
        if (buffers.b_mem[core] != nullptr) {
          init_log("[destroy] B slot=%d core=%d mem=%p ctx=%llu before", slot, core,
                   static_cast<void*>(buffers.b_mem[core]),
                   static_cast<unsigned long long>(set.ctx[core]));
          const int rc = rknn_destroy_mem(set.ctx[core], buffers.b_mem[core]);
          init_log("[destroy] B slot=%d core=%d rc=%d after", slot, core, rc);
          buffers.b_mem[core] = nullptr;
        }
      }
    }
    weights_ready_ = false;
  }
  for (QkvSet& set : qkv_) {
    if (!set.valid) continue;
    for (int core = 0; core < kCores; ++core) {
      if (set.a_mem[core] != nullptr) rknn_destroy_mem(set.ctx[core], set.a_mem[core]);
      if (set.b_mem[core] != nullptr) rknn_destroy_mem(set.ctx[core], set.b_mem[core]);
      if (set.c_mem[core] != nullptr) rknn_destroy_mem(set.ctx[core], set.c_mem[core]);
      set.a_mem[core] = nullptr;
      set.b_mem[core] = nullptr;
      set.c_mem[core] = nullptr;
      if (set.ctx[core] != 0) {
        rknn_matmul_destroy(set.ctx[core]);
        set.ctx[core] = 0;
      }
    }
    set.valid = false;
  }
  qkv_.clear();
  if (contexts_ready_) {
    for (ContextSet& set : contexts_) {
      for (int core = 0; core < kCores; ++core) {
        if (set.a_mem[core] != nullptr) {
          init_log("[destroy] A K=%d N_sub=%d core=%d mem=%p ctx=%llu before", set.K,
                   set.N_sub, core, static_cast<void*>(set.a_mem[core]),
                   static_cast<unsigned long long>(set.ctx[core]));
          const int rc = rknn_destroy_mem(set.ctx[core], set.a_mem[core]);
          init_log("[destroy] A K=%d N_sub=%d core=%d rc=%d after", set.K, set.N_sub,
                   core, rc);
          set.a_mem[core] = nullptr;
        }
        if (set.c_mem[core] != nullptr) {
          init_log("[destroy] C K=%d N_sub=%d core=%d mem=%p ctx=%llu before", set.K,
                   set.N_sub, core, static_cast<void*>(set.c_mem[core]),
                   static_cast<unsigned long long>(set.ctx[core]));
          const int rc = rknn_destroy_mem(set.ctx[core], set.c_mem[core]);
          init_log("[destroy] C K=%d N_sub=%d core=%d rc=%d after", set.K, set.N_sub,
                   core, rc);
          set.c_mem[core] = nullptr;
        }
        if (set.create_rc[core] == RKNN_SUCC && set.ctx[core] != 0) {
          init_log("[destroy] ctx K=%d N_sub=%d core=%d ctx=%llu before", set.K,
                   set.N_sub, core,
                   static_cast<unsigned long long>(set.ctx[core]));
          const int rc = rknn_matmul_destroy(set.ctx[core]);
          init_log("[destroy] ctx K=%d N_sub=%d core=%d rc=%d after", set.K, set.N_sub,
                   core, rc);
          set.ctx[core] = 0;
        }
      }
      set.valid = false;
    }
    contexts_ready_ = false;
  }
  contexts_.clear();
  slots_.clear();
  init_log("[destroy] done contexts=%zu slots=%zu", contexts_.size(), slots_.size());
}

bool RknnBackend::run(int slot, const int8_t* qa, int32_t* acc, std::string* error) {
  // M=1 path: switch the dynamic-shape context to its registered M=1 variant,
  // so a single-row decode really executes native M=1 (not a padded M=16).
  return dispatch(slot, qa, 1, kVariantM1, acc, error);
}

bool RknnBackend::run_batch(int slot, const int8_t* qa_rows, int n_rows,
                            int32_t* acc_rows, std::string* error) {
  if (n_rows < 1 || n_rows > kBatchM) {
    if (error != nullptr)
      *error = "rknn backend: batch rows out of range [1," +
               std::to_string(kBatchM) + "]";
    return false;
  }
  // Pad up to the smallest registered bucket M >= n_rows.  Buckets {4,8,16}
  // cover chunk 5..15 by upward padding; n_rows==1 uses the real M=1 bucket.
  int variant = 0;
  while (variant + 1 < kVariants && n_rows > kBucketM[variant]) ++variant;
  if (n_rows > kBucketM[variant]) {
    if (error != nullptr) *error = "rknn backend: no dynamic bucket fits rows";
    return false;
  }
  return dispatch(slot, qa_rows, n_rows, variant, acc_rows, error);
}

bool RknnBackend::dispatch(int slot, const int8_t* qa_rows, int rows, int variant,
                           int32_t* acc_rows, std::string* error) {
  if (!contexts_ready_ || !weights_ready_) {
    if (error != nullptr) *error = "rknn backend is not initialized";
    return false;
  }
  if (slot < 0 || slot >= static_cast<int>(slots_.size())) {
    if (error != nullptr) *error = "rknn backend: slot out of range";
    return false;
  }
  if (variant < 0 || variant >= kVariants) {
    if (error != nullptr) *error = "rknn backend: invalid dynamic variant";
    return false;
  }
  if (rows < 1 || rows > kBatchM) {
    if (error != nullptr) *error = "rknn backend: invalid dispatch row count";
    return false;
  }
  if (qa_rows == nullptr || acc_rows == nullptr) {
    if (error != nullptr) *error = "rknn backend: null dispatch buffer";
    return false;
  }
  const QuantSlices& q = weights_.at_slot(slot);
  SlotBuffers& buffers = slots_[static_cast<size_t>(slot)];
  ContextSet& set = contexts_[static_cast<size_t>(slot)];
  if (rows > set.shapes[variant].M) {
    if (error != nullptr) *error = "rknn backend: dispatch rows exceed variant M";
    return false;
  }
  int rcs[kCores] = {RKNN_SUCC, RKNN_SUCC, RKNN_SUCC};

  const bool prof = profiling_;
  const uint64_t wait_start = prof ? ns_now() : 0;
  pool_.submit([&](int core) {
    rknn_tensor_mem* a = set.a_mem[core];
    rknn_tensor_mem* c = set.c_mem[core];
    rknn_matmul_io_attr& vio = set.io[core][variant];
    const size_t row_a = static_cast<size_t>(q.K);
    const size_t row_c = static_cast<size_t>(q.n_sub) * sizeof(int32_t);
    PhaseTotals* pt = prof ? &phases_[core][q.matrix] : nullptr;
    uint64_t t0 = prof ? ns_now() : 0;
    // Only rows beyond the real ones need to be zero: the device reads exactly
    // M rows of A, so for M=1 decode nothing is cleared at all.
    if (rows < set.shapes[variant].M) {
      const size_t row_a_bytes = static_cast<size_t>(q.K);
      std::memset(static_cast<uint8_t*>(a->virt_addr) + size_t(rows) * row_a_bytes, 0,
                  size_t(set.shapes[variant].M - rows) * row_a_bytes);
    }
    uint64_t t1 = prof ? ns_now() : 0;
    for (int row = 0; row < rows; ++row) {
      std::memcpy(static_cast<uint8_t*>(a->virt_addr) + size_t(row) * row_a,
                  qa_rows + size_t(row) * row_a, row_a);
    }
    uint64_t t2 = prof ? ns_now() : 0;
    int rc = RKNN_SUCC;
    if (set.bound_variant[core] != variant) {
      rc = rknn_matmul_set_dynamic_shape(set.ctx[core], &set.shapes[variant]);
      if (rc == RKNN_SUCC)
        rc = rknn_matmul_set_io_mem(set.ctx[core], a, &vio.A);
      if (rc == RKNN_SUCC)
        rc = rknn_matmul_set_io_mem(set.ctx[core], buffers.b_mem[core], &vio.B);
      if (rc == RKNN_SUCC)
        rc = rknn_matmul_set_io_mem(set.ctx[core], c, &vio.C);
      if (rc == RKNN_SUCC) set.bound_variant[core] = variant;
    }
    uint64_t t3 = prof ? ns_now() : 0;
    uint64_t t4 = t3;
    if (rc == RKNN_SUCC)
      rc = rknn_mem_sync(set.ctx[core], a, RKNN_MEMORY_SYNC_TO_DEVICE);
    uint64_t t5 = prof ? ns_now() : 0;
    if (rc == RKNN_SUCC) rc = rknn_matmul_run(set.ctx[core]);
    uint64_t t6 = prof ? ns_now() : 0;
    if (rc == RKNN_SUCC)
      rc = rknn_mem_sync(set.ctx[core], c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    uint64_t t7 = prof ? ns_now() : 0;
    if (rc == RKNN_SUCC) {
      for (int row = 0; row < rows; ++row) {
        std::memcpy(acc_rows + size_t(row) * size_t(q.N) +
                        size_t(core) * size_t(q.n_sub),
                    static_cast<const uint8_t*>(c->virt_addr) + size_t(row) * row_c,
                    row_c);
      }
    }
    uint64_t t8 = prof ? ns_now() : 0;
    if (pt != nullptr) {
      pt->memset_ns += t1 - t0;
      pt->copy_a_ns += t2 - t1;
      pt->shape_ns += t3 - t2;
      pt->io_ns += t4 - t3;
      pt->sync_a_ns += t5 - t4;
      pt->run_ns += t6 - t5;
      pt->sync_c_ns += t7 - t6;
      pt->copy_c_ns += t8 - t7;
      ++pt->calls;
    }
    rcs[core] = rc;
  });
  if (prof) {
    const uint64_t wait_ns = ns_now() - wait_start;
    phases_[kCores - 1][q.matrix].wait_ns += wait_ns;  // main thread only
  }

  for (int core = 0; core < kCores; ++core) {
    if (rcs[core] != RKNN_SUCC) {
      if (error != nullptr) {
        *error = "rknn run failed for slot=" + std::to_string(slot) + " (layer=" +
                 std::to_string(q.layer) + " matrix=" + kMatrixNames[q.matrix] +
                 " rows=" + std::to_string(rows) + " variant=" +
                 std::to_string(variant) + ") core=" + std::to_string(core) +
                 ": " + rc_string(rcs[core]);
      }
      return false;
    }
  }
  ++bucket_calls_[variant];
  bucket_true_rows_[variant] += static_cast<uint64_t>(rows);
  if (bucket_calls_[variant] == 1) {
    init_log("[rknn] first dispatch: dynamic bucket M=%d, rows=%d/%d, "
             "A=%u C=%u K=%d N_sub=%d %s",
             kBucketM[variant], rows, kBucketM[variant],
             set.io[0][variant].A.size, set.io[0][variant].C.size, q.K, q.n_sub,
             variant == kVariantM1 ? "(real single-row decode)"
                                   : "(padded batch)");
  }
  return true;
}

bool RknnBackend::dispatch_profiling(bool enable) {
  profiling_ = enable;
  return true;
}

void RknnBackend::reset_dispatch_profile() {
  for (int core = 0; core < kCores; ++core) {
    for (int m = 0; m < 7; ++m) phases_[core][m] = PhaseTotals{};
  }
}

std::string RknnBackend::dispatch_profile_report(int decode_steps) const {
  if (decode_steps <= 0) return std::string();
  std::string out;
  char line[512];
  out +=
      "[prof] per dispatch (us): matrix calls/tok wait  memset copyA  shape  io     "
      "syncA  run    syncC  copyC\n";
  for (int m = 0; m < 7; ++m) {
    PhaseTotals sum;
    for (int core = 0; core < kCores; ++core) {
      const PhaseTotals& p = phases_[core][m];
      sum.memset_ns += p.memset_ns;
      sum.copy_a_ns += p.copy_a_ns;
      sum.shape_ns += p.shape_ns;
      sum.io_ns += p.io_ns;
      sum.sync_a_ns += p.sync_a_ns;
      sum.run_ns += p.run_ns;
      sum.sync_c_ns += p.sync_c_ns;
      sum.copy_c_ns += p.copy_c_ns;
      sum.calls += p.calls;
    }
    sum.wait_ns = phases_[kCores - 1][m].wait_ns;
    if (sum.calls == 0) continue;
    // Each dispatch runs the job on all three cores, so the phase sums are
    // 3x per dispatch; average them back to one dispatch.
    const double dispatches = double(sum.calls) / double(kCores);
    const double inv = 1.0 / dispatches / 1000.0;
    std::snprintf(
        line, sizeof(line),
        "[prof] %-16s %7.2f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f\n",
        kMatrixNames[m], dispatches / double(decode_steps),
        double(sum.wait_ns) * inv, double(sum.memset_ns) * inv,
        double(sum.copy_a_ns) * inv, double(sum.shape_ns) * inv,
        double(sum.io_ns) * inv, double(sum.sync_a_ns) * inv,
        double(sum.run_ns) * inv, double(sum.sync_c_ns) * inv,
        double(sum.copy_c_ns) * inv);
    out += line;
  }
  return out;
}

uint64_t RknnBackend::padded_rows() const {
  uint64_t presented = 0;
  uint64_t true_rows = 0;
  for (int v = 0; v < kVariants; ++v) {
    presented += bucket_calls_[v] * uint64_t(kBucketM[v]);
    true_rows += bucket_true_rows_[v];
  }
  return presented > true_rows ? presented - true_rows : 0;
}

std::string RknnBackend::dispatch_summary() const {
  char buffer[640];
  std::snprintf(
      buffer, sizeof(buffer),
      "rknn dynamic dispatch: M=1 calls=%llu true_rows=%llu; "
      "M=4 calls=%llu true_rows=%llu; M=8 calls=%llu true_rows=%llu; "
      "M=16 calls=%llu true_rows=%llu; padded_rows=%llu",
      static_cast<unsigned long long>(bucket_calls_[0]),
      static_cast<unsigned long long>(bucket_true_rows_[0]),
      static_cast<unsigned long long>(bucket_calls_[1]),
      static_cast<unsigned long long>(bucket_true_rows_[1]),
      static_cast<unsigned long long>(bucket_calls_[2]),
      static_cast<unsigned long long>(bucket_true_rows_[2]),
      static_cast<unsigned long long>(bucket_calls_[3]),
      static_cast<unsigned long long>(bucket_true_rows_[3]),
      static_cast<unsigned long long>(padded_rows()));
  return std::string(buffer);
}

std::string RknnBackend::describe() const {
  std::string out = description_ + "\n";
  for (size_t slot = 0; slot < contexts_.size(); ++slot) {
    const ContextSet& set = contexts_[slot];
    for (int core = 0; core < kCores; ++core) {
      for (int v = 0; v < kVariants; ++v) {
        const rknn_matmul_io_attr& io = set.io[core][v];
        const uint64_t m = uint64_t(set.shapes[v].M);
        char line[512];
        std::snprintf(
            line, sizeof(line),
            "  shape K=%d N_sub=%d M=%llu variant=%d core=%d create_rc=%d "
            "mask_rc=%d A=%u/%d B=%u/%d C=%u/%d B_dims=%u:%u,%u,%u,%u "
            "expect_B=%llu expect_A=%llu expect_C=%llu\n",
            set.K, set.N_sub, static_cast<unsigned long long>(m), v, core,
            set.create_rc[core], set.mask_rc[core], io.A.size, int(io.A.type),
            io.B.size, int(io.B.type), io.C.size, int(io.C.type), io.B.n_dims,
            io.B.dims[0], io.B.dims[1], io.B.dims[2], io.B.dims[3],
            static_cast<unsigned long long>(uint64_t(set.K) * uint64_t(set.N_sub)),
            static_cast<unsigned long long>(m * uint64_t(set.K)),
            static_cast<unsigned long long>(m * uint64_t(set.N_sub)));
        out += line;
      }
    }
  }
  out += dispatch_summary() + "\n";
  return out;
}

}  // namespace m3

#endif  // HAVE_RKNN
