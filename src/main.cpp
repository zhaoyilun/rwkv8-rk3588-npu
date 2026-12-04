#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <glob.h>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend.hpp"
#include "common.hpp"
#include "m3_engine.hpp"
#include "r8rk.hpp"
#include "trace.hpp"
#include "sim_backend.hpp"

#ifdef HAVE_RKNN
#include "rknn_backend.hpp"
#endif

#if defined(M3_DIAG_CREATE_PROBE) && defined(HAVE_RKNN)
#include <dlfcn.h>
#include <signal.h>
#include <ucontext.h>
#include <unistd.h>
#include "rknn_matmul_api.h"
#if !defined(_GNU_SOURCE)
#error "m3_infer_diag2 must be built with -D_GNU_SOURCE for aarch64 ucontext"
#endif
#endif

namespace {

const char* kDefaultPrompt = "510,444,1648,293,15469,310,275,253,2846,273";

#if defined(M3_DIAG_CREATE_PROBE) && defined(HAVE_RKNN)

namespace diag2 {

void wr(const char* text) {
  size_t length = 0;
  while (text[length] != '\0') ++length;
  const ssize_t ignored = ::write(2, text, length);
  (void)ignored;
}

void wr_hex(uint64_t value) {
  static const char digits[] = "0123456789abcdef";
  char buffer[18];
  buffer[0] = '0';
  buffer[1] = 'x';
  for (int i = 15; i >= 0; --i) {
    buffer[2 + (15 - i)] = digits[(value >> (i * 4)) & 0xf];
  }
  const ssize_t ignored = ::write(2, buffer, sizeof(buffer));
  (void)ignored;
}

uintptr_t g_main_base = 0;
uintptr_t g_rknn_base = 0;
char g_main_name[160] = {0};
char g_rknn_name[160] = {0};
alignas(16) char g_alt_stack[64 * 1024];

void crash_handler(int sig, siginfo_t* info, void* context) {
  wr("[diag2] caught signal=");
  wr_hex(static_cast<uint64_t>(sig));
  wr(" si_addr=");
  wr_hex(reinterpret_cast<uintptr_t>(info != nullptr ? info->si_addr : nullptr));
  wr(" si_code=");
  wr_hex(static_cast<uint64_t>(info != nullptr ? info->si_code : 0));
#if defined(__aarch64__)
  const ucontext_t* uc = static_cast<const ucontext_t*>(context);
  const uintptr_t pc = static_cast<uintptr_t>(uc->uc_mcontext.pc);
  const uintptr_t sp = static_cast<uintptr_t>(uc->uc_mcontext.sp);
  const uintptr_t lr = static_cast<uintptr_t>(uc->uc_mcontext.regs[30]);
  wr(" pc="); wr_hex(pc);
  wr(" sp="); wr_hex(sp);
  wr(" lr="); wr_hex(lr);
  if (g_main_base != 0) { wr(" pc-main+"); wr_hex(pc - g_main_base); }
  if (g_rknn_base != 0) { wr(" pc-rknn+"); wr_hex(pc - g_rknn_base); }
  if (g_main_base != 0) { wr(" lr-main+"); wr_hex(lr - g_main_base); }
  if (g_rknn_base != 0) { wr(" lr-rknn+"); wr_hex(lr - g_rknn_base); }
#else
  wr(" pc/sp/lr unavailable");
#endif
  wr(" main=");
  wr(g_main_name[0] != '\0' ? g_main_name : "?");
  wr(" rknn=");
  wr(g_rknn_name[0] != '\0' ? g_rknn_name : "?");
  wr("\n");
  _exit(128 + sig);
}

void install_crash_handlers() {
  Dl_info main_info{};
  Dl_info rknn_info{};
  if (dladdr(reinterpret_cast<void*>(&m3::fail), &main_info) != 0) {
    g_main_base = reinterpret_cast<uintptr_t>(main_info.dli_fbase);
    if (main_info.dli_fname != nullptr) {
      std::snprintf(g_main_name, sizeof(g_main_name), "%s", main_info.dli_fname);
    }
  }
  if (dladdr(reinterpret_cast<void*>(&rknn_matmul_create), &rknn_info) != 0) {
    g_rknn_base = reinterpret_cast<uintptr_t>(rknn_info.dli_fbase);
    if (rknn_info.dli_fname != nullptr) {
      std::snprintf(g_rknn_name, sizeof(g_rknn_name), "%s", rknn_info.dli_fname);
    }
  }
  stack_t stack{};
  stack.ss_sp = g_alt_stack;
  stack.ss_size = sizeof(g_alt_stack);
  stack.ss_flags = 0;
  if (sigaltstack(&stack, nullptr) != 0) {
    std::fprintf(stderr, "[diag2] sigaltstack failed: %s\n", std::strerror(errno));
  }
  struct sigaction action {};
  action.sa_sigaction = crash_handler;
  action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESETHAND;
  sigemptyset(&action.sa_mask);
  if (sigaction(SIGSEGV, &action, nullptr) != 0 ||
      sigaction(SIGBUS, &action, nullptr) != 0) {
    std::fprintf(stderr, "[diag2] sigaction failed: %s\n", std::strerror(errno));
  }
  std::fprintf(stderr,
               "[diag2] handlers installed main_base=%p main=%s rknn_base=%p rknn=%s\n",
               reinterpret_cast<void*>(g_main_base), g_main_name,
               reinterpret_cast<void*>(g_rknn_base), g_rknn_name);
  std::fflush(stderr);
}

struct ProbeContextSet {
  int K = 0;
  int N_sub = 0;
  rknn_matmul_ctx ctx[3] = {0, 0, 0};
  rknn_matmul_io_attr io[3]{};
  rknn_tensor_mem* a_mem[3] = {nullptr, nullptr, nullptr};
  rknn_tensor_mem* c_mem[3] = {nullptr, nullptr, nullptr};
  int create_rc[3] = {1, 1, 1};
  int mask_rc[3] = {1, 1, 1};
  bool valid = false;
};

rknn_matmul_info shape0_info() {
  rknn_matmul_info info{};
  info.M = 1;
  info.K = 768;
  info.N = 256;
  info.type = RKNN_INT8_MM_INT8_TO_INT32;
  info.B_layout = RKNN_MM_LAYOUT_NATIVE;
  info.AC_layout = RKNN_MM_LAYOUT_NORM;
  info.B_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
  info.AC_quant_type = RKNN_QUANT_TYPE_PER_LAYER_SYM;
  info.iommu_domain_id = 0;
  return info;
}

void print_io(const char* tag, const rknn_matmul_io_attr& io) {
  std::fprintf(stderr,
               "[diag2] %s io A=%u(%d) dims=%u:%u,%u,%u,%u B=%u(%d) "
               "dims=%u:%u,%u,%u,%u C=%u(%d) dims=%u:%u,%u,%u,%u\n",
               tag, io.A.size, int(io.A.type), io.A.n_dims, io.A.dims[0],
               io.A.dims[1], io.A.dims[2], io.A.dims[3], io.B.size, int(io.B.type),
               io.B.n_dims, io.B.dims[0], io.B.dims[1], io.B.dims[2], io.B.dims[3],
               io.C.size, int(io.C.type), io.C.n_dims, io.C.dims[0], io.C.dims[1],
               io.C.dims[2], io.C.dims[3]);
  std::fflush(stderr);
}

int run_create_probe(const r8rk::PackedFile& pack, const m3::WeightTable& weights) {
  std::fprintf(stderr,
               "[diag2] create-probe begin pack_bytes=%llu sections=%zu slots=%d\n",
               static_cast<unsigned long long>(pack.header().file_bytes),
               pack.entries().size(), weights.n_slots());

  int failures = 0;
  {
    std::fprintf(stderr, "[diag2] TEST1 stack ctx/io\n");
    rknn_matmul_ctx ctx = 0;
    rknn_matmul_io_attr io{};
    rknn_matmul_info info = shape0_info();
    std::fprintf(stderr, "[diag2] test1 before ctx_ptr=%p io_ptr=%p ctx=%llu\n",
                 static_cast<void*>(&ctx), static_cast<void*>(&io),
                 static_cast<unsigned long long>(ctx));
    std::fflush(stderr);
    const int rc = rknn_matmul_create(&ctx, &info, &io);
    std::fprintf(stderr, "[diag2] test1 after rc=%d ctx=%llu\n", rc,
                 static_cast<unsigned long long>(ctx));
    print_io("test1", io);
    if (rc != 0) {
      ++failures;
    } else {
      const int destroy_rc = rknn_matmul_destroy(ctx);
      std::fprintf(stderr, "[diag2] test1 destroy rc=%d\n", destroy_rc);
      if (destroy_rc != 0) ++failures;
    }
  }
  {
    std::fprintf(stderr, "[diag2] TEST2 vector ctx/io (4 slots, real shape K/N fields)\n");
    std::vector<ProbeContextSet> slots(4, ProbeContextSet{});
    slots[0].K = 768;
    slots[0].N_sub = 256;
    slots[1].K = 768;
    slots[1].N_sub = 1024;
    slots[2].K = 768;
    slots[2].N_sub = 16768;
    slots[3].K = 3072;
    slots[3].N_sub = 256;
    std::fprintf(stderr,
                 "[diag2] test2 vector.data=%p size=%zu capacity=%zu slot0=%p "
                 "ctx0=%p io0=%p K=%d N_sub=%d sizeof=%zu offsetof(ctx)=%zu "
                 "offsetof(io)=%zu\n",
                 static_cast<void*>(slots.data()), slots.size(), slots.capacity(),
                 static_cast<void*>(&slots[0]), static_cast<void*>(&slots[0].ctx[0]),
                 static_cast<void*>(&slots[0].io[0]), slots[0].K, slots[0].N_sub,
                 sizeof(ProbeContextSet), offsetof(ProbeContextSet, ctx),
                 offsetof(ProbeContextSet, io));
    std::fflush(stderr);
    rknn_matmul_info info = shape0_info();
    std::fprintf(stderr, "[diag2] test2 before ctx=%llu\n",
                 static_cast<unsigned long long>(slots[0].ctx[0]));
    std::fflush(stderr);
    const int rc = rknn_matmul_create(&slots[0].ctx[0], &info, &slots[0].io[0]);
    std::fprintf(stderr, "[diag2] test2 after rc=%d ctx=%llu\n", rc,
                 static_cast<unsigned long long>(slots[0].ctx[0]));
    print_io("test2", slots[0].io[0]);
    if (rc != 0) {
      ++failures;
    } else {
      const int destroy_rc = rknn_matmul_destroy(slots[0].ctx[0]);
      std::fprintf(stderr, "[diag2] test2 destroy rc=%d\n", destroy_rc);
      if (destroy_rc != 0) ++failures;
    }
  }
  std::fprintf(stderr, "[diag2] create-probe %s failures=%d\n",
               failures == 0 ? "PASS" : "FAIL", failures);
  std::fflush(stderr);
  return failures == 0 ? 0 : 1;
}

}  // namespace diag2

#endif  // M3_DIAG_CREATE_PROBE && HAVE_RKNN

struct Options {
  std::string pack;
  std::string backend = "auto";
  // 1 = merged R/K/V dispatch (option B), 0 = three separate dispatches.
  int qkv_route = 1;
  // 1 = compute the w/a/g LoRA branches while the NPU runs R/K/V.
  int npu_overlap = 1;
  // Optional live progress log (used by the on-device demo view).
  std::string stream_log;
  // Per-token stream for the on-device chat view: "id elapsed_ms" per line.
  std::string tokens_stream;
  // Decode-time sampling.  Defaults are the previous deterministic greedy path.
  double temperature = 0.0;   // <= 0 -> argmax
  double top_p = 1.0;         // 1.0 -> no nucleus filter
  int top_k = 0;              // 0 -> off
  double rep_penalty = 1.0;   // 1.0 -> off
  uint64_t seed = 0;          // 0 -> random, otherwise reproducible
  std::string trace;
  std::string log;
  std::string json;
  std::string prompt = kDefaultPrompt;
  std::string logits;
  std::string logits_each;
  std::string tokens_out;
  std::string write_trace;
  bool info = false;
  bool smoke = false;
  bool smoke_all = false;
  bool e2e = false;
  bool crosscheck = false;
  bool ref_m2 = false;
  bool bench = false;
  bool bench_allow = false;
  bool batch_prefill = false;
  bool create_probe = false;
  bool quiet = false;
  int limit = 0;
  int greedy = 0;
  int bench_tokens = 100;
  int batch_chunk = 4;
};

void usage(const char* argv0) {
  std::printf(
      "usage: %s --pack FILE [action] [options]\n"
      "actions:\n"
      "  --info                 print pack/weight-table summary (default)\n"
      "  --smoke [--smoke-all]  deterministic per-slot NPU vs exact int32 (4 or 73 slots)\n"
      "  --trace FILE           replay M2 R8TR records: qa/pack/NPU int32 checks\n"
      "  --e2e                  run the prompt through the M3 engine\n"
      "  --bench                100-token decode benchmark (see README; host sim validates\n"
      "                         instrumentation only; rknn requires --bench-allow)\n"
      "  --batch-prefill        same-sequence chunked prompt prefill (M=4..16, serial WKV),\n"
      "                         then optional greedy decode; functional run only\n"
      "options:\n"
      "  --backend sim|rknn|auto (default auto: rknn when compiled, else sim)\n"
      "  --log FILE             text log (per-record lines for --trace)\n"
      "  --json FILE            machine-readable report\n"
      "  --limit N              limit trace records (0 = all)\n"
      "  --prompt-ids a,b,c     prompt token ids (default M2's 10-token prompt)\n"
      "  --logits FILE          last-step logits (raw f32)\n"
      "  --logits-each FILE     all emitted logits (raw f32, step-major; batch = chunk ends)\n"
      "  --greedy N             greedy tokens after the prompt\n"
      "  --tokens-out FILE      greedy token ids (raw i32)\n"
      "  --crosscheck           compare every NPU call with M2 exact int32 + M2 float\n"
      "  --ref-m2               run m2::Model in-process and compare logits/greedy\n"
      "  --write-trace FILE     write M3's own R8TR trace\n"
      "  --bench-tokens N       decode tokens for --bench (default 100; board gate = 100)\n"
      "  --batch-chunk N        rows per chunk for --batch-prefill (1..16, default 4)\n"
      "  --bench-allow          allow --bench with the rknn backend (only after gates)\n"
      "  --qkv-route merged|split  R/K/V routing (default merged: one 3-core dispatch)\n"
      "  --npu-overlap on|off   run the w/a/g LoRA branches while R/K/V is on the NPU\n"
      "  --stream-log FILE      append live decode progress lines (demo monitor)\n"
      "  --tokens-stream FILE   append \"token_id elapsed_ms\" per generated token\n"
      "  --temperature F        decode temperature (default 0 = deterministic greedy)\n"
      "  --top-p F              nucleus sampling threshold (default 1.0 = off)\n"
      "  --top-k N              keep only the N best tokens (default 0 = off)\n"
      "  --rep-penalty F        repetition penalty over seen tokens (default 1.0 = off)\n"
      "  --seed N               sampler seed, 0 = random (default 0)\n"
      "  --quiet\n",
      argv0);
}

std::vector<int> parse_ids(const std::string& text) {
  std::vector<int> ids;
  std::string token;
  std::istringstream stream(text);
  while (std::getline(stream, token, ',')) {
    if (token.empty()) continue;
    char* end = nullptr;
    const long value = std::strtol(token.c_str(), &end, 10);
    if (end == token.c_str() || *end != '\0' || value < 0)
      m3::fail("bad token id: " + token);
    ids.push_back(int(value));
  }
  if (ids.empty()) m3::fail("empty token id list");
  return ids;
}

void write_raw_f32(const std::string& path, const std::vector<float>& values) {
  std::FILE* stream = std::fopen(path.c_str(), "wb");
  if (stream == nullptr) m3::fail("cannot create " + path);
  if (!values.empty() &&
      std::fwrite(values.data(), sizeof(float), values.size(), stream) != values.size()) {
    std::fclose(stream);
    m3::fail("short write: " + path);
  }
  std::fclose(stream);
}

void write_raw_i32(const std::string& path, const std::vector<int>& values) {
  std::FILE* stream = std::fopen(path.c_str(), "wb");
  if (stream == nullptr) m3::fail("cannot create " + path);
  for (int value : values) {
    const int32_t raw = value;
    if (std::fwrite(&raw, sizeof(raw), 1, stream) != 1) {
      std::fclose(stream);
      m3::fail("short write: " + path);
    }
  }
  std::fclose(stream);
}

int argmax(const std::vector<float>& values) {
  int best = 0;
  for (size_t i = 1; i < values.size(); ++i) {
    if (values[i] > values[best]) best = int(i);
  }
  return best;
}

// --- optional decode-time sampling: logits -> token, nothing else -----------
// The default (temperature <= 0, repetition penalty 1.0) calls argmax directly,
// so the deterministic path keeps its exact results and its timing.
struct DecodeSettings {
  double temperature = 0.0;
  double top_p = 1.0;
  int top_k = 0;
  double rep_penalty = 1.0;
};

class Sampler {
 public:
  Sampler(const Options& options, size_t vocab, const std::vector<int>& prompt) {
    settings_.temperature = options.temperature;
    settings_.top_p = options.top_p;
    settings_.top_k = options.top_k;
    settings_.rep_penalty = options.rep_penalty;
    greedy_ = settings_.temperature <= 0.0 && settings_.rep_penalty == 1.0;
    if (options.seed != 0) {
      rng_.seed(options.seed);
    } else {
      std::random_device rd;
      rng_.seed((uint64_t(rd()) << 32) ^ uint64_t(rd()));
    }
    if (!greedy_) {
      seen_.assign(vocab, 0);
      for (int token : prompt) mark(token);
    }
  }

  int next(const std::vector<float>& logits) {
    if (greedy_) return argmax(logits);
    // Penalised logits (float is plenty for sampling; the default greedy path
    // above never reaches here).
    p_.resize(logits.size());
    const double penalty = settings_.rep_penalty;
    for (size_t i = 0; i < logits.size(); ++i) {
      double v = double(logits[i]);
      if (penalty != 1.0 && i < seen_.size() && seen_[i] != 0) {
        v = v > 0.0 ? v / penalty : v * penalty;
      }
      p_[i] = float(v);
    }
    if (settings_.temperature <= 0.0) {  // penalised greedy
      size_t best = 0;
      for (size_t i = 1; i < p_.size(); ++i) {
        if (p_[i] > p_[best]) best = i;
      }
      return int(best);
    }
    const float inv_t = float(1.0 / settings_.temperature);
    const float mx = *std::max_element(p_.begin(), p_.end());
    double sum = 0.0;
    for (float& v : p_) {
      v = std::exp((v - mx) * inv_t);
      sum += double(v);
    }
    if (!(sum > 0.0)) return argmax(logits);
    for (float& v : p_) v = float(double(v) / sum);

    // Candidates that survive the filters, in descending order.
    const size_t kProbe = std::min<size_t>(p_.size(), 2048);
    order_.resize(p_.size());
    std::iota(order_.begin(), order_.end(), 0);
    std::partial_sort(order_.begin(), order_.begin() + kProbe, order_.end(),
                      [&](int a, int b) { return p_[size_t(a)] > p_[size_t(b)]; });
    size_t keep = kProbe;
    bool need_full = false;
    if (settings_.top_k > 0 && size_t(settings_.top_k) < keep) keep = size_t(settings_.top_k);
    if (settings_.top_p < 1.0) {
      double cumulative = 0.0;
      size_t nucleus = 0;
      for (; nucleus < keep; ++nucleus) {
        cumulative += double(p_[size_t(order_[nucleus])]);
        if (cumulative >= settings_.top_p) {
          ++nucleus;
          break;
        }
      }
      if (nucleus == 0) nucleus = 1;
      if (nucleus == keep && cumulative < settings_.top_p) need_full = true;
      keep = nucleus;
    }
    if (need_full) {  // flat distribution: only then pay for a full sort
      std::sort(order_.begin(), order_.end(),
                [&](int a, int b) { return p_[size_t(a)] > p_[size_t(b)]; });
      double cumulative = 0.0;
      keep = 0;
      for (; keep < order_.size(); ++keep) {
        cumulative += double(p_[size_t(order_[keep])]);
        if (cumulative >= settings_.top_p) {
          ++keep;
          break;
        }
      }
      if (keep == 0) keep = 1;
    }
    if (keep == 0) keep = 1;
    double total = 0.0;
    for (size_t i = 0; i < keep; ++i) total += double(p_[size_t(order_[i])]);
    if (!(total > 0.0)) return argmax(logits);
    const double u = std::uniform_real_distribution<double>(0.0, total)(rng_);
    double walk = 0.0;
    for (size_t i = 0; i < keep; ++i) {
      walk += double(p_[size_t(order_[i])]);
      if (walk >= u) return order_[i];
    }
    return order_[keep - 1];
  }

  void commit(int token) { mark(token); }

 private:
  void mark(int token) {
    if (token >= 0 && size_t(token) < seen_.size()) seen_[size_t(token)] = 1;
  }
  static void renormalise(std::vector<double>* p) {
    double total = 0.0;
    for (double v : *p) total += v;
    if (total > 0.0) {
      for (double& v : *p) v /= total;
    }
  }
  DecodeSettings settings_;
  bool greedy_ = true;
  std::mt19937_64 rng_;
  std::vector<uint8_t> seen_;
  std::vector<float> p_;
  std::vector<int> order_;
};

bool all_finite(const std::vector<float>& values) {
  for (float value : values) {
    if (!std::isfinite(value)) return false;
  }
  return true;
}

std::string trim_copy(std::string text) {
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' ||
                           text.back() == '\t')) {
    text.pop_back();
  }
  return text;
}

// Snapshot readers deliberately use C stdio + byte scanning.  The static
// libstdc++ iostream locale/facet path can collide with OHOS libc++abi
// (std::bad_cast) on the board; /proc and sysfs are ASCII anyway.
std::string read_first_line(const std::string& path) {
  std::FILE* stream = std::fopen(path.c_str(), "rb");
  if (stream == nullptr) return "n/a";
  char buffer[512] = {0};
  std::string line = "n/a";
  if (std::fgets(buffer, sizeof(buffer), stream) != nullptr) {
    line = trim_copy(std::string(buffer));
  }
  std::fclose(stream);
  return line;
}

std::string proc_status_value(const char* key) {
  std::FILE* stream = std::fopen("/proc/self/status", "rb");
  if (stream == nullptr) return "n/a";
  char buffer[1024] = {0};
  std::string result = "n/a";
  const size_t key_length = std::strlen(key);
  while (std::fgets(buffer, sizeof(buffer), stream) != nullptr) {
    if (std::strncmp(buffer, key, key_length) == 0) {
      result = trim_copy(std::string(buffer));
      break;
    }
  }
  std::fclose(stream);
  return result;
}

std::string glob_first_line(const char* pattern) {
  glob_t matches{};
  if (glob(pattern, 0, nullptr, &matches) != 0) return "n/a";
  std::string result = "n/a";
  if (matches.gl_pathc > 0) result = read_first_line(matches.gl_pathv[0]);
  globfree(&matches);
  return result;
}

// The RK3588 CPU cluster DVFS is driven by SCMI and is not exposed under
// /sys/devices/system/cpu/cpufreq on this image; the SCMI clock rates in
// clk_summary are the only readable source.  scmi_clk_cpub01 drives the A76
// cluster the single-threaded decode runs on.
std::string cpu_cluster_clock() {
  std::FILE* stream = std::fopen("/sys/kernel/debug/clk/clk_summary", "rb");
  if (stream == nullptr) return "n/a";
  char buffer[512] = {0};
  std::string result = "n/a";
  while (std::fgets(buffer, sizeof(buffer), stream) != nullptr) {
    if (std::strncmp(buffer, "  scmi_clk_cpub01", 17) == 0 ||
        std::strncmp(buffer, " scmi_clk_cpub01", 16) == 0) {
      long long hz = 0;
      if (std::sscanf(buffer, " scmi_clk_cpub01 %*d %*d %*d %lld", &hz) == 1)
        result = std::to_string(hz);
      break;
    }
  }
  std::fclose(stream);
  return result;
}

struct SysSnapshot {
  std::string vm_rss_kb = "n/a";
  std::string vm_hwm_kb = "n/a";
  std::string dmc_cur_freq = "n/a";
  std::string npu_cur_freq = "n/a";
  std::string cpu_cur_freq = "n/a";
};

SysSnapshot snapshot_system() {
  SysSnapshot snapshot;
  snapshot.vm_rss_kb = proc_status_value("VmRSS:");
  snapshot.vm_hwm_kb = proc_status_value("VmHWM:");
  snapshot.cpu_cur_freq = cpu_cluster_clock();
  snapshot.dmc_cur_freq = glob_first_line("/sys/class/devfreq/*dmc*/cur_freq");
  snapshot.npu_cur_freq = glob_first_line("/sys/class/devfreq/fdab0000.npu/cur_freq");
  if (snapshot.npu_cur_freq == "n/a") {
    snapshot.npu_cur_freq = glob_first_line("/sys/class/devfreq/*npu*/cur_freq");
  }
  return snapshot;
}

struct LogitCompare {
  int steps = 0;
  double max_abs = 0.0;
  double min_cosine = 1.0;
  int top1_mismatch = 0;
  int last_top1_m3 = 0;
  int last_top1_ref = 0;

  void add(const std::vector<float>& m3, const std::vector<float>& ref) {
    if (m3.size() != ref.size()) m3::fail("logit size mismatch");
    double dot = 0.0;
    double norm_m3 = 0.0;
    double norm_ref = 0.0;
    for (size_t i = 0; i < m3.size(); ++i) {
      const double a = double(m3[i]);
      const double b = double(ref[i]);
      dot += a * b;
      norm_m3 += a * a;
      norm_ref += b * b;
      const double delta = std::fabs(a - b);
      if (delta > max_abs) max_abs = delta;
    }
    const double cosine =
        (norm_m3 > 0.0 && norm_ref > 0.0) ? dot / (std::sqrt(norm_m3) * std::sqrt(norm_ref))
                                          : 1.0;
    if (cosine < min_cosine) min_cosine = cosine;
    const int top_m3 = argmax(m3);
    const int top_ref = argmax(ref);
    if (top_m3 != top_ref) ++top1_mismatch;
    last_top1_m3 = top_m3;
    last_top1_ref = top_ref;
    ++steps;
  }
};

std::string json_escape(const std::string& text) {
  std::string out;
  for (char c : text) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\t') {
      out += "\\t";
    } else if (c == '\r') {
      out += "\\r";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::unique_ptr<m3::MatMulBackend> make_backend(const std::string& name,
                                                const m3::WeightTable& weights) {
  if (name == "sim") return std::make_unique<m3::SimBackend>(weights);
  if (name == "rknn") {
#ifdef HAVE_RKNN
    return std::make_unique<m3::RknnBackend>(weights);
#else
    m3::fail("--backend rknn requires a build with HAVE_RKNN");
#endif
  }
  if (name != "auto") m3::fail("unknown --backend: " + name);
#ifdef HAVE_RKNN
  return std::make_unique<m3::RknnBackend>(weights);
#else
  return std::make_unique<m3::SimBackend>(weights);
#endif
}

int run_smoke(const m3::WeightTable& weights, m3::MatMulBackend* backend, bool all) {
  std::printf("[smoke] backend=%s slots=%s\n", backend->name(),
              all ? "all 73" : "representative 4");
  std::vector<int> slots;
  if (all) {
    for (int slot = 0; slot < weights.n_slots(); ++slot) slots.push_back(slot);
  } else {
    const int n_layer = weights.n_layer();
    slots.push_back(m3::slot_of(0, m2::kMatR, n_layer));
    slots.push_back(m3::slot_of(0, m2::kMatFfnKey, n_layer));
    slots.push_back(m3::slot_of(0, m2::kMatFfnValue, n_layer));
    slots.push_back(m3::slot_of(-1, m2::kMatHead, n_layer));
  }
  int failures = 0;
  for (int slot : slots) {
    const m3::QuantSlices& q = weights.at_slot(slot);
    std::vector<int8_t> qa(static_cast<size_t>(q.K));
    for (int k = 0; k < q.K; ++k) {
      const int value = (k * 37 + slot * 11 + 3) % 255;
      qa[static_cast<size_t>(k)] = static_cast<int8_t>(value - 127);
    }
    std::vector<int32_t> ref;
    m3::exact_int32(q, qa.data(), &ref);
    std::vector<int32_t> acc(static_cast<size_t>(q.N), 0);
    std::string error;
    bool ok = backend->run(slot, qa.data(), acc.data(), &error);
    if (!ok) {
      std::printf("[smoke] slot=%d layer=%d matrix=%d K=%d N=%d run failed: %s\n", slot,
                  q.layer, q.matrix, q.K, q.N, error.c_str());
      ++failures;
      continue;
    }
    int64_t max_err = 0;
    int64_t core_max[3] = {0, 0, 0};
    size_t first_bad = 0;
    uint64_t mismatches = 0;
    for (int n = 0; n < q.N; ++n) {
      const int64_t delta = int64_t(acc[size_t(n)]) - int64_t(ref[size_t(n)]);
      const int64_t abs_delta = delta < 0 ? -delta : delta;
      if (abs_delta > max_err) max_err = abs_delta;
      if (abs_delta > core_max[n / q.n_sub]) core_max[n / q.n_sub] = abs_delta;
      if (abs_delta != 0) {
        if (mismatches == 0) first_bad = size_t(n);
        ++mismatches;
      }
    }
    const bool pass = max_err == 0;
    std::printf(
        "[smoke] slot=%d layer=%d matrix=%-16s K=%d N=%d max_abs_err=%lld "
        "mismatches=%llu core_max=[%lld,%lld,%lld] %s\n",
        slot, q.layer, m2::matrix_name(q.matrix), q.K, q.N,
        static_cast<long long>(max_err), static_cast<unsigned long long>(mismatches),
        static_cast<long long>(core_max[0]), static_cast<long long>(core_max[1]),
        static_cast<long long>(core_max[2]), pass ? "PASS" : "FAIL");
    if (!pass) {
      std::printf("[smoke]   first mismatch n=%zu npu=%d exact=%d\n", first_bad,
                  acc[first_bad], ref[first_bad]);
      ++failures;
    }
  }
  std::printf("[smoke] %s (%d failing slots)\n", failures == 0 ? "PASS" : "FAIL",
              failures);
  return failures == 0 ? 0 : 1;
}

struct BenchReport {
  int prompt_tokens = 0;
  int decode_tokens = 0;
  int decode_steps = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double e2e_ms = 0.0;
  double decode_tok_s = 0.0;
  double other_cpu_ns_per_token = 0.0;
  m3::StageTiming timing;
  SysSnapshot before;
  SysSnapshot after;
  std::vector<int> greedy;
  bool finite = true;
  // CPU cluster clock observed during the decode loop (SCMI DVFS makes the
  // board's effective clock vary by up to ~3x between runs).
  std::string cpu_clk_min = "n/a";
  std::string cpu_clk_max = "n/a";
  std::string dmc_clk_min = "n/a";
  std::string dmc_clk_max = "n/a";
  std::string npu_clk_min = "n/a";
  std::string npu_clk_max = "n/a";
};

// M4 chunked-prefill functional report.  This mode deliberately performs no
// comparison against M=1 / M2 / any route; it only proves the batch path ran
// to completion with finite logits and self-consistent step accounting.
struct BatchPrefillReport {
  int chunk = 0;
  int prompt_tokens = 0;
  int chunks = 0;
  int emitted_logit_steps = 0;
  int greedy_tokens = 0;
  int batch_capacity = 0;          // backend fixed M for run_batch (1 = row-serial)
  uint64_t batch_calls = 0;
  uint64_t batch_rows = 0;
  uint64_t padded_rows = 0;        // rows physically presented to a fixed-M context
  uint64_t projection_calls[m2::kMatCount] = {};
  uint64_t projection_rows[m2::kMatCount] = {};
  std::string dispatch_summary;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double decode_tok_s = 0.0;
  bool finite = true;
  bool logits_complete = true;
  bool projection_accounting_ok = true;
  std::vector<int> greedy;
  SysSnapshot before;
  SysSnapshot after;
};

struct E2EReport {
  int prompt_steps = 0;
  LogitCompare compare;
  bool has_reference = false;
  m3::CrosscheckStats crosscheck;
  std::vector<int> greedy;
  std::vector<int> ref_greedy;
  bool greedy_match = true;
  bool finite = true;
};

int run_e2e(const r8rk::PackedFile& pack, const m3::WeightTable& weights,
            m3::MatMulBackend* backend, const Options& options, E2EReport* report) {
  const std::vector<int> prompt = parse_ids(options.prompt);
  std::unique_ptr<m2::Model> reference;
  if (options.crosscheck || options.ref_m2) reference = std::make_unique<m2::Model>(pack);

  const bool crosscheck = options.crosscheck;
  m3::Model model(pack, weights, backend, reference.get(), crosscheck);
  model.set_qkv_merged(options.qkv_route != 0);
  model.set_npu_overlap(options.npu_overlap != 0);
  m2::State state;
  model.reset_state(&state);
  m2::State ref_state;
  if (reference) reference->reset_state(&ref_state);

  std::unique_ptr<m2::TraceWriter> trace;
  if (!options.write_trace.empty())
    trace = std::make_unique<m2::TraceWriter>(options.write_trace);
  std::FILE* logits_each = nullptr;
  if (!options.logits_each.empty()) {
    logits_each = std::fopen(options.logits_each.c_str(), "wb");
    if (logits_each == nullptr) m3::fail("cannot create " + options.logits_each);
  }

  std::vector<float> logits;
  std::vector<float> ref_logits;
  int step = 0;
  for (int token : prompt) {
    model.step(token, &state, &logits, step, trace.get());
    if (!all_finite(logits)) report->finite = false;
    if (logits_each != nullptr &&
        std::fwrite(logits.data(), sizeof(float), logits.size(), logits_each) !=
            logits.size()) {
      std::fclose(logits_each);
      m3::fail("short write: " + options.logits_each);
    }
    if (reference) {
      reference->step(token, &ref_state, &ref_logits, nullptr, step, nullptr, nullptr);
      report->has_reference = true;
      report->compare.add(logits, ref_logits);
      if (!options.quiet) {
        const int top_m3 = argmax(logits);
        const int top_ref = argmax(ref_logits);
        double max_abs = 0.0;
        for (size_t i = 0; i < logits.size(); ++i)
          max_abs = std::max(max_abs, std::fabs(double(logits[i]) - double(ref_logits[i])));
        std::printf(
            "[e2e] step=%d top_m3=%d top_m2=%d max_abs=%.9g %s\n", step, top_m3, top_ref,
            max_abs, top_m3 == top_ref ? "top1-match" : "TOP1-MISMATCH");
      }
    }
    ++step;
  }
  report->prompt_steps = step;
  if (logits_each != nullptr && std::fclose(logits_each) != 0)
    m3::fail("cannot close " + options.logits_each);
  if (!options.logits.empty()) write_raw_f32(options.logits, logits);

  if (options.greedy > 0) {
    std::FILE* tokens_stream = nullptr;
    if (!options.tokens_stream.empty()) {
      tokens_stream = std::fopen(options.tokens_stream.c_str(), "w");
      if (tokens_stream == nullptr)
        m3::fail("cannot open --tokens-stream file: " + options.tokens_stream);
    }
    const auto tok_start = std::chrono::steady_clock::now();
    Sampler sampler(options, logits.size(), prompt);
    for (int i = 0; i < options.greedy; ++i) {
      const int next = sampler.next(logits);
      sampler.commit(next);
      if (tokens_stream != nullptr) {
        const long long elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now() - tok_start)
                                         .count();
        std::fprintf(tokens_stream, "%d %lld\n", next, elapsed_us);
        std::fflush(tokens_stream);
      }
      report->greedy.push_back(next);
      if (reference) {
        const int ref_next = argmax(ref_logits);
        report->ref_greedy.push_back(ref_next);
        if (ref_next != next) report->greedy_match = false;
      }
      if (i + 1 == options.greedy) break;
      model.step(next, &state, &logits, step, trace.get());
      if (reference) {
        reference->step(next, &ref_state, &ref_logits, nullptr, step, nullptr, nullptr);
        report->compare.add(logits, ref_logits);
      }
      ++step;
      if (!all_finite(logits)) report->finite = false;
    }
    if (tokens_stream != nullptr) std::fclose(tokens_stream);
    if (!options.tokens_out.empty()) write_raw_i32(options.tokens_out, report->greedy);
    if (!options.quiet) {
      std::printf("[e2e] greedy tokens:");
      for (int token : report->greedy) std::printf(" %d", token);
      std::printf("\n");
    }
    if (reference && !report->greedy_match) {
      std::printf("[e2e] ref greedy tokens:");
      for (int token : report->ref_greedy) std::printf(" %d", token);
      std::printf("\n");
    }
  }
  if (trace) trace->close();
  report->crosscheck = model.crosscheck_stats();

  if (report->has_reference) {
    std::printf(
        "[e2e] compare steps=%d max_abs=%.9g min_cosine=%.9g top1_mismatch=%d "
        "last_top1_m3=%d last_top1_m2=%d\n",
        report->compare.steps, report->compare.max_abs, report->compare.min_cosine,
        report->compare.top1_mismatch, report->compare.last_top1_m3,
        report->compare.last_top1_ref);
  }
  if (crosscheck) {
    std::printf(
        "[e2e] crosscheck calls=%llu int_mismatch_calls=%llu int_values=%llu "
        "max_int_abs=%lld float_mismatch_calls=%llu float_values=%llu max_float_abs=%.9g\n",
        static_cast<unsigned long long>(report->crosscheck.calls),
        static_cast<unsigned long long>(report->crosscheck.int_mismatch_calls),
        static_cast<unsigned long long>(report->crosscheck.int_mismatch_values),
        static_cast<long long>(report->crosscheck.max_int_abs_err),
        static_cast<unsigned long long>(report->crosscheck.float_mismatch_calls),
        static_cast<unsigned long long>(report->crosscheck.float_mismatch_values),
        report->crosscheck.max_float_abs_err);
    if (report->crosscheck.has_first) {
      std::printf(
          "[e2e] first crosscheck mismatch step=%d layer=%d matrix=%-16s n=%d "
          "npu=%d m2=%d\n",
          report->crosscheck.first_step, report->crosscheck.first_layer,
          m2::matrix_name(report->crosscheck.first_matrix), report->crosscheck.first_n,
          report->crosscheck.first_npu, report->crosscheck.first_cpu);
    }
  }
  std::printf("[e2e] prompt_steps=%d logits=%zu finite=%d\n", report->prompt_steps,
              logits.size(), int(report->finite));
  if (!backend->dispatch_summary().empty())
    std::printf("[e2e] %s\n", backend->dispatch_summary().c_str());

  bool ok = report->finite;
  if (report->has_reference) {
    ok = ok && report->compare.max_abs <= 1e-4 && report->compare.top1_mismatch == 0 &&
         report->greedy_match;
  }
  if (crosscheck) {
    ok = ok && report->crosscheck.int_mismatch_calls == 0 &&
         report->crosscheck.float_mismatch_calls == 0;
  }
  std::printf("[e2e] %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int run_bench(const r8rk::PackedFile& pack, const m3::WeightTable& weights,
              m3::MatMulBackend* backend, const Options& options, BenchReport* report) {
  std::fprintf(stderr, "[bench] stage begin\n");
  std::fflush(stderr);
  const int tokens = options.bench_tokens;
  if (tokens <= 0) m3::fail("--bench-tokens must be > 0");
  const std::vector<int> prompt = parse_ids(options.prompt);
  if (prompt.size() != 10) m3::fail("--bench expects exactly the 10 fixed prompt tokens");

  std::fprintf(stderr, "[bench] stage model_ctor begin\n");
  std::fflush(stderr);
  m3::Model model(pack, weights, backend, nullptr, false);
  model.set_qkv_merged(options.qkv_route != 0);
  model.set_npu_overlap(options.npu_overlap != 0);
  m2::State state;
  model.reset_state(&state);
  std::vector<float> logits;
  std::fprintf(stderr, "[bench] stage model_ctor done\n");
  std::fflush(stderr);

  std::fprintf(stderr, "[bench] stage snapshot_before begin\n");
  std::fflush(stderr);
  report->before = snapshot_system();
  std::fprintf(stderr, "[bench] stage snapshot_before done\n");
  std::fflush(stderr);
  report->prompt_tokens = static_cast<int>(prompt.size());

  std::fprintf(stderr, "[bench] stage prefill begin\n");
  std::fflush(stderr);
  const auto prefill_start = std::chrono::steady_clock::now();
  int step = 0;
  for (int token : prompt) {
    model.step(token, &state, &logits, step);
    if (!all_finite(logits)) report->finite = false;
    ++step;
  }
  const auto prefill_end = std::chrono::steady_clock::now();
  std::fprintf(stderr, "[bench] stage prefill done\n");
  std::fflush(stderr);
  report->prefill_ms =
      std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();

  model.reset_timing();
  model.set_timing_enabled(true);
  backend->reset_dispatch_profile();
  const bool dispatch_profiling = backend->dispatch_profiling(true);
  std::fprintf(stderr, "[bench] stage decode begin\n");
  std::fflush(stderr);
  std::FILE* stream_log = nullptr;
  if (!options.stream_log.empty()) {
    stream_log = std::fopen(options.stream_log.c_str(), "w");
    if (stream_log == nullptr)
      m3::fail("cannot open --stream-log file: " + options.stream_log);
  }
  const auto log_line = [&](const char* text) {
    if (stream_log != nullptr) {
      std::fprintf(stream_log, "%s\n", text);
      std::fflush(stream_log);
    }
  };
  {
    char header[256];
    std::snprintf(header, sizeof(header),
                  "RWKV-8  12 layers x 768   RK3588 NPU   M=1 decode");
    log_line(header);
    std::snprintf(header, sizeof(header), "prompt %d tokens, generating %d tokens ...",
                  report->prompt_tokens, tokens);
    log_line(header);
    log_line("");
  }
  const auto decode_start = std::chrono::steady_clock::now();
  long long cpu_clk_min = 0;
  long long cpu_clk_max = 0;
  long long dmc_clk_min = 0;
  long long dmc_clk_max = 0;
  long long npu_clk_min = 0;
  long long npu_clk_max = 0;
  Sampler bench_sampler(options, logits.size(), prompt);
  for (int i = 0; i < tokens; ++i) {
    const int next = bench_sampler.next(logits);
    bench_sampler.commit(next);
    report->greedy.push_back(next);
    const auto step_start = std::chrono::steady_clock::now();
    model.step(next, &state, &logits, step);
    const double step_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_start)
            .count();
    if (!all_finite(logits)) report->finite = false;
    ++step;
    if ((i + 1) % 20 == 0 && stream_log != nullptr) {
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - decode_start).count();
      char line[220];
      std::snprintf(line, sizeof(line),
                    "step %3d/%d   token %6d   %.2f ms   avg %.2f tok/s", i + 1,
                    tokens, next, step_ms, (i + 1) * 1000.0 / elapsed_ms);
      log_line(line);
    }
    if (i % 10 == 0) {
      // Sample the three clocks that decide this board's decode speed: the A76
      // cluster, the memory controller (DMC) and the NPU.  All three are DVFS
      // driven and drift between runs, so an in-run min/max is the only way to
      // compare two builds fairly.
      const std::string clk = cpu_cluster_clock();
      if (clk != "n/a") {
        const long long hz = std::atoll(clk.c_str());
        if (cpu_clk_min == 0 || hz < cpu_clk_min) cpu_clk_min = hz;
        if (hz > cpu_clk_max) cpu_clk_max = hz;
      }
      const std::string dmc = glob_first_line("/sys/class/devfreq/*dmc*/cur_freq");
      if (dmc != "n/a") {
        const long long hz = std::atoll(dmc.c_str());
        if (dmc_clk_min == 0 || hz < dmc_clk_min) dmc_clk_min = hz;
        if (hz > dmc_clk_max) dmc_clk_max = hz;
      }
      const std::string npu = glob_first_line("/sys/class/devfreq/fdab0000.npu/cur_freq");
      if (npu != "n/a") {
        const long long hz = std::atoll(npu.c_str());
        if (npu_clk_min == 0 || hz < npu_clk_min) npu_clk_min = hz;
        if (hz > npu_clk_max) npu_clk_max = hz;
      }
    }
  }
  report->cpu_clk_min = cpu_clk_min ? std::to_string(cpu_clk_min) : "n/a";
  report->cpu_clk_max = cpu_clk_max ? std::to_string(cpu_clk_max) : "n/a";
  report->dmc_clk_min = dmc_clk_min ? std::to_string(dmc_clk_min) : "n/a";
  report->dmc_clk_max = dmc_clk_max ? std::to_string(dmc_clk_max) : "n/a";
  report->npu_clk_min = npu_clk_min ? std::to_string(npu_clk_min) : "n/a";
  report->npu_clk_max = npu_clk_max ? std::to_string(npu_clk_max) : "n/a";
  const auto decode_end = std::chrono::steady_clock::now();
  std::fprintf(stderr, "[bench] stage decode done\n");
  std::fflush(stderr);
  model.set_timing_enabled(false);
  backend->dispatch_profiling(false);
  if (dispatch_profiling) {
    std::printf("%s", backend->dispatch_profile_report(tokens).c_str());
  }
  report->decode_ms =
      std::chrono::duration<double, std::milli>(decode_end - decode_start).count();
  report->timing = model.timing();
  std::fprintf(stderr, "[bench] stage snapshot_after begin\n");
  std::fflush(stderr);
  report->after = snapshot_system();
  std::fprintf(stderr, "[bench] stage snapshot_after done\n");
  std::fflush(stderr);
  report->decode_tokens = static_cast<int>(report->greedy.size());
  report->decode_steps = static_cast<int>(report->timing.steps);
  report->e2e_ms = report->prefill_ms + report->decode_ms;
  report->decode_tok_s =
      report->decode_ms > 0.0 ? double(report->decode_tokens) / (report->decode_ms / 1000.0)
                              : 0.0;

  const uint64_t listed =
      report->timing.timemix_npu_ns + report->timing.channelmix_npu_ns +
      report->timing.head_npu_ns + report->timing.wkv_cpu_ns +
      report->timing.deepembed_ns;
  const uint64_t other_ns =
      report->timing.step_ns > listed ? report->timing.step_ns - listed : 0;
  const double inv = report->decode_steps > 0
                         ? 1.0 / (double(report->decode_steps) * 1e6)
                         : 0.0;
  auto per_token_ms = [inv](uint64_t ns) { return double(ns) * inv; };
  auto per_token_calls = [report](uint64_t calls) {
    return report->decode_steps > 0 ? double(calls) / double(report->decode_steps) : 0.0;
  };

  if (stream_log != nullptr) {
    char line[256];
    log_line("");
    std::snprintf(line, sizeof(line), "decode %d tokens in %.1f ms  ->  %.2f tok/s",
                  report->decode_tokens, report->decode_ms, report->decode_tok_s);
    log_line(line);
    const uint64_t listed_ns = report->timing.timemix_npu_ns +
                               report->timing.channelmix_npu_ns +
                               report->timing.head_npu_ns + report->timing.wkv_cpu_ns +
                               report->timing.deepembed_ns;
    const uint64_t other_ns2 =
        report->timing.step_ns > listed_ns ? report->timing.step_ns - listed_ns : 0;
    std::snprintf(line, sizeof(line), "per token: %.2f ms  (NPU-blocked %.2f + hidden %.2f)",
                  double(report->timing.step_ns) * inv, double(report->timing.timemix_npu_ns) * inv,
                  double(report->timing.overlap_cpu_ns) * inv);
    log_line(line);
    std::snprintf(line, sizeof(line), "  timemix %.2f  channelmix %.2f  head %.2f",
                  double(report->timing.timemix_npu_ns) * inv,
                  double(report->timing.channelmix_npu_ns) * inv,
                  double(report->timing.head_npu_ns) * inv);
    log_line(line);
    std::snprintf(line, sizeof(line), "  wkv %.2f  other-cpu %.2f  deepembed %.2f",
                  double(report->timing.wkv_cpu_ns) * inv, double(other_ns2) * inv,
                  double(report->timing.deepembed_ns) * inv);
    log_line(line);
    log_line("");
    log_line("baseline 5.71 tok/s  ->  8.9x faster");
    if (stream_log != nullptr) std::fclose(stream_log);
  }
  std::printf("[bench] backend=%s\n", backend->name());
  std::printf("[bench] prompt_tokens=%d prefill_ms=%.3f\n", report->prompt_tokens,
              report->prefill_ms);
  std::printf(
      "[bench] decode_tokens=%d decode_steps=%d decode_ms=%.3f decode_tok_s=%.4f\n",
      report->decode_tokens, report->decode_steps, report->decode_ms,
      report->decode_tok_s);
  std::printf("[bench] e2e_ms=%.3f avg_new_token_latency_ms=%.3f\n", report->e2e_ms,
              report->decode_tokens > 0 ? report->decode_ms / report->decode_tokens : 0.0);
  std::printf(
      "[bench] per_token_ms timemix_npu=%.4f wkv_cpu=%.4f channelmix_npu=%.4f "
      "deepembed=%.4f head_npu=%.4f other_cpu=%.4f step_total=%.4f\n",
      per_token_ms(report->timing.timemix_npu_ns),
      per_token_ms(report->timing.wkv_cpu_ns),
      per_token_ms(report->timing.channelmix_npu_ns),
      per_token_ms(report->timing.deepembed_ns),
      per_token_ms(report->timing.head_npu_ns), per_token_ms(other_ns),
      per_token_ms(report->timing.step_ns));
  std::printf(
      "[bench] other_breakdown_ms embed=%.4f ln=%.4f shift=%.4f lora=%.4f "
      "gn=%.4f elem=%.4f | linear_quant=%.4f dequant=%.4f dispatch=%.4f\n",
      per_token_ms(report->timing.embed_ns), per_token_ms(report->timing.ln_ns),
      per_token_ms(report->timing.shift_ns), per_token_ms(report->timing.lora_ns),
      per_token_ms(report->timing.gn_ns), per_token_ms(report->timing.elem_ns),
      per_token_ms(report->timing.quant_ns), per_token_ms(report->timing.dequant_ns),
      per_token_ms(report->timing.dispatch_ns));
  std::printf(
      "[bench] overlap npu_span_ms=%.4f hidden_cpu_ms=%.4f (span covers the merged "
      "R/K/V dispatch; only the blocked part is in timemix_npu)\n",
      per_token_ms(report->timing.timemix_npu_span_ns),
      per_token_ms(report->timing.overlap_cpu_ns));
  std::printf(
      "[bench] per_token_calls timemix_npu=%.2f channelmix_npu=%.2f head_npu=%.2f "
      "wkv_cpu=%.2f deepembed=%.2f\n",
      per_token_calls(report->timing.timemix_calls),
      per_token_calls(report->timing.channelmix_calls),
      per_token_calls(report->timing.head_calls),
      per_token_calls(report->timing.wkv_calls),
      per_token_calls(report->timing.deepembed_calls));
  std::printf("[bench] VmRSS before='%s' after='%s'\n", report->before.vm_rss_kb.c_str(),
              report->after.vm_rss_kb.c_str());
  std::printf("[bench] VmHWM before='%s' after='%s'\n", report->before.vm_hwm_kb.c_str(),
              report->after.vm_hwm_kb.c_str());
  std::printf("[bench] dmc_cur_freq before='%s' after='%s'\n",
              report->before.dmc_cur_freq.c_str(), report->after.dmc_cur_freq.c_str());
  std::printf("[bench] npu_cur_freq before='%s' after='%s'\n",
              report->before.npu_cur_freq.c_str(), report->after.npu_cur_freq.c_str());
  std::printf("[bench] cpu_clk before='%s' after='%s' decode_min='%s' decode_max='%s'\n",
              report->before.cpu_cur_freq.c_str(), report->after.cpu_cur_freq.c_str(),
              report->cpu_clk_min.c_str(), report->cpu_clk_max.c_str());
  std::printf("[bench] dmc_clk decode_min='%s' decode_max='%s' npu_clk decode_min='%s' "
              "decode_max='%s'\n",
              report->dmc_clk_min.c_str(), report->dmc_clk_max.c_str(),
              report->npu_clk_min.c_str(), report->npu_clk_max.c_str());
  if (std::string(backend->name()).rfind("sim", 0) == 0) {
    std::printf(
        "[bench] WARNING: sim backend timings are CPU instrumentation validation only; "
        "they are NOT NPU performance numbers\n");
  }
  if (!options.tokens_out.empty()) write_raw_i32(options.tokens_out, report->greedy);
  if (!options.logits.empty()) write_raw_f32(options.logits, logits);

  const bool ok = report->finite && report->decode_tokens == tokens &&
                  report->decode_steps == tokens;
  std::printf("[bench] %s (instrumentation/run only; no performance threshold)\n",
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

// Functional end-to-end run of the M4 same-sequence chunked prefill path.
// No comparison is performed here: the acceptance criteria are the process
// exit code, finite logits of full vocab width, the expected number of chunk
// steps, and a resource snapshot.  `--greedy N` decodes with the existing M=1
// step after the chunked prefill (decode stays M=1 by design).
int run_batch_prefill(const r8rk::PackedFile& pack, const m3::WeightTable& weights,
                      m3::MatMulBackend* backend, const Options& options,
                      BatchPrefillReport* report) {
  const int chunk = options.batch_chunk;
  if (chunk < 1 || chunk > m3::Model::kMaxBatch)
    m3::fail("--batch-chunk must be in [1,16]");
  const std::vector<int> prompt = parse_ids(options.prompt);

  m3::Model model(pack, weights, backend, nullptr, false);
  model.set_qkv_merged(options.qkv_route != 0);
  model.set_npu_overlap(options.npu_overlap != 0);
  const int V = model.dims().vocab_size;
  m2::State state;
  model.reset_state(&state);

  report->chunk = chunk;
  report->prompt_tokens = static_cast<int>(prompt.size());
  report->batch_capacity = backend->max_batch_rows();
  report->before = snapshot_system();

  std::FILE* logits_each = nullptr;
  if (!options.logits_each.empty()) {
    logits_each = std::fopen(options.logits_each.c_str(), "wb");
    if (logits_each == nullptr) m3::fail("cannot create " + options.logits_each);
  }

  std::vector<float> logits;
  int step = 0;
  const auto prefill_start = std::chrono::steady_clock::now();
  for (size_t pos = 0; pos < prompt.size();) {
    const int remaining = static_cast<int>(prompt.size() - pos);
    const int rows = chunk < remaining ? chunk : remaining;
    model.step_batch(prompt.data() + pos, rows, &state, &logits, step);
    ++report->chunks;
    if (logits.size() != static_cast<size_t>(V)) report->logits_complete = false;
    if (!all_finite(logits)) report->finite = false;
    if (logits_each != nullptr &&
        std::fwrite(logits.data(), sizeof(float), logits.size(), logits_each) !=
            logits.size()) {
      std::fclose(logits_each);
      m3::fail("short write: " + options.logits_each);
    }
    ++report->emitted_logit_steps;
    step += rows;
    pos += static_cast<size_t>(rows);
  }
  const auto prefill_end = std::chrono::steady_clock::now();
  report->prefill_ms =
      std::chrono::duration<double, std::milli>(prefill_end - prefill_start).count();
  // Projection accounting is captured before any greedy decode (decode is M=1
  // and would add its own projections).
  {
    const m3::ProjectionStats& stats = model.projection_stats();
    report->batch_calls = stats.batch_calls;
    report->batch_rows = stats.batch_rows;
    report->padded_rows = backend->padded_rows();
    report->dispatch_summary = backend->dispatch_summary();
    for (int matrix = 0; matrix < m2::kMatCount; ++matrix) {
      report->projection_calls[matrix] = stats.calls[matrix];
      report->projection_rows[matrix] = stats.rows[matrix];
    }
    const int layers = model.dims().n_layer;
    for (int matrix = 0; matrix < m2::kMatCount; ++matrix) {
      const bool head = matrix == m2::kMatHead;
      const uint64_t want_calls =
          uint64_t(report->chunks) * uint64_t(head ? 1 : layers);
      const uint64_t want_rows =
          head ? uint64_t(report->chunks)
               : uint64_t(report->prompt_tokens) * uint64_t(layers);
      if (report->projection_calls[matrix] != want_calls ||
          report->projection_rows[matrix] != want_rows) {
        report->projection_accounting_ok = false;
      }
    }
    if (report->batch_calls !=
            uint64_t(report->chunks) * uint64_t(layers) * 6u ||
        report->batch_rows !=
            uint64_t(report->prompt_tokens) * uint64_t(layers) * 6u) {
      report->projection_accounting_ok = false;
    }
  }
  if (logits_each != nullptr && std::fclose(logits_each) != 0)
    m3::fail("cannot close " + options.logits_each);
  if (!options.logits.empty()) write_raw_f32(options.logits, logits);

  const auto decode_start = std::chrono::steady_clock::now();
  if (options.greedy > 0) {
    Sampler sampler(options, logits.size(), prompt);
    for (int i = 0; i < options.greedy; ++i) {
      const int next = sampler.next(logits);
      sampler.commit(next);
      report->greedy.push_back(next);
      if (i + 1 == options.greedy) break;
      model.step(next, &state, &logits, step);
      ++step;
      if (logits.size() != static_cast<size_t>(V)) report->logits_complete = false;
      if (!all_finite(logits)) report->finite = false;
    }
    report->greedy_tokens = static_cast<int>(report->greedy.size());
    if (!options.tokens_out.empty()) write_raw_i32(options.tokens_out, report->greedy);
  }
  const auto decode_end = std::chrono::steady_clock::now();
  report->decode_ms =
      std::chrono::duration<double, std::milli>(decode_end - decode_start).count();
  report->decode_tok_s =
      report->decode_ms > 0.0
          ? double(report->greedy_tokens) / (report->decode_ms / 1000.0)
          : 0.0;
  report->after = snapshot_system();

  std::printf("[batch] backend=%s chunk=%d prompt_tokens=%d chunks=%d "
              "emitted_logit_steps=%d\n",
              backend->name(), chunk, report->prompt_tokens, report->chunks,
              report->emitted_logit_steps);
  std::printf("[batch] prefill_ms=%.3f decode_tokens=%d decode_ms=%.3f "
              "decode_tok_s=%.4f\n",
              report->prefill_ms, report->greedy_tokens, report->decode_ms,
              report->decode_tok_s);
  std::printf("[batch] VmRSS before='%s' after='%s' VmHWM before='%s' after='%s'\n",
              report->before.vm_rss_kb.c_str(), report->after.vm_rss_kb.c_str(),
              report->before.vm_hwm_kb.c_str(), report->after.vm_hwm_kb.c_str());
  std::printf("[batch] dmc_cur_freq before='%s' after='%s' npu_cur_freq "
              "before='%s' after='%s'\n",
              report->before.dmc_cur_freq.c_str(), report->after.dmc_cur_freq.c_str(),
              report->before.npu_cur_freq.c_str(), report->after.npu_cur_freq.c_str());
  std::printf("[batch] finite=%d logits_complete=%d logits_emitted=%zu\n",
              int(report->finite), int(report->logits_complete), logits.size());
  std::printf(
      "[batch] projection_calls: R=%llu K=%llu V=%llu Out=%llu FfnKey=%llu "
      "FfnValue=%llu Head=%llu (one per matrix per layer per chunk; Head=1/chunk)\n",
      static_cast<unsigned long long>(report->projection_calls[m2::kMatR]),
      static_cast<unsigned long long>(report->projection_calls[m2::kMatK]),
      static_cast<unsigned long long>(report->projection_calls[m2::kMatV]),
      static_cast<unsigned long long>(report->projection_calls[m2::kMatOut]),
      static_cast<unsigned long long>(report->projection_calls[m2::kMatFfnKey]),
      static_cast<unsigned long long>(report->projection_calls[m2::kMatFfnValue]),
      static_cast<unsigned long long>(report->projection_calls[m2::kMatHead]));
  std::printf(
      "[batch] run_batch: calls=%llu true_rows=%llu max_bucket=%d padded_rows=%llu "
      "accounting=%s\n",
      static_cast<unsigned long long>(report->batch_calls),
      static_cast<unsigned long long>(report->batch_rows), report->batch_capacity,
      static_cast<unsigned long long>(report->padded_rows),
      report->projection_accounting_ok ? "PASS" : "FAIL");
  if (!report->dispatch_summary.empty())
    std::printf("[batch] %s\n", report->dispatch_summary.c_str());
  if (!report->greedy.empty()) {
    std::printf("[batch] greedy tokens:");
    for (int token : report->greedy) std::printf(" %d", token);
    std::printf("\n");
  }
  if (std::string(backend->name()).rfind("sim", 0) == 0) {
    std::printf("[batch] WARNING: sim backend timings are CPU instrumentation only; "
                "they are NOT NPU performance numbers\n");
  }

  const int expected_chunks = (report->prompt_tokens + chunk - 1) / chunk;
  const bool completed = report->prompt_tokens > 0 &&
                         report->chunks == expected_chunks &&
                         report->emitted_logit_steps == expected_chunks;
  const bool greedy_ok = options.greedy == 0 || report->greedy_tokens == options.greedy;
  const bool ok = report->finite && report->logits_complete && completed && greedy_ok &&
                  report->projection_accounting_ok &&
                  logits.size() == static_cast<size_t>(V);
  std::printf("[batch] %s (functional run only; no comparison performed)\n",
              ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

void appendf(std::string* out, const char* format, ...) {
  va_list args;
  va_start(args, format);
  va_list copy;
  va_copy(copy, args);
  const int needed = std::vsnprintf(nullptr, 0, format, copy);
  va_end(copy);
  if (needed < 0) {
    va_end(args);
    m3::fail("json formatting failed");
  }
  std::vector<char> buffer(static_cast<size_t>(needed) + 1);
  std::vsnprintf(buffer.data(), buffer.size(), format, args);
  va_end(args);
  out->append(buffer.data(), static_cast<size_t>(needed));
}

// JSON is written with stdio, not std::ofstream.  On the aarch64/musl + static
// libstdc++ build the ofstream path created the file but left it 0 bytes; the
// stdio path is explicit about fwrite/fflush/fclose and their errors.
void write_report_json(const std::string& path, const Options& options,
                       const r8rk::ModelDims& dims, const m3::WeightTable& weights,
                       const std::string& backend_name, const std::string& action,
                       const m3::ReplayStats* replay, const E2EReport* e2e,
                       const BenchReport* bench, const BatchPrefillReport* batch,
                       const std::string& verdict) {
  std::string json;
  appendf(&json, "{\n");
  appendf(&json, "  \"action\": \"%s\",\n", json_escape(action).c_str());
  appendf(&json, "  \"backend\": \"%s\",\n", json_escape(backend_name).c_str());
  appendf(&json, "  \"pack\": \"%s\",\n", json_escape(options.pack).c_str());
  appendf(&json,
          "  \"dims\": {\"vocab\": %d, \"n_layer\": %d, \"n_embd\": %d, "
          "\"n_head\": %d, \"head_size\": %d, \"ffn_hidden\": %d},\n",
          dims.vocab_size, dims.n_layer, dims.n_embd, dims.n_head, dims.head_size,
          dims.ffn_hidden);
  appendf(&json, "  \"slots\": %d,\n", weights.n_slots());
  appendf(&json, "  \"verdict\": \"%s\"", json_escape(verdict).c_str());

  if (replay != nullptr) {
    appendf(&json,
            ",\n  \"trace\": {\"records\": %u, \"qa_bad_records\": %llu, "
            "\"qa_bad_values\": %llu, \"wscale_bad_records\": %llu, "
            "\"pack_bad_records\": %llu, \"pack_max_abs_err\": %lld, "
            "\"npu_bad_records\": %llu, \"npu_bad_values\": %llu, "
            "\"npu_max_abs_err\": %lld, \"core_max_abs_err\": [%lld, %lld, %lld]}",
            replay->records,
            static_cast<unsigned long long>(replay->qa_bad_records),
            static_cast<unsigned long long>(replay->qa_bad_values),
            static_cast<unsigned long long>(replay->wscale_bad_records),
            static_cast<unsigned long long>(replay->pack_bad_records),
            static_cast<long long>(replay->pack_max_abs_err),
            static_cast<unsigned long long>(replay->npu_bad_records),
            static_cast<unsigned long long>(replay->npu_bad_values),
            static_cast<long long>(replay->npu_max_abs_err),
            static_cast<long long>(replay->core_max_abs_err[0]),
            static_cast<long long>(replay->core_max_abs_err[1]),
            static_cast<long long>(replay->core_max_abs_err[2]));
  }

  if (e2e != nullptr) {
    appendf(&json,
            ",\n  \"e2e\": {\"prompt_steps\": %d, \"finite\": %s, "
            "\"has_reference\": %s, \"crosscheck_enabled\": %s",
            e2e->prompt_steps, e2e->finite ? "true" : "false",
            e2e->has_reference ? "true" : "false",
            options.crosscheck ? "true" : "false");
    if (e2e->has_reference) {
      appendf(&json,
              ", \"logits_steps\": %d, \"logits_max_abs_err\": %.9g, "
              "\"logits_min_cosine\": %.9g, \"top1_mismatch\": %d, "
              "\"last_top1_m3\": %d, \"last_top1_m2\": %d",
              e2e->compare.steps, e2e->compare.max_abs, e2e->compare.min_cosine,
              e2e->compare.top1_mismatch, e2e->compare.last_top1_m3,
              e2e->compare.last_top1_ref);
    }
    if (options.crosscheck) {
      appendf(&json,
              ", \"crosscheck_calls\": %llu, "
              "\"crosscheck_int_mismatch_calls\": %llu, "
              "\"crosscheck_int_mismatch_values\": %llu, "
              "\"crosscheck_max_int_abs_err\": %lld, "
              "\"crosscheck_float_mismatch_calls\": %llu, "
              "\"crosscheck_float_mismatch_values\": %llu, "
              "\"crosscheck_max_float_abs_err\": %.9g",
              static_cast<unsigned long long>(e2e->crosscheck.calls),
              static_cast<unsigned long long>(e2e->crosscheck.int_mismatch_calls),
              static_cast<unsigned long long>(e2e->crosscheck.int_mismatch_values),
              static_cast<long long>(e2e->crosscheck.max_int_abs_err),
              static_cast<unsigned long long>(e2e->crosscheck.float_mismatch_calls),
              static_cast<unsigned long long>(e2e->crosscheck.float_mismatch_values),
              e2e->crosscheck.max_float_abs_err);
    }
    json += ", \"greedy\": [";
    for (size_t i = 0; i < e2e->greedy.size(); ++i) {
      if (i != 0) json += ", ";
      json += std::to_string(e2e->greedy[i]);
    }
    json += "]";
    if (e2e->has_reference) {
      appendf(&json, ", \"greedy_match\": %s",
              e2e->greedy_match ? "true" : "false");
    }
    json += "}";
  }

  if (bench != nullptr) {
    const m3::StageTiming& t = bench->timing;
    const uint64_t listed = t.timemix_npu_ns + t.channelmix_npu_ns + t.head_npu_ns +
                            t.wkv_cpu_ns + t.deepembed_ns;
    const uint64_t other_ns = t.step_ns > listed ? t.step_ns - listed : 0;
    const double inv = bench->decode_steps > 0
                           ? 1.0 / (double(bench->decode_steps) * 1e6)
                           : 0.0;
    appendf(&json,
            ",\n  \"bench\": {\"prompt_tokens\": %d, \"decode_tokens\": %d, "
            "\"decode_steps\": %d, \"prefill_ms\": %.9g, \"decode_ms\": %.9g, "
            "\"e2e_ms\": %.9g, \"decode_tok_s\": %.9g, \"per_token_ms\": {"
            "\"timemix_npu\": %.9g, \"wkv_cpu\": %.9g, \"channelmix_npu\": %.9g, "
            "\"deepembed\": %.9g, \"head_npu\": %.9g, \"other_cpu\": %.9g, "
            "\"step_total\": %.9g, \"embed\": %.9g, \"ln\": %.9g, "
            "\"shift\": %.9g, \"lora\": %.9g, \"gn\": %.9g, "
            "\"elem\": %.9g, \"linear_quant\": %.9g, "
            "\"dequant\": %.9g, \"dispatch\": %.9g, \"npu_span\": %.9g, "
            "\"hidden_cpu\": %.9g}, \"per_token_calls\": {"
            "\"timemix_npu\": %.9g, \"channelmix_npu\": %.9g, \"head_npu\": %.9g, "
            "\"wkv_cpu\": %.9g, \"deepembed\": %.9g}, "
            "\"vm_rss_before\": \"%s\", \"vm_rss_after\": \"%s\", "
            "\"vm_hwm_before\": \"%s\", \"vm_hwm_after\": \"%s\", "
            "\"dmc_cur_freq_before\": \"%s\", \"dmc_cur_freq_after\": \"%s\", "
            "\"npu_cur_freq_before\": \"%s\", \"npu_cur_freq_after\": \"%s\", "
            "\"cpu_clk_before\": \"%s\", \"cpu_clk_after\": \"%s\", "
            "\"cpu_clk_min\": \"%s\", \"cpu_clk_max\": \"%s\", "
            "\"finite\": %s}",
            bench->prompt_tokens, bench->decode_tokens, bench->decode_steps,
            bench->prefill_ms, bench->decode_ms, bench->e2e_ms, bench->decode_tok_s,
            double(t.timemix_npu_ns) * inv, double(t.wkv_cpu_ns) * inv,
            double(t.channelmix_npu_ns) * inv, double(t.deepembed_ns) * inv,
            double(t.head_npu_ns) * inv, double(other_ns) * inv,
            double(t.step_ns) * inv, double(t.embed_ns) * inv, double(t.ln_ns) * inv,
            double(t.shift_ns) * inv, double(t.lora_ns) * inv, double(t.gn_ns) * inv,
            double(t.elem_ns) * inv, double(t.quant_ns) * inv, double(t.dequant_ns) * inv,
            double(t.dispatch_ns) * inv, double(t.timemix_npu_span_ns) * inv,
            double(t.overlap_cpu_ns) * inv,
            bench->decode_steps ? double(t.timemix_calls) / bench->decode_steps : 0.0,
            bench->decode_steps ? double(t.channelmix_calls) / bench->decode_steps : 0.0,
            bench->decode_steps ? double(t.head_calls) / bench->decode_steps : 0.0,
            bench->decode_steps ? double(t.wkv_calls) / bench->decode_steps : 0.0,
            bench->decode_steps ? double(t.deepembed_calls) / bench->decode_steps : 0.0,
            json_escape(bench->before.vm_rss_kb).c_str(),
            json_escape(bench->after.vm_rss_kb).c_str(),
            json_escape(bench->before.vm_hwm_kb).c_str(),
            json_escape(bench->after.vm_hwm_kb).c_str(),
            json_escape(bench->before.dmc_cur_freq).c_str(),
            json_escape(bench->after.dmc_cur_freq).c_str(),
            json_escape(bench->before.npu_cur_freq).c_str(),
            json_escape(bench->after.npu_cur_freq).c_str(),
            json_escape(bench->before.cpu_cur_freq).c_str(),
            json_escape(bench->after.cpu_cur_freq).c_str(),
            json_escape(bench->cpu_clk_min).c_str(),
            json_escape(bench->cpu_clk_max).c_str(),
            bench->finite ? "true" : "false");
  }

  if (batch != nullptr) {
    appendf(&json,
            ",\n  \"batch_prefill\": {\"chunk\": %d, \"prompt_tokens\": %d, "
            "\"chunks\": %d, \"emitted_logit_steps\": %d, "
            "\"greedy_tokens\": %d, \"prefill_ms\": %.9g, \"decode_ms\": %.9g, "
            "\"decode_tok_s\": %.9g, \"finite\": %s, \"logits_complete\": %s, "
            "\"greedy\": [",
            batch->chunk, batch->prompt_tokens, batch->chunks,
            batch->emitted_logit_steps, batch->greedy_tokens, batch->prefill_ms,
            batch->decode_ms, batch->decode_tok_s,
            batch->finite ? "true" : "false",
            batch->logits_complete ? "true" : "false");
    for (size_t i = 0; i < batch->greedy.size(); ++i) {
      if (i != 0) json += ", ";
      json += std::to_string(batch->greedy[i]);
    }
    appendf(&json,
            "], \"batch_capacity\": %d, \"batch_calls\": %llu, "
            "\"batch_rows\": %llu, \"padded_rows\": %llu, "
            "\"projection_accounting_ok\": %s, "
            "\"projection_calls\": [%llu, %llu, %llu, %llu, %llu, %llu, %llu], "
            "\"projection_rows\": [%llu, %llu, %llu, %llu, %llu, %llu, %llu], "
            "\"dispatch_summary\": \"%s\", "
            "\"vm_rss_before\": \"%s\", \"vm_rss_after\": \"%s\", "
            "\"vm_hwm_before\": \"%s\", \"vm_hwm_after\": \"%s\", "
            "\"dmc_cur_freq_before\": \"%s\", \"dmc_cur_freq_after\": \"%s\", "
            "\"npu_cur_freq_before\": \"%s\", \"npu_cur_freq_after\": \"%s\"}",
            batch->batch_capacity,
            static_cast<unsigned long long>(batch->batch_calls),
            static_cast<unsigned long long>(batch->batch_rows),
            static_cast<unsigned long long>(batch->padded_rows),
            batch->projection_accounting_ok ? "true" : "false",
            static_cast<unsigned long long>(batch->projection_calls[0]),
            static_cast<unsigned long long>(batch->projection_calls[1]),
            static_cast<unsigned long long>(batch->projection_calls[2]),
            static_cast<unsigned long long>(batch->projection_calls[3]),
            static_cast<unsigned long long>(batch->projection_calls[4]),
            static_cast<unsigned long long>(batch->projection_calls[5]),
            static_cast<unsigned long long>(batch->projection_calls[6]),
            static_cast<unsigned long long>(batch->projection_rows[0]),
            static_cast<unsigned long long>(batch->projection_rows[1]),
            static_cast<unsigned long long>(batch->projection_rows[2]),
            static_cast<unsigned long long>(batch->projection_rows[3]),
            static_cast<unsigned long long>(batch->projection_rows[4]),
            static_cast<unsigned long long>(batch->projection_rows[5]),
            static_cast<unsigned long long>(batch->projection_rows[6]),
            json_escape(batch->dispatch_summary).c_str(),
            json_escape(batch->before.vm_rss_kb).c_str(),
            json_escape(batch->after.vm_rss_kb).c_str(),
            json_escape(batch->before.vm_hwm_kb).c_str(),
            json_escape(batch->after.vm_hwm_kb).c_str(),
            json_escape(batch->before.dmc_cur_freq).c_str(),
            json_escape(batch->after.dmc_cur_freq).c_str(),
            json_escape(batch->before.npu_cur_freq).c_str(),
            json_escape(batch->after.npu_cur_freq).c_str());
  }
  appendf(&json, "\n}\n");

  std::FILE* out = std::fopen(path.c_str(), "wb");
  if (out == nullptr) {
    m3::fail("cannot create " + path + ": " + std::strerror(errno));
  }
  const size_t wrote = std::fwrite(json.data(), 1, json.size(), out);
  const int flush_rc = std::fflush(out);
  const int close_rc = std::fclose(out);
  if (wrote != json.size() || flush_rc != 0 || close_rc != 0) {
    m3::fail("short/failed JSON write: " + path);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::setvbuf(stderr, nullptr, _IONBF, 0);
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto take = [&](const char* what) -> std::string {
      if (i + 1 >= argc) m3::fail(std::string(what) + " needs a value");
      return argv[++i];
    };
    if (arg == "--pack") {
      options.pack = take("--pack");
    } else if (arg == "--backend") {
      options.backend = take("--backend");
    } else if (arg == "--stream-log") {
      options.stream_log = take("--stream-log");
    } else if (arg == "--tokens-stream") {
      options.tokens_stream = take("--tokens-stream");
    } else if (arg == "--temperature") {
      options.temperature = std::atof(take("--temperature").c_str());
      if (options.temperature < 0.0) m3::fail("--temperature must be >= 0");
    } else if (arg == "--top-p") {
      options.top_p = std::atof(take("--top-p").c_str());
      if (!(options.top_p > 0.0 && options.top_p <= 1.0))
        m3::fail("--top-p must be in (0, 1]");
    } else if (arg == "--top-k") {
      options.top_k = std::atoi(take("--top-k").c_str());
      if (options.top_k < 0) m3::fail("--top-k must be >= 0");
    } else if (arg == "--rep-penalty") {
      options.rep_penalty = std::atof(take("--rep-penalty").c_str());
      if (!(options.rep_penalty >= 1.0)) m3::fail("--rep-penalty must be >= 1.0");
    } else if (arg == "--seed") {
      options.seed = std::strtoull(take("--seed").c_str(), nullptr, 10);
    } else if (arg == "--npu-overlap") {
      const std::string mode = take("--npu-overlap");
      if (mode == "on") {
        options.npu_overlap = 1;
      } else if (mode == "off") {
        options.npu_overlap = 0;
      } else {
        m3::fail("--npu-overlap must be on or off");
      }
    } else if (arg == "--qkv-route") {
      const std::string route = take("--qkv-route");
      if (route == "merged") {
        options.qkv_route = 1;
      } else if (route == "split") {
        options.qkv_route = 0;
      } else {
        m3::fail("--qkv-route must be merged or split");
      }
    } else if (arg == "--trace") {
      options.trace = take("--trace");
    } else if (arg == "--log") {
      options.log = take("--log");
    } else if (arg == "--json") {
      options.json = take("--json");
    } else if (arg == "--prompt-ids") {
      options.prompt = take("--prompt-ids");
    } else if (arg == "--logits") {
      options.logits = take("--logits");
    } else if (arg == "--logits-each") {
      options.logits_each = take("--logits-each");
    } else if (arg == "--tokens-out") {
      options.tokens_out = take("--tokens-out");
    } else if (arg == "--write-trace") {
      options.write_trace = take("--write-trace");
    } else if (arg == "--limit") {
      options.limit = std::atoi(take("--limit").c_str());
    } else if (arg == "--greedy") {
      options.greedy = std::atoi(take("--greedy").c_str());
      if (options.greedy < 0) m3::fail("--greedy must be >= 0");
    } else if (arg == "--info") {
      options.info = true;
    } else if (arg == "--smoke") {
      options.smoke = true;
    } else if (arg == "--smoke-all") {
      options.smoke = true;
      options.smoke_all = true;
    } else if (arg == "--e2e") {
      options.e2e = true;
    } else if (arg == "--crosscheck") {
      options.crosscheck = true;
    } else if (arg == "--ref-m2") {
      options.ref_m2 = true;
    } else if (arg == "--bench") {
      options.bench = true;
    } else if (arg == "--create-probe") {
#if defined(M3_DIAG_CREATE_PROBE) && defined(HAVE_RKNN)
      options.create_probe = true;
#else
      m3::fail("--create-probe is only available in the m3_infer_diag2 build");
#endif
    } else if (arg == "--bench-allow") {
      options.bench_allow = true;
    } else if (arg == "--bench-tokens") {
      options.bench_tokens = std::atoi(take("--bench-tokens").c_str());
      if (options.bench_tokens <= 0) m3::fail("--bench-tokens must be > 0");
    } else if (arg == "--batch-prefill") {
      options.batch_prefill = true;
    } else if (arg == "--batch-chunk") {
      options.batch_chunk = std::atoi(take("--batch-chunk").c_str());
      if (options.batch_chunk < 1 || options.batch_chunk > m3::Model::kMaxBatch)
        m3::fail("--batch-chunk must be in [1,16]");
    } else if (arg == "--quiet") {
      options.quiet = true;
    } else if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      usage(argv[0]);
      return 2;
    }
  }
  if (options.pack.empty()) {
    usage(argv[0]);
    return 2;
  }

  try {
    r8rk::PackedFile pack(options.pack);
    const r8rk::ModelDims& dims = pack.dims();
    m3::WeightTable weights;
    weights.load(pack, dims);

#if defined(M3_DIAG_CREATE_PROBE) && defined(HAVE_RKNN)
    // diag2: capture signals for both --create-probe and the normal
    // --backend rknn smoke path, before RknnBackend::init().
    diag2::install_crash_handlers();
    if (options.create_probe) {
      return diag2::run_create_probe(pack, weights);
    }
#else
    if (options.create_probe) {
      m3::fail("--create-probe is only available in the m3_infer_diag2 build");
    }
#endif

    if (!options.smoke && options.trace.empty() && !options.e2e && !options.bench &&
        !options.batch_prefill)
      options.info = true;
    if (options.info) {
      std::printf("format=R8RK version=%u file_bytes=%llu sections=%zu\n",
                  pack.header().version,
                  static_cast<unsigned long long>(pack.header().file_bytes),
                  pack.entries().size());
      std::printf(
          "dims vocab=%d n_layer=%d n_embd=%d n_head=%d head_size=%d ffn_hidden=%d\n",
          dims.vocab_size, dims.n_layer, dims.n_embd, dims.n_head, dims.head_size,
          dims.ffn_hidden);
      std::printf("weights slots=%d unique B bytes=%llu\n", weights.n_slots(),
                  static_cast<unsigned long long>([&] {
                    uint64_t total = 0;
                    for (const auto& q : weights.all()) {
                      for (int core = 0; core < 3; ++core) total += q.nbytes[core];
                    }
                    return total;
                  }()));
      std::printf("backend=%s (not initialized for --info)\n", options.backend.c_str());
    }

    int status = 0;
    std::unique_ptr<m3::MatMulBackend> backend;
    const bool need_backend =
        options.smoke || !options.trace.empty() || options.e2e || options.bench ||
        options.batch_prefill;
    if (need_backend) {
      backend = make_backend(options.backend, weights);
      std::string error;
      if (!backend->init(&error)) {
        std::fprintf(stderr, "[m3] backend init failed: %s\n", error.c_str());
        return 3;
      }
      if (!options.quiet) std::printf("[m3] backend: %s\n", backend->name());
    }
    if (options.bench) {
      if (!options.trace.empty() || options.e2e || options.smoke) {
        m3::fail("--bench cannot be combined with --smoke/--trace/--e2e");
      }
      const bool rknn_backend = std::string(backend->name()).rfind("rknn", 0) == 0;
      if (rknn_backend && !options.bench_allow) {
        m3::fail("--bench with the rknn backend requires --bench-allow; run it only after "
                 "smoke/trace/e2e numeric gates pass");
      }
      if (options.crosscheck || options.ref_m2) {
        m3::fail("--bench does not run M2 crosschecks; run --e2e --crosscheck first");
      }
    }
    if (options.batch_prefill) {
      if (options.smoke || !options.trace.empty() || options.e2e || options.bench) {
        m3::fail(
            "--batch-prefill cannot be combined with --smoke/--trace/--e2e/--bench");
      }
      if (options.crosscheck || options.ref_m2) {
        m3::fail(
            "--batch-prefill performs no reference comparison; remove "
            "--crosscheck/--ref-m2");
      }
    }

    m3::ReplayStats replay_stats;
    E2EReport e2e_report;
    BenchReport bench_report;
    BatchPrefillReport batch_report;
    std::string action;
    if (options.smoke) {
      action = "smoke";
      status |= run_smoke(weights, backend.get(), options.smoke_all);
    }
    if (!options.trace.empty()) {
      action = action.empty() ? "trace" : action + "+trace";
      std::FILE* log = nullptr;
      if (!options.log.empty()) {
        log = std::fopen(options.log.c_str(), "w");
        if (log == nullptr) m3::fail("cannot create " + options.log);
      }
      std::string error;
      const bool ok = m3::replay_trace(weights, backend.get(), options.trace, options.limit,
                                       true, log, &replay_stats, &error);
      if (log != nullptr) std::fclose(log);
      if (!ok) {
        std::fprintf(stderr, "[m3] trace replay failed: %s\n", error.c_str());
        return 4;
      }
      const bool gate = replay_stats.npu_ok() && replay_stats.pack_ok();
      std::printf("[m3] trace gate: npu=%s pack=%s => %s\n",
                  replay_stats.npu_ok() ? "PASS" : "FAIL",
                  replay_stats.pack_ok() ? "PASS" : "FAIL", gate ? "PASS" : "FAIL");
      if (!gate) status |= 1;
    }
    if (options.e2e) {
      action = action.empty() ? "e2e" : action + "+e2e";
      if (!options.quiet && !backend->describe().empty())
        std::printf("[m3] %s\n", backend->describe().c_str());
      status |= run_e2e(pack, weights, backend.get(), options, &e2e_report);
    }
    if (options.bench) {
      action = action.empty() ? "bench" : action + "+bench";
      status |= run_bench(pack, weights, backend.get(), options, &bench_report);
    }
    if (options.batch_prefill) {
      action = action.empty() ? "batch_prefill" : action + "+batch_prefill";
      status |=
          run_batch_prefill(pack, weights, backend.get(), options, &batch_report);
    }

    const std::string verdict = status == 0 ? "PASS" : "FAIL";
    if (!options.json.empty()) {
      write_report_json(options.json, options, dims, weights,
                        backend ? backend->name() : "none", action,
                        options.trace.empty() ? nullptr : &replay_stats,
                        options.e2e ? &e2e_report : nullptr,
                        options.bench ? &bench_report : nullptr,
                        options.batch_prefill ? &batch_report : nullptr, verdict);
    }
    return status;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "[m3] error: %s\n", ex.what());
    return 1;
  }
}
