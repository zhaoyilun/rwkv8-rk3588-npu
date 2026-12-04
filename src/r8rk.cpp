#include "r8rk.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>
#include <stdexcept>

namespace r8rk {
namespace {

constexpr char kMagic[8] = {'R', '8', 'R', 'K', '0', '0', '0', '1'};

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), tiny portable implementation.
// ---------------------------------------------------------------------------
struct Sha256Ctx {
  uint32_t state[8];
  uint64_t bitlen;
  uint8_t buffer[64];
  size_t buffer_len;
};

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

void sha256_init(Sha256Ctx* ctx) {
  static const uint32_t init[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::memcpy(ctx->state, init, sizeof(init));
  ctx->bitlen = 0;
  ctx->buffer_len = 0;
}

void sha256_block(Sha256Ctx* ctx, const uint8_t* p) {
  static const uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
      0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
      0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
      0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
      0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
      0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
      0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
           (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
  uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const uint32_t ch = (e & f) ^ (~e & g);
    const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
    const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = S0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }
  ctx->state[0] += a;
  ctx->state[1] += b;
  ctx->state[2] += c;
  ctx->state[3] += d;
  ctx->state[4] += e;
  ctx->state[5] += f;
  ctx->state[6] += g;
  ctx->state[7] += h;
}

void sha256_update(Sha256Ctx* ctx, const uint8_t* data, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    ctx->buffer[ctx->buffer_len++] = data[i];
    if (ctx->buffer_len == 64) {
      sha256_block(ctx, ctx->buffer);
      ctx->bitlen += 512;
      ctx->buffer_len = 0;
    }
  }
}

std::array<uint8_t, 32> sha256_final(Sha256Ctx* ctx) {
  const uint64_t bitlen = ctx->bitlen + ctx->buffer_len * 8;
  ctx->buffer[ctx->buffer_len++] = 0x80;
  if (ctx->buffer_len > 56) {
    while (ctx->buffer_len < 64) ctx->buffer[ctx->buffer_len++] = 0;
    sha256_block(ctx, ctx->buffer);
    ctx->buffer_len = 0;
  }
  while (ctx->buffer_len < 56) ctx->buffer[ctx->buffer_len++] = 0;
  for (int i = 7; i >= 0; --i) ctx->buffer[ctx->buffer_len++] = uint8_t(bitlen >> (8 * i));
  sha256_block(ctx, ctx->buffer);
  std::array<uint8_t, 32> out{};
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = uint8_t(ctx->state[i] >> 24);
    out[4 * i + 1] = uint8_t(ctx->state[i] >> 16);
    out[4 * i + 2] = uint8_t(ctx->state[i] >> 8);
    out[4 * i + 3] = uint8_t(ctx->state[i]);
  }
  return out;
}

uint32_t itemsize(DType dtype) {
  switch (dtype) {
    case DType::Fp32:
      return 4;
    case DType::Int8:
      return 1;
    case DType::Fp16:
      return 2;
  }
  return 0;
}

uint64_t prod_dims(const SectionEntry& entry) {
  uint64_t total = 1;
  for (uint32_t i = 0; i < entry.rank; ++i) total *= entry.dims[i];
  return total;
}

const std::vector<std::string>& small_suffixes() {
  static const std::vector<std::string> kSuffixes = {
      "ln1.w",   "ln1.b",   "ln2.w",   "ln2.b",   "att.ln_x.w", "att.ln_x.b",
      "att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a",   "att.x_g",
      "att.w0",  "att.a0",  "att.v0",  "att.w1",  "att.w2",    "att.a1",
      "att.a2",  "att.v1",  "att.v2",  "att.g1",  "att.g2",    "att.k_k",
      "att.k_a", "att.r_k", "ffn.x_k"};
  return kSuffixes;
}

const std::vector<std::string>& quant_bases() {
  static const std::vector<std::string> kBases = {
      "att.receptance.w", "att.key.w",  "att.value.w", "att.output.w",
      "ffn.key.w",        "ffn.value.w"};
  return kBases;
}

std::string layer_prefix(int layer) {
  char buffer[16];
  std::snprintf(buffer, sizeof(buffer), "L%02d", layer);
  return std::string(buffer);
}

bool starts_with(const std::string& value, const std::string& prefix) {
  return value.size() >= prefix.size() &&
         std::equal(prefix.begin(), prefix.end(), value.begin());
}

}  // namespace

std::string entry_name(const SectionEntry& entry) {
  size_t length = 0;
  while (length < kMaxNameBytes && entry.name[length] != '\0') ++length;
  return std::string(entry.name, length);
}

float half_to_float(uint16_t value) {
  const uint32_t sign = (uint32_t(value & 0x8000u)) << 16;
  const uint32_t exponent = (value >> 10) & 0x1fu;
  const uint32_t mantissa = value & 0x03ffu;
  uint32_t bits;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {
      // Subnormal half: normalize it.
      uint32_t m = mantissa;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (exponent == 31) {
    bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
  }
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

std::array<uint8_t, 32> sha256(const void* data, size_t size) {
  Sha256Ctx ctx;
  sha256_init(&ctx);
  sha256_update(&ctx, static_cast<const uint8_t*>(data), size);
  return sha256_final(&ctx);
}

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

MappedFile::MappedFile(const std::string& path) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) fail("cannot open " + path + ": " + std::strerror(errno));
  struct stat st {};
  if (::fstat(fd_, &st) != 0) {
    const std::string error = std::strerror(errno);
    ::close(fd_);
    fd_ = -1;
    fail("cannot stat " + path + ": " + error);
  }
  if (st.st_size <= 0) {
    ::close(fd_);
    fd_ = -1;
    fail("empty file: " + path);
  }
  size_ = static_cast<uint64_t>(st.st_size);
  void* mapping = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
  if (mapping == MAP_FAILED) {
    const std::string error = std::strerror(errno);
    ::close(fd_);
    fd_ = -1;
    fail("mmap failed for " + path + ": " + error);
  }
  data_ = static_cast<const uint8_t*>(mapping);
}

MappedFile::~MappedFile() {
  if (data_ != nullptr) ::munmap(const_cast<uint8_t*>(data_), static_cast<size_t>(size_));
  if (fd_ >= 0) ::close(fd_);
}

const uint8_t* MappedFile::at(uint64_t offset, uint64_t length) const {
  if (offset > size_ || length > size_ - offset) {
    fail("mapped access out of bounds: offset=" + std::to_string(offset) +
         " length=" + std::to_string(length) + " file=" + std::to_string(size_));
  }
  return data_ + offset;
}

PackedFile::PackedFile(const std::string& path, bool verify_all_section_checksums)
    : path_(path), file_(path) {
  load(verify_all_section_checksums);
}

void PackedFile::load(bool verify_all_section_checksums) {
  const uint64_t actual_size = file_.size();
  const uint8_t* prefix = file_.at(0, kHeaderPrefixSize);
  std::memcpy(&header_, prefix, sizeof(header_));
  if (std::memcmp(header_.magic, kMagic, sizeof(kMagic)) != 0) fail("bad .r8rk magic");
  if (header_.version != kFormatVersion)
    fail("unsupported .r8rk version " + std::to_string(header_.version));
  if (header_.n_cores != uint32_t(kCores)) fail("n_cores != 3");
  if (header_.weight_bits != kWeightBits || header_.activation_bits != kActivationBits)
    fail("unexpected quantization bit widths");
  if (header_.entry_bytes != kEntrySize) fail("entry_bytes != 160");
  if (header_.table_offset != kHeaderPrefixSize) fail("table_offset != 192");
  if (header_.table_bytes != uint64_t(header_.n_sections) * kEntrySize)
    fail("table_bytes does not match n_sections");
  if (header_.table_offset + header_.table_bytes != header_.meta_offset)
    fail("meta_offset does not follow the table");
  if (header_.header_bytes != header_.meta_offset + header_.meta_bytes)
    fail("header_bytes is inconsistent");
  if (header_.payload_offset < header_.header_bytes)
    fail("header overlaps payload");
  if (header_.payload_offset % kSectionAlign != 0) fail("payload_offset is not page aligned");
  if (header_.payload_offset + header_.payload_bytes != header_.file_bytes)
    fail("payload_bytes does not reach EOF");
  if (header_.file_bytes != actual_size)
    fail("declared file_bytes != actual size (" + std::to_string(header_.file_bytes) +
         " vs " + std::to_string(actual_size) + ")");
  if (header_.n_sections == 0 || header_.n_sections > 20000)
    fail("implausible n_sections");

  const uint8_t* table = file_.at(header_.table_offset, header_.table_bytes);
  const auto table_hash = sha256(table, header_.table_bytes);
  if (std::memcmp(table_hash.data(), header_.table_sha256, 32) != 0)
    fail("section table checksum mismatch");
  const uint8_t* meta = file_.at(header_.meta_offset, header_.meta_bytes);
  const auto meta_hash = sha256(meta, header_.meta_bytes);
  if (std::memcmp(meta_hash.data(), header_.meta_sha256, 32) != 0)
    fail("metadata checksum mismatch");
  meta_json_.assign(reinterpret_cast<const char*>(meta), header_.meta_bytes);

  dims_.vocab_size = int(header_.vocab_size);
  dims_.n_layer = int(header_.n_layer);
  dims_.n_embd = int(header_.n_embd);
  dims_.n_head = int(header_.n_head);
  dims_.head_size = int(header_.head_size);
  dims_.ffn_hidden = int(header_.ffn_hidden);
  if (dims_.n_embd != dims_.n_head * dims_.head_size) fail("n_embd != n_head*head_size");
  for (const auto& item : {std::pair<const char*, int>{"n_embd", dims_.n_embd},
                           {"ffn_hidden", dims_.ffn_hidden},
                           {"vocab_size", dims_.vocab_size}}) {
    if (item.second <= 0 || item.second % 32 != 0)
      fail(std::string(item.first) + " must be a positive multiple of 32");
    if (item.second % (kCores * 32) != 0)
      fail(std::string(item.first) + " must be divisible by 96");
  }
  if (dims_.n_embd > 8192 || dims_.ffn_hidden > 8192)
    fail("K > 8192 would need the T-segment split path");

  entries_.clear();
  entries_.reserve(header_.n_sections);
  index_.clear();
  for (uint32_t i = 0; i < header_.n_sections; ++i) {
    SectionEntry entry{};
    std::memcpy(&entry, table + uint64_t(i) * kEntrySize, sizeof(entry));
    const std::string name = entry_name(entry);
    if (name.empty()) fail("empty section name");
    for (char ch : name) {
      if (static_cast<unsigned char>(ch) < 0x20 || ch == ' ')
        fail("bad section name: " + name);
    }
    if (index_.count(name) != 0) fail("duplicate section name: " + name);
    index_[name] = entries_.size();
    entries_.push_back(entry);
  }

  validate_layout();
  if (verify_all_section_checksums) this->verify_all_section_checksums();
}

void PackedFile::validate_layout() {
  const uint64_t payload_bytes = header_.payload_bytes;
  struct Span {
    uint64_t start;
    uint64_t size;
    std::string name;
  };
  std::vector<Span> spans;
  std::vector<std::string> quant_names;

  for (const SectionEntry& entry : entries_) {
    const std::string name = entry_name(entry);
    if (entry.dtype > 2) fail(name + ": unknown dtype");
    if (entry.rank < 1 || entry.rank > 4) fail(name + ": bad rank");
    for (uint32_t i = 0; i < entry.rank; ++i) {
      if (entry.dims[i] == 0) fail(name + ": non-positive dimension");
    }
    const DType dtype = static_cast<DType>(entry.dtype);
    const uint64_t expected = prod_dims(entry) * itemsize(dtype);
    if (expected != entry.nbytes)
      fail(name + ": nbytes != prod(dims)*itemsize");
    if (entry.data_offset % kSectionAlign != 0) fail(name + ": data_offset not page aligned");
    if (entry.data_offset + entry.nbytes > payload_bytes)
      fail(name + ": data runs past payload");
    spans.push_back({entry.data_offset, entry.nbytes, name});

    if (entry.quant == 0) {
      if (entry.scale_nbytes != 0 || entry.scale_offset != 0)
        fail(name + ": unexpected scale blob");
      if (entry.core != -1) fail(name + ": core must be -1");
      if (entry.k_full != 0 || entry.n_full != 0)
        fail(name + ": non-quantized section has k_full/n_full");
    } else if (entry.quant == 1) {
      if (dtype != DType::Int8) fail(name + ": quantized section is not int8");
      if (entry.core < 0 || entry.core >= kCores) fail(name + ": bad core");
      if (entry.rank != 4 || entry.dims[2] != 32 || entry.dims[3] != 32)
        fail(name + ": expected (N/32,K/32,32,32)");
      const uint64_t n_sub = uint64_t(entry.dims[0]) * 32;
      const uint64_t k_full = uint64_t(entry.dims[1]) * 32;
      if (entry.n_full != n_sub * kCores) fail(name + ": n_full != n_sub*3");
      if (entry.k_full != k_full) fail(name + ": k_full mismatch");
      if (entry.scale_nbytes != n_sub * 4) fail(name + ": scale blob size mismatch");
      if (entry.scale_offset % kSectionAlign != 0)
        fail(name + ": scale_offset not page aligned");
      if (entry.scale_offset + entry.scale_nbytes > payload_bytes)
        fail(name + ": scales run past payload");
      spans.push_back({entry.scale_offset, entry.scale_nbytes, name + ":scales"});
      quant_names.push_back(name);
    } else {
      fail(name + ": unknown quant code");
    }

    if (name == "emb.f16") {
      if (dtype != DType::Fp16 || entry.rank != 2 ||
          int(entry.dims[0]) != dims_.vocab_size || int(entry.dims[1]) != dims_.n_embd)
        fail("emb.f16 has the wrong dtype/shape");
    }
    if (name == "deepembed.f16") {
      if (dtype != DType::Fp16 || entry.rank != 3 ||
          int(entry.dims[0]) != dims_.vocab_size || int(entry.dims[1]) != dims_.n_layer ||
          int(entry.dims[2]) != dims_.n_embd)
        fail("deepembed.f16 has the wrong dtype/shape");
    }
    if (name.size() >= 8 && name.compare(name.size() - 6, 6, ".r_k") == 0) {
      if (dtype != DType::Fp32 || prod_dims(entry) != uint64_t(dims_.n_embd))
        fail(name + ": expected n_embd fp32 values");
    }
  }

  std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) {
    return a.start < b.start;
  });
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i - 1].start + spans[i - 1].size > spans[i].start)
      fail("sections overlap: " + spans[i - 1].name + " / " + spans[i].name);
  }

  // Required sections.
  for (const char* name : {"emb.f16", "deepembed.f16", "ln_out.weight", "ln_out.bias"}) {
    if (index_.count(name) == 0) fail(std::string("missing required section: ") + name);
  }
  for (int layer = 0; layer < dims_.n_layer; ++layer) {
    const std::string prefix = layer_prefix(layer);
    for (const std::string& suffix : small_suffixes()) {
      const std::string name = prefix + "." + suffix;
      if (index_.count(name) == 0) fail(std::string("missing required section: ") + name);
    }
  }
  for (const char* base : {"head.w"}) {
    for (int core = 0; core < kCores; ++core) {
      const std::string name = std::string(base) + ".c" + std::to_string(core);
      if (index_.count(name) == 0) fail(std::string("missing required section: ") + name);
    }
  }
  for (int layer = 0; layer < dims_.n_layer; ++layer) {
    const std::string prefix = layer_prefix(layer);
    for (const std::string& base : quant_bases()) {
      for (int core = 0; core < kCores; ++core) {
        const std::string name = prefix + "." + base + ".c" + std::to_string(core);
        if (index_.count(name) == 0) fail(std::string("missing required section: ") + name);
      }
    }
  }

  // Every quantized matrix must have one core slice each, agreeing on K/N.
  std::unordered_map<std::string, std::vector<const SectionEntry*>> groups;
  for (const SectionEntry& entry : entries_) {
    if (entry.quant == 1) {
      std::string base = entry_name(entry);
      const size_t pos = base.rfind(".c");
      if (pos != std::string::npos && pos + 2 < base.size()) {
        base = base.substr(0, pos);
      }
      groups[base].push_back(&entry);
    }
  }
  std::set<std::string> expected_bases = {"head.w"};
  for (int layer = 0; layer < dims_.n_layer; ++layer) {
    const std::string prefix = layer_prefix(layer);
    for (const std::string& base : quant_bases()) expected_bases.insert(prefix + "." + base);
  }
  if (groups.size() != expected_bases.size()) {
    fail("quantized matrix set size mismatch: " + std::to_string(groups.size()) + " vs " +
         std::to_string(expected_bases.size()));
  }
  for (const std::string& expected : expected_bases) {
    auto it = groups.find(expected);
    if (it == groups.end()) fail("missing quantized matrix: " + expected);
    const auto& members = it->second;
    if (members.size() != kCores) fail(expected + ": expected 3 core slices");
    std::set<int> cores;
    uint32_t k_full = 0;
    uint32_t n_full = 0;
    uint32_t n_sub = 0;
    for (const SectionEntry* entry : members) {
      cores.insert(entry->core);
      k_full = entry->k_full;
      n_full = entry->n_full;
      n_sub = uint32_t(entry->dims[0]) * 32;
    }
    if (cores != std::set<int>{0, 1, 2}) fail(expected + ": cores are not 0,1,2");
    if (n_sub * kCores != n_full) fail(expected + ": N split is not exact");
    if (starts_with(expected, "head.")) {
      if (k_full != uint32_t(dims_.n_embd) || n_full != uint32_t(dims_.vocab_size))
        fail("head.w K/N disagree with vocab_size/n_embd");
    } else if (expected.find("ffn.key.w") != std::string::npos) {
      if (k_full != uint32_t(dims_.n_embd) || n_full != uint32_t(dims_.ffn_hidden))
        fail(expected + ": K/N disagree with ffn_hidden");
    } else if (expected.find("ffn.value.w") != std::string::npos) {
      if (k_full != uint32_t(dims_.ffn_hidden) || n_full != uint32_t(dims_.n_embd))
        fail(expected + ": K/N disagree with ffn_hidden");
    } else {
      if (k_full != uint32_t(dims_.n_embd) || n_full != uint32_t(dims_.n_embd))
        fail(expected + ": K/N disagree with n_embd");
    }
  }
}

void PackedFile::verify_all_section_checksums() const {
  for (const SectionEntry& entry : entries_) {
    Sha256Ctx ctx;
    sha256_init(&ctx);
    sha256_update(&ctx, data(entry), entry.nbytes);
    if (entry.scale_nbytes != 0) {
      sha256_update(&ctx, scales(entry), entry.scale_nbytes);
    }
    const auto digest = sha256_final(&ctx);
    if (std::memcmp(digest.data(), entry.sha256, 32) != 0)
      fail("section checksum mismatch: " + entry_name(entry));
  }
}

const SectionEntry* PackedFile::find(const std::string& name) const {
  auto it = index_.find(name);
  if (it == index_.end()) return nullptr;
  return &entries_[it->second];
}

const SectionEntry& PackedFile::require(const std::string& name) const {
  const SectionEntry* entry = find(name);
  if (entry == nullptr) fail("missing section: " + name);
  return *entry;
}

}  // namespace r8rk
