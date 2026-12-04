// M2 (RWKV-8 / RK3588) -- reader/validator for the M1 `.r8rk` v1 container.
//
// The on-disk contract is defined by experiments/rwkv8_rk3588/export_rwkv8.py
// (M1).  This file deliberately re-implements only the read/validate side so
// the C++ engine never has to import Python or torch.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace r8rk {

constexpr uint32_t kFormatVersion = 1;
constexpr uint32_t kHeaderPrefixSize = 192;
constexpr uint32_t kEntrySize = 160;
constexpr uint32_t kMaxNameBytes = 56;
constexpr uint32_t kSectionAlign = 4096;
constexpr int kCores = 3;
constexpr uint32_t kWeightBits = 8;
constexpr uint32_t kActivationBits = 8;

enum class DType : uint32_t { Fp32 = 0, Int8 = 1, Fp16 = 2 };

#pragma pack(push, 1)
struct HeaderPrefix {
  char magic[8];
  uint32_t version;
  uint32_t header_bytes;
  uint32_t n_sections;
  uint32_t flags;
  uint32_t vocab_size;
  uint32_t n_layer;
  uint32_t n_embd;
  uint32_t n_head;
  uint32_t head_size;
  uint32_t ffn_hidden;
  uint32_t n_cores;
  uint32_t weight_bits;
  uint32_t activation_bits;
  uint32_t reserved0;
  uint64_t payload_offset;
  uint64_t payload_bytes;
  uint64_t file_bytes;
  uint64_t table_offset;
  uint64_t meta_offset;
  uint32_t meta_bytes;
  uint32_t entry_bytes;
  uint64_t table_bytes;
  uint8_t meta_sha256[32];
  uint8_t table_sha256[32];
  uint8_t reserved[8];
};

struct SectionEntry {
  char name[kMaxNameBytes];
  uint32_t dtype;
  uint32_t rank;
  uint32_t dims[4];
  uint64_t data_offset;
  uint64_t nbytes;
  uint64_t scale_offset;
  uint64_t scale_nbytes;
  int32_t quant;
  int32_t core;
  uint32_t k_full;
  uint32_t n_full;
  uint8_t sha256[32];
};
#pragma pack(pop)

static_assert(sizeof(HeaderPrefix) == kHeaderPrefixSize, "header prefix layout");
static_assert(sizeof(SectionEntry) == kEntrySize, "section entry layout");

struct ModelDims {
  int vocab_size = 0;
  int n_layer = 0;
  int n_embd = 0;
  int n_head = 0;
  int head_size = 0;
  int ffn_hidden = 0;
};

std::string entry_name(const SectionEntry& entry);
// IEEE-754 binary16 -> binary32, exact.
float half_to_float(uint16_t value);

std::array<uint8_t, 32> sha256(const void* data, size_t size);

// Read-only mmap of the whole container.
class MappedFile {
 public:
  explicit MappedFile(const std::string& path);
  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  const uint8_t* bytes() const { return data_; }
  uint64_t size() const { return size_; }
  const uint8_t* at(uint64_t offset, uint64_t length) const;

 private:
  int fd_ = -1;
  const uint8_t* data_ = nullptr;
  uint64_t size_ = 0;
};

class PackedFile {
 public:
  explicit PackedFile(const std::string& path, bool verify_all_section_checksums = false);

  const HeaderPrefix& header() const { return header_; }
  const ModelDims& dims() const { return dims_; }
  const std::vector<SectionEntry>& entries() const { return entries_; }
  const SectionEntry* find(const std::string& name) const;
  const SectionEntry& require(const std::string& name) const;

  const uint8_t* data(const SectionEntry& entry) const {
    return file_.at(header_.payload_offset + entry.data_offset, entry.nbytes);
  }
  const uint8_t* scales(const SectionEntry& entry) const {
    if (entry.scale_nbytes == 0) return nullptr;
    return file_.at(header_.payload_offset + entry.scale_offset, entry.scale_nbytes);
  }

  const uint8_t* row_pointer(const SectionEntry& entry, int64_t row, int64_t row_bytes) const {
    return file_.at(header_.payload_offset + entry.data_offset + static_cast<uint64_t>(row) *
                    static_cast<uint64_t>(row_bytes), static_cast<uint64_t>(row_bytes));
  }

  const std::string& meta_json() const { return meta_json_; }

  void verify_all_section_checksums() const;

 private:
  void load(bool verify_all_section_checksums);
  void validate_layout();

  std::string path_;
  MappedFile file_;
  HeaderPrefix header_{};
  ModelDims dims_;
  std::vector<SectionEntry> entries_;
  std::unordered_map<std::string, size_t> index_;
  std::string meta_json_;
};

[[noreturn]] void fail(const std::string& message);

}  // namespace r8rk
