#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace m3 {

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

int slot_of(int layer, int matrix, int n_layer) {
  if (matrix == m2::kMatHead) return n_layer * 6;
  if (layer < 0 || layer >= n_layer || matrix < 0 || matrix >= 6) fail("bad matrix slot");
  return layer * 6 + matrix;
}

void slot_key(int slot, int n_layer, int* layer, int* matrix) {
  if (slot == n_layer * 6) {
    *layer = -1;
    *matrix = m2::kMatHead;
    return;
  }
  if (slot < 0 || slot >= n_layer * 6) fail("bad slot index");
  *layer = slot / 6;
  *matrix = slot % 6;
}

float quantize_activation(const float* x, int K, std::vector<int8_t>* qa) {
  qa->resize(static_cast<size_t>(K));
  return quantize_activation_into(x, K, qa->data());
}

float quantize_activation_into(const float* x, int K, int8_t* qa) {
  float amax = 0.0f;
  for (int k = 0; k < K; ++k) {
    const float value = std::fabs(x[k]);
    if (value > amax) amax = value;
  }
  const float act_scale = (amax == 0.0f) ? 1.0f : (amax / 127.0f);
  for (int k = 0; k < K; ++k) {
    float q = std::nearbyintf(x[k] / act_scale);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    qa[k] = static_cast<int8_t>(q);
  }
  return act_scale;
}

void exact_int32_slice(const uint8_t* native, int K, int n_sub, const int8_t* qa,
                       int32_t* acc) {
  const int kb_count = K / 32;
  const int nb_count = n_sub / 32;
  for (int n = 0; n < n_sub; ++n) acc[n] = 0;
  for (int nb = 0; nb < nb_count; ++nb) {
    for (int kb = 0; kb < kb_count; ++kb) {
      const uint8_t* tile = native + (size_t(nb) * size_t(kb_count) + size_t(kb)) * 1024u;
      for (int ns = 0; ns < 32; ++ns) {
        const uint8_t* row = tile + size_t(ns) * 32u;
        int32_t sum = 0;
        for (int ks = 0; ks < 32; ++ks) {
          sum += int32_t(qa[size_t(kb) * 32u + size_t(ks)]) * int32_t(int8_t(row[ks]));
        }
        acc[size_t(nb) * 32u + size_t(ns)] += sum;
      }
    }
  }
}

void exact_int32(const QuantSlices& q, const int8_t* qa, std::vector<int32_t>* acc) {
  acc->assign(static_cast<size_t>(q.N), 0);
  for (int core = 0; core < 3; ++core) {
    exact_int32_slice(q.native[core], q.K, q.n_sub, qa,
                      acc->data() + size_t(core) * size_t(q.n_sub));
  }
}

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) fail(message);
}

}  // namespace

void WeightTable::load(const r8rk::PackedFile& pack, const r8rk::ModelDims& dims) {
  n_layer_ = dims.n_layer;
  const int E = dims.n_embd;
  const int F = dims.ffn_hidden;
  const int V = dims.vocab_size;
  slots_.clear();
  slots_.reserve(static_cast<size_t>(n_layer_) * 6u + 1u);

  for (int layer = 0; layer < n_layer_; ++layer) {
    const std::string p =
        "L" + std::string(layer < 10 ? "0" : "") + std::to_string(layer);
    const std::string bases[6] = {
        p + ".att.receptance.w", p + ".att.key.w",     p + ".att.value.w",
        p + ".att.output.w",     p + ".ffn.key.w",     p + ".ffn.value.w"};
    const int shape_k[6] = {E, E, E, E, E, F};
    const int shape_n[6] = {E, E, E, E, F, E};
    for (int matrix = 0; matrix < 6; ++matrix) {
      QuantSlices q;
      q.layer = layer;
      q.matrix = matrix;
      q.slot = slot_of(layer, matrix, n_layer_);
      q.K = shape_k[matrix];
      q.N = shape_n[matrix];
      if (q.K % 32 != 0 || q.N % 96 != 0) fail(bases[matrix] + ": K/N not 32/96 aligned");
      q.n_sub = q.N / 3;
      q.scale.assign(static_cast<size_t>(q.N), 0.0f);
      for (int core = 0; core < 3; ++core) {
        const std::string name = bases[matrix] + ".c" + std::to_string(core);
        const r8rk::SectionEntry& entry = pack.require(name);
        require(entry.dtype == uint32_t(r8rk::DType::Int8), name + ": not int8");
        require(entry.quant == 1, name + ": not per-channel quantized");
        require(entry.core == core, name + ": wrong core tag");
        require(entry.k_full == uint32_t(q.K) && entry.n_full == uint32_t(q.N),
                name + ": wrong k_full/n_full");
        require(entry.rank == 4, name + ": not rank-4 native");
        require(entry.dims[0] == uint32_t(q.n_sub / 32) &&
                    entry.dims[1] == uint32_t(q.K / 32) && entry.dims[2] == 32 &&
                    entry.dims[3] == 32,
                name + ": not (N_sub/32, K/32, 32, 32)");
        require(uint64_t(entry.nbytes) == uint64_t(q.K) * uint64_t(q.n_sub),
                name + ": unexpected data bytes");
        require(entry.scale_nbytes == uint64_t(q.n_sub) * sizeof(float),
                name + ": unexpected scale bytes");
        q.native[core] = pack.data(entry);
        q.nbytes[core] = entry.nbytes;
        const float* scales = reinterpret_cast<const float*>(pack.scales(entry));
        require(scales != nullptr, name + ": missing scales");
        std::memcpy(q.scale.data() + size_t(core) * size_t(q.n_sub), scales,
                    size_t(q.n_sub) * sizeof(float));
      }
      for (int n = 0; n < q.N; ++n) {
        require(std::isfinite(q.scale[size_t(n)]) && q.scale[size_t(n)] > 0.0f,
                bases[matrix] + ": invalid weight scale");
      }
      slots_.push_back(std::move(q));
    }
  }

  // head.w
  {
    QuantSlices q;
    q.layer = -1;
    q.matrix = m2::kMatHead;
    q.slot = slot_of(-1, m2::kMatHead, n_layer_);
    q.K = E;
    q.N = V;
    if (q.K % 32 != 0 || q.N % 96 != 0) fail("head.w: K/N not 32/96 aligned");
    q.n_sub = q.N / 3;
    q.scale.assign(static_cast<size_t>(q.N), 0.0f);
    for (int core = 0; core < 3; ++core) {
      const std::string name = "head.w.c" + std::to_string(core);
      const r8rk::SectionEntry& entry = pack.require(name);
      require(entry.dtype == uint32_t(r8rk::DType::Int8), name + ": not int8");
      require(entry.quant == 1, name + ": not per-channel quantized");
      require(entry.core == core, name + ": wrong core tag");
      require(entry.k_full == uint32_t(q.K) && entry.n_full == uint32_t(q.N),
              name + ": wrong k_full/n_full");
      require(entry.rank == 4, name + ": not rank-4 native");
      require(entry.dims[0] == uint32_t(q.n_sub / 32) &&
                  entry.dims[1] == uint32_t(q.K / 32) && entry.dims[2] == 32 &&
                  entry.dims[3] == 32,
              name + ": not (N_sub/32, K/32, 32, 32)");
      require(uint64_t(entry.nbytes) == uint64_t(q.K) * uint64_t(q.n_sub),
              name + ": unexpected data bytes");
      require(entry.scale_nbytes == uint64_t(q.n_sub) * sizeof(float),
              name + ": unexpected scale bytes");
      q.native[core] = pack.data(entry);
      q.nbytes[core] = entry.nbytes;
      const float* scales = reinterpret_cast<const float*>(pack.scales(entry));
      require(scales != nullptr, name + ": missing scales");
      std::memcpy(q.scale.data() + size_t(core) * size_t(q.n_sub), scales,
                  size_t(q.n_sub) * sizeof(float));
    }
    for (int n = 0; n < q.N; ++n) {
      require(std::isfinite(q.scale[size_t(n)]) && q.scale[size_t(n)] > 0.0f,
              "head.w: invalid weight scale");
    }
    slots_.push_back(std::move(q));
  }

}

const QuantSlices& WeightTable::at(int layer, int matrix) const {
  return slots_.at(static_cast<size_t>(slot_of(layer, matrix, n_layer_)));
}

}  // namespace m3
