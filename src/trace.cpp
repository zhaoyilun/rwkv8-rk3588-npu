#include "trace.hpp"

#include <cmath>
#include <cstring>
#include <sstream>

#include "engine.hpp"  // m2::matrix_name

namespace m3 {
namespace {

void write_log(std::FILE* log, const std::string& line) {
  if (log != nullptr) {
    std::fwrite(line.data(), 1, line.size(), log);
    std::fputc('\n', log);
  }
}

std::string record_label(const TraceRecord& r) {
  std::ostringstream out;
  out << "step=" << r.step << " layer=" << r.layer
      << " matrix=" << m2::matrix_name(r.matrix) << " K=" << r.K << " N=" << r.N;
  return out.str();
}

}  // namespace

TraceReader::~TraceReader() {
  if (stream_ != nullptr) std::fclose(stream_);
}

bool TraceReader::open(const std::string& path, std::string* error) {
  stream_ = std::fopen(path.c_str(), "rb");
  if (stream_ == nullptr) {
    if (error != nullptr) *error = "cannot open trace: " + path;
    return false;
  }
  char magic[4] = {0, 0, 0, 0};
  uint32_t version = 0;
  uint32_t reserved = 0;
  if (std::fread(magic, 1, 4, stream_) != 4 ||
      std::fread(&version, sizeof(version), 1, stream_) != 1 ||
      std::fread(&count_, sizeof(count_), 1, stream_) != 1 ||
      std::fread(&reserved, sizeof(reserved), 1, stream_) != 1) {
    if (error != nullptr) *error = "truncated trace header";
    return false;
  }
  if (std::memcmp(magic, "R8TR", 4) != 0 || version != 1) {
    if (error != nullptr) *error = "bad trace magic/version";
    return false;
  }
  return true;
}

bool TraceReader::next(TraceRecord* record, std::string* error) {
  if (index_ >= count_) return false;
  int32_t fields[5] = {0, 0, 0, 0, 0};
  if (std::fread(fields, sizeof(fields), 1, stream_) != 1 ||
      std::fread(&record->act_scale, sizeof(record->act_scale), 1, stream_) != 1) {
    if (error != nullptr) *error = "truncated trace record header";
    return false;
  }
  record->step = fields[0];
  record->layer = fields[1];
  record->matrix = fields[2];
  record->K = fields[3];
  record->N = fields[4];
  if (record->K <= 0 || record->N <= 0 || record->matrix < 0 || record->matrix > 6) {
    if (error != nullptr) *error = "bad trace record K/N/matrix";
    return false;
  }
  record->x.resize(static_cast<size_t>(record->K));
  record->qa.resize(static_cast<size_t>(record->K));
  record->acc.resize(static_cast<size_t>(record->N));
  record->wscale.resize(static_cast<size_t>(record->N));
  if (std::fread(record->x.data(), sizeof(float), record->x.size(), stream_) !=
          record->x.size() ||
      std::fread(record->qa.data(), 1, record->qa.size(), stream_) != record->qa.size() ||
      std::fread(record->acc.data(), sizeof(int32_t), record->acc.size(), stream_) !=
          record->acc.size() ||
      std::fread(record->wscale.data(), sizeof(float), record->wscale.size(), stream_) !=
          record->wscale.size()) {
    if (error != nullptr) *error = "truncated trace record payload";
    return false;
  }
  ++index_;
  return true;
}

bool replay_trace(const WeightTable& weights, MatMulBackend* backend,
                  const std::string& trace_path, int limit, bool verbose,
                  std::FILE* log, ReplayStats* stats, std::string* error) {
  if (backend == nullptr) {
    if (error != nullptr) *error = "replay: null backend";
    return false;
  }
  TraceReader reader;
  if (!reader.open(trace_path, error)) return false;
  *stats = ReplayStats{};
  std::printf("[trace] %s records=%u limit=%d\n", trace_path.c_str(), reader.count(),
              limit);

  TraceRecord record;
  std::vector<int8_t> recomputed_qa;
  std::vector<int32_t> pack_acc;
  std::vector<int32_t> npu_acc;
  uint32_t processed = 0;
  while (limit == 0 || processed < static_cast<uint32_t>(limit)) {
    if (!reader.next(&record, error)) {
      if (processed < reader.count()) return false;  // truncated/malformed
      break;
    }
    ++processed;
    ++stats->records;

    int layer = -1;
    int matrix = -1;
    try {
      slot_key(slot_of(record.layer, record.matrix, weights.n_layer()), weights.n_layer(),
               &layer, &matrix);
    } catch (const std::exception& ex) {
      if (error != nullptr) *error = std::string("replay: ") + ex.what();
      return false;
    }
    (void)layer;
    (void)matrix;
    const QuantSlices& q = weights.at(record.layer, record.matrix);
    if (q.K != record.K || q.N != record.N) {
      if (error != nullptr) {
        *error = "replay: trace K/N disagrees with pack at " + record_label(record);
      }
      return false;
    }
    const int matrix_index = record.matrix;

    // (a) pack scales vs trace scales.
    bool wscale_bad = false;
    for (int n = 0; n < record.N; ++n) {
      if (std::memcmp(&record.wscale[size_t(n)], &q.scale[size_t(n)], sizeof(float)) !=
          0) {
        ++stats->wscale_bad_values;
        wscale_bad = true;
      }
    }
    if (wscale_bad) ++stats->wscale_bad_records;

    // (b) platform fp32 activation quantization vs trace qa.
    const float act_scale =
        quantize_activation(record.x.data(), record.K, &recomputed_qa);
    (void)act_scale;
    bool qa_bad = false;
    for (int k = 0; k < record.K; ++k) {
      if (recomputed_qa[size_t(k)] != record.qa[size_t(k)]) {
        ++stats->qa_bad_values;
        qa_bad = true;
      }
    }
    if (qa_bad) ++stats->qa_bad_records;

    // (c) pack self-consistency: exact int32 from M1 native sections, trace qa.
    exact_int32(q, record.qa.data(), &pack_acc);
    int64_t pack_max = 0;
    for (int n = 0; n < record.N; ++n) {
      const int64_t delta = int64_t(pack_acc[size_t(n)]) - int64_t(record.acc[size_t(n)]);
      const int64_t abs_delta = delta < 0 ? -delta : delta;
      if (abs_delta > pack_max) pack_max = abs_delta;
      if (abs_delta != 0) ++stats->pack_bad_values;
    }
    if (pack_max > stats->pack_max_abs_err) stats->pack_max_abs_err = pack_max;
    if (pack_max > stats->per_matrix_pack_max[matrix_index])
      stats->per_matrix_pack_max[matrix_index] = pack_max;
    if (pack_max != 0) ++stats->pack_bad_records;

    // (d) backend (NPU or sim) on the trace qa.
    npu_acc.assign(static_cast<size_t>(record.N), 0);
    if (!backend->run(q.slot, record.qa.data(), npu_acc.data(), error)) return false;
    int64_t npu_max = 0;
    int32_t first_value = 0;
    int32_t first_trace = 0;
    int first_n = -1;
    for (int n = 0; n < record.N; ++n) {
      const int64_t delta = int64_t(npu_acc[size_t(n)]) - int64_t(record.acc[size_t(n)]);
      const int64_t abs_delta = delta < 0 ? -delta : delta;
      if (abs_delta > npu_max) npu_max = abs_delta;
      if (abs_delta != 0) {
        ++stats->npu_bad_values;
        if (first_n < 0) {
          first_n = n;
          first_value = npu_acc[size_t(n)];
          first_trace = record.acc[size_t(n)];
        }
        const int core = n / q.n_sub;
        if (core >= 0 && core < 3 && abs_delta > stats->core_max_abs_err[core])
          stats->core_max_abs_err[core] = abs_delta;
      }
    }
    if (npu_max > stats->npu_max_abs_err) stats->npu_max_abs_err = npu_max;
    if (npu_max > stats->per_matrix_npu_max[matrix_index])
      stats->per_matrix_npu_max[matrix_index] = npu_max;
    if (npu_max != 0) {
      ++stats->npu_bad_records;
      if (stats->first_npu_record < 0) {
        stats->first_npu_record = int(processed - 1);
        stats->first_npu_n = first_n;
        stats->first_npu_value = first_value;
        stats->first_trace_value = first_trace;
      }
    }
    ++stats->per_matrix_records[matrix_index];

    if (verbose && log != nullptr) {
      std::ostringstream line;
      line << "[record] i=" << (processed - 1) << " " << record_label(record)
           << " qa_bad=" << int(qa_bad) << " wscale_bad=" << int(wscale_bad)
           << " pack_max=" << pack_max << " npu_max=" << npu_max;
      write_log(log, line.str());
    }
  }

  std::printf("[trace] records=%u qa_bad=%llu/%llu wscale_bad=%llu/%llu\n",
              stats->records, static_cast<unsigned long long>(stats->qa_bad_records),
              static_cast<unsigned long long>(stats->qa_bad_values),
              static_cast<unsigned long long>(stats->wscale_bad_records),
              static_cast<unsigned long long>(stats->wscale_bad_values));
  std::printf("[trace] pack self-check: bad_records=%llu bad_values=%llu max_abs_err=%lld\n",
              static_cast<unsigned long long>(stats->pack_bad_records),
              static_cast<unsigned long long>(stats->pack_bad_values),
              static_cast<long long>(stats->pack_max_abs_err));
  std::printf(
      "[trace] backend int32: bad_records=%llu bad_values=%llu max_abs_err=%lld "
      "core_max=[%lld,%lld,%lld]\n",
      static_cast<unsigned long long>(stats->npu_bad_records),
      static_cast<unsigned long long>(stats->npu_bad_values),
      static_cast<long long>(stats->npu_max_abs_err),
      static_cast<long long>(stats->core_max_abs_err[0]),
      static_cast<long long>(stats->core_max_abs_err[1]),
      static_cast<long long>(stats->core_max_abs_err[2]));
  if (stats->first_npu_record >= 0) {
    std::printf(
        "[trace] first npu mismatch record=%d n=%d npu=%d trace=%d\n",
        stats->first_npu_record, stats->first_npu_n, stats->first_npu_value,
        stats->first_trace_value);
  }
  for (int matrix = 0; matrix < 7; ++matrix) {
    if (stats->per_matrix_records[matrix] == 0) continue;
    std::printf("[trace] matrix=%-16s records=%lld pack_max=%lld npu_max=%lld\n",
                m2::matrix_name(matrix),
                static_cast<long long>(stats->per_matrix_records[matrix]),
                static_cast<long long>(stats->per_matrix_pack_max[matrix]),
                static_cast<long long>(stats->per_matrix_npu_max[matrix]));
  }
  return true;
}

}  // namespace m3
