// Compact route-prediction lab: frequency, low-rank factorization, and small MLP.
// Reads the binary format written by export_route_dataset.rb.
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

constexpr uint32_t kExperts = 512;
constexpr uint32_t kTopK = 10;
constexpr uint32_t kPrevK = 10;
constexpr uint32_t kBlocks = 48;

struct Example {
  uint32_t token = 0;
  uint16_t block = 0;
  uint8_t turn = 0;
  uint8_t family = 0;
  uint8_t flags = 0;
  uint8_t status = 0;
  std::array<uint16_t, kPrevK> prev{};
  std::array<uint16_t, kTopK> labels{};
};

struct Dataset {
  uint32_t vocab = 0;
  uint32_t blocks = 0;
  uint32_t experts = 0;
  uint32_t top_k = 0;
  uint32_t prev_k = 0;
  std::vector<Example> rows;
};

Dataset readDataset(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  char magic[4];
  in.read(magic, 4);
  if (!in) throw std::runtime_error("truncated header in " + path);
  if (std::memcmp(magic, "RTE1", 4) != 0) throw std::runtime_error("bad magic in " + path);
  uint32_t header[7];
  in.read(reinterpret_cast<char *>(header), sizeof(header));
  if (!in) throw std::runtime_error("truncated header in " + path);
  if (header[0] != 1) throw std::runtime_error("unsupported dataset version in " + path);
  Dataset d;
  d.vocab = header[2];
  d.blocks = header[3];
  d.experts = header[4];
  d.top_k = header[5];
  d.prev_k = header[6];
  if (!d.vocab || d.blocks != kBlocks || d.experts != kExperts || d.top_k != kTopK || d.prev_k != kPrevK)
    throw std::runtime_error("unexpected dataset dimensions");
  const uint64_t expected = 32ull + uint64_t(header[1]) * 52ull;
  in.seekg(0, std::ios::end);
  if (in.tellg() < 0 || uint64_t(in.tellg()) != expected)
    throw std::runtime_error("dataset length does not match row count in " + path);
  in.seekg(32, std::ios::beg);
  d.rows.resize(header[1]);
  for (auto &r : d.rows) {
    uint8_t buf[12];
    in.read(reinterpret_cast<char *>(buf), sizeof(buf));
    std::memcpy(&r.token, buf, 4);
    std::memcpy(&r.block, buf + 4, 2);
    r.turn = buf[6];
    r.family = buf[7];
    r.flags = buf[8];
    r.status = buf[9];
    uint16_t prev[kPrevK], labels[kTopK];
    in.read(reinterpret_cast<char *>(prev), sizeof(prev));
    in.read(reinterpret_cast<char *>(labels), sizeof(labels));
    for (uint32_t i = 0; i < kPrevK; ++i) r.prev[i] = prev[i];
    for (uint32_t i = 0; i < kTopK; ++i) r.labels[i] = labels[i];
    if (r.token >= d.vocab) throw std::runtime_error("token ID outside vocabulary in " + path);
    if (r.block >= d.blocks) throw std::runtime_error("block ID outside dimensions in " + path);
    bool seenLabel[kExperts] = {};
    for (uint16_t e : r.labels) {
      if (e >= d.experts || seenLabel[e]) throw std::runtime_error("invalid or duplicate label in " + path);
      seenLabel[e] = true;
    }
    bool seenPrev[kExperts] = {};
    bool hasPrev = false;
    for (uint16_t e : r.prev) {
      if (e == 0xffff) continue;
      if (e >= d.experts || seenPrev[e]) throw std::runtime_error("invalid or duplicate previous route ID in " + path);
      seenPrev[e] = true;
      hasPrev = true;
    }
    if (bool(r.flags & 1) != hasPrev || (r.flags & ~1u))
      throw std::runtime_error("invalid previous-route flags in " + path);
  }
  if (!in) throw std::runtime_error("truncated " + path);
  return d;
}

struct Metrics {
  struct ByStatus { uint64_t rows = 0, hits = 0, labels = 0, exact = 0; };
  std::array<ByStatus, 4> byStatus{};
  uint64_t rows = 0;
  uint64_t hits = 0;
  uint64_t exact = 0;
  uint64_t labels = 0;
  uint64_t covered = 0;
  void add(const std::array<uint16_t, kTopK> &pred, const Example &r, bool cover) {
    bool hit[kExperts] = {};
    for (uint16_t e : pred) hit[e] = true;
    uint32_t count = 0;
    for (uint16_t e : r.labels) count += hit[e] ? 1 : 0;
    rows += 1;
    hits += count;
    labels += kTopK;
    exact += (count == kTopK) ? 1 : 0;
    covered += cover ? 1 : 0;
    if (r.status < byStatus.size()) {
      auto &s = byStatus[r.status]; s.rows += 1; s.hits += count; s.labels += kTopK;
      s.exact += (count == kTopK) ? 1 : 0;
    }
  }
  double recall() const { return labels ? double(hits) / double(labels) : 0.0; }
  double exactRate() const { return rows ? double(exact) / double(rows) : 0.0; }
  double coverage() const { return rows ? double(covered) / double(rows) : 0.0; }
};

std::array<uint16_t, kTopK> topKFromScores(const float *scores, uint32_t n) {
  std::array<uint16_t, kTopK> out{};
  std::vector<uint16_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + kTopK, idx.end(), [&](uint16_t a, uint16_t b) {
    return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
  });
  for (uint32_t i = 0; i < kTopK; ++i) out[i] = idx[i];
  return out;
}

// ---------------- Frequency / popularity baseline ----------------

struct FrequencyModel {
  std::vector<std::array<uint32_t, kExperts>> popularity;
  std::unordered_map<uint64_t, std::array<uint32_t, kExperts>> tokenCounts;
  std::unordered_set<uint64_t> seenTokens;

  void train(const Dataset &d) {
    popularity.assign(d.blocks, {});
    for (const auto &r : d.rows) {
      for (uint16_t e : r.labels) popularity[r.block][e] += 1;
      uint64_t key = (uint64_t(r.block) << 32) | r.token;
      auto &counts = tokenCounts[key];
      for (uint16_t e : r.labels) counts[e] += 1;
      seenTokens.insert(key);
    }
  }

  std::array<uint16_t, kTopK> predict(const Example &r, bool &covered) const {
    uint64_t key = (uint64_t(r.block) << 32) | r.token;
    auto it = tokenCounts.find(key);
    covered = it != tokenCounts.end();
    const auto &counts = covered ? it->second : popularity[r.block];
    std::vector<uint16_t> idx(kExperts);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + kTopK, idx.end(), [&](uint16_t a, uint16_t b) {
      return counts[a] > counts[b] || (counts[a] == counts[b] && a < b);
    });
    std::array<uint16_t, kTopK> out{};
    for (uint32_t i = 0; i < kTopK; ++i) out[i] = idx[i];
    return out;
  }

  Metrics evaluate(const Dataset &d) const {
    Metrics m;
    for (const auto &r : d.rows) {
      bool covered = false;
      auto pred = predict(r, covered);
      m.add(pred, r, covered);
    }
    return m;
  }
};

// ---------------- Low-rank factorization ----------------


uint64_t checksum64(const std::vector<uint8_t> &data) {
  uint64_t h = 14695981039346656037ull;
  for (uint8_t b : data) { h ^= b; h *= 1099511628211ull; }
  return h;
}
void appendU32(std::vector<uint8_t> &out, uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) out.push_back(uint8_t(v >> (8 * i)));
}
void appendU64(std::vector<uint8_t> &out, uint64_t v) {
  for (unsigned i = 0; i < 8; ++i) out.push_back(uint8_t(v >> (8 * i)));
}
uint32_t takeU32(const std::vector<uint8_t> &data, size_t &pos) {
  if (pos + 4 > data.size()) throw std::runtime_error("truncated lowrank checkpoint header");
  uint32_t v = 0; for (unsigned i = 0; i < 4; ++i) v |= uint32_t(data[pos++]) << (8 * i);
  return v;
}
uint64_t takeU64(const std::vector<uint8_t> &data, size_t &pos) {
  if (pos + 8 > data.size()) throw std::runtime_error("truncated lowrank checkpoint header");
  uint64_t v = 0; for (unsigned i = 0; i < 8; ++i) v |= uint64_t(data[pos++]) << (8 * i);
  return v;
}

struct LowRankModel {
  uint32_t rank = 16;
  std::vector<float> tokenEmb;   // vocab * rank
  std::vector<float> expertEmb;  // blocks * experts * rank
  std::vector<float> prevEmb;    // experts * rank
  std::vector<float> bias;       // blocks * experts

  void init(const Dataset &d, const FrequencyModel &freq, uint32_t r, uint64_t seed) {
    rank = r;
    tokenEmb.assign(size_t(d.vocab) * rank, 0.0f);
    expertEmb.assign(size_t(d.blocks) * d.experts * rank, 0.0f);
    prevEmb.assign(size_t(d.experts) * rank, 0.0f);
    bias.assign(size_t(d.blocks) * d.experts, 0.0f);
    std::mt19937 rng(seed);
    std::normal_distribution<float> n(0.0f, 0.01f);
    for (auto &v : tokenEmb) v = n(rng);
    for (auto &v : expertEmb) v = n(rng);
    for (auto &v : prevEmb) v = n(rng);
    for (uint32_t b = 0; b < d.blocks; ++b) {
      double mean = 0;
      for (uint32_t e = 0; e < d.experts; ++e) mean += std::log1p(double(freq.popularity[b][e]));
      mean /= d.experts;
      for (uint32_t e = 0; e < d.experts; ++e)
        bias[size_t(b) * d.experts + e] = float(std::log1p(double(freq.popularity[b][e])) - mean);
    }
  }

  void forward(const Example &r, float *logits, float *tokenVec, float *prevVec) const {
    const float *te = tokenEmb.data() + size_t(r.token) * rank;
    std::fill(prevVec, prevVec + rank, 0.0f);
    uint32_t prevCount = 0;
    if (r.flags & 1) {
      for (uint16_t s : r.prev) {
        if (s >= kExperts) continue;
        const float *pe = prevEmb.data() + size_t(s) * rank;
        for (uint32_t k = 0; k < rank; ++k) prevVec[k] += pe[k];
        prevCount += 1;
      }
      if (prevCount) for (uint32_t k = 0; k < rank; ++k) prevVec[k] /= float(prevCount);
    }
    for (uint32_t k = 0; k < rank; ++k) tokenVec[k] = te[k] + prevVec[k];
    const float *we = expertEmb.data() + size_t(r.block) * kExperts * rank;
    const float *bb = bias.data() + size_t(r.block) * kExperts;
    for (uint32_t e = 0; e < kExperts; ++e) {
      float s = bb[e];
      const float *w = we + size_t(e) * rank;
      for (uint32_t k = 0; k < rank; ++k) s += tokenVec[k] * w[k];
      logits[e] = s;
    }
  }

  std::array<uint16_t, kTopK> predict(const Example &r) const {
    float logits[kExperts], tv[128], pv[128];
    forward(r, logits, tv, pv);
    return topKFromScores(logits, kExperts);
  }

  void save(const std::string &path, const Dataset &d) const {
    std::vector<uint8_t> payload;
    auto appendFloats = [&](const std::vector<float> &v) {
      for (float f : v) {
        if (!std::isfinite(f)) throw std::runtime_error("refusing non-finite checkpoint parameter");
        uint32_t bits; std::memcpy(&bits, &f, sizeof(bits)); appendU32(payload, bits);
      }
    };
    appendFloats(tokenEmb); appendFloats(expertEmb); appendFloats(prevEmb); appendFloats(bias);
    std::vector<uint8_t> file{'L','R','K','1'};
    appendU32(file, 1); appendU32(file, d.vocab); appendU32(file, d.blocks);
    appendU32(file, d.experts); appendU32(file, d.top_k); appendU32(file, d.prev_k);
    appendU32(file, rank); appendU32(file, uint32_t(tokenEmb.size()));
    appendU32(file, uint32_t(expertEmb.size())); appendU32(file, uint32_t(prevEmb.size()));
    appendU32(file, uint32_t(bias.size())); appendU64(file, checksum64(payload));
    file.insert(file.end(), payload.begin(), payload.end());
    const std::string tmp = path + ".tmp";
    { std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out) throw std::runtime_error("cannot create checkpoint " + tmp);
      out.write(reinterpret_cast<const char *>(file.data()), std::streamsize(file.size()));
      out.flush(); if (!out) throw std::runtime_error("failed writing checkpoint " + tmp); }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
      std::remove(tmp.c_str()); throw std::runtime_error("cannot atomically install checkpoint " + path);
    }
  }

  static LowRankModel load(const std::string &path, const Dataset &d) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open checkpoint " + path);
    auto end = in.tellg();
    if (end < 56) throw std::runtime_error("truncated lowrank checkpoint");
    std::vector<uint8_t> file(static_cast<size_t>(end), uint8_t{}); in.seekg(0); in.read(reinterpret_cast<char *>(file.data()), end);
    if (!in) throw std::runtime_error("truncated lowrank checkpoint");
    if (std::memcmp(file.data(), "LRK1", 4) != 0) throw std::runtime_error("bad lowrank checkpoint magic");
    size_t pos = 4;
    uint32_t version=takeU32(file,pos), vocab=takeU32(file,pos), blocks=takeU32(file,pos);
    uint32_t experts=takeU32(file,pos), topk=takeU32(file,pos), prevk=takeU32(file,pos);
    uint32_t rank=takeU32(file,pos), nt=takeU32(file,pos), ne=takeU32(file,pos);
    uint32_t np=takeU32(file,pos), nb=takeU32(file,pos); uint64_t checksum=takeU64(file,pos);
    if (version != 1) throw std::runtime_error("unsupported lowrank checkpoint version");
    if (vocab != d.vocab || blocks != d.blocks || experts != d.experts || topk != d.top_k || prevk != d.prev_k)
      throw std::runtime_error("lowrank checkpoint dataset dimensions mismatch");
    if (!rank || rank > 128 || nt != size_t(vocab)*rank || ne != size_t(blocks)*experts*rank ||
        np != size_t(experts)*rank || nb != size_t(blocks)*experts)
      throw std::runtime_error("invalid lowrank checkpoint parameter dimensions");
    const size_t payloadBytes = size_t(nt + ne + np + nb) * sizeof(float);
    if (file.size() != pos + payloadBytes) throw std::runtime_error("lowrank checkpoint length mismatch");
    std::vector<uint8_t> payload(file.begin()+pos,file.end());
    if (checksum64(payload) != checksum) throw std::runtime_error("lowrank checkpoint checksum mismatch");
    LowRankModel m; m.rank=rank;
    size_t cursor=pos;
    auto readFloats = [&](std::vector<float> &v, uint32_t n) {
      v.resize(n);
      for (float &f : v) { uint32_t bits=takeU32(file,cursor); std::memcpy(&f,&bits,sizeof(f));
        if (!std::isfinite(f)) throw std::runtime_error("non-finite lowrank checkpoint parameter"); }
    };
    readFloats(m.tokenEmb,nt); readFloats(m.expertEmb,ne); readFloats(m.prevEmb,np); readFloats(m.bias,nb);
    return m;
  }
};

// ---------------- Small MLP ----------------

struct MlpModel {
  uint32_t tokenDim = 32, blockDim = 8, prevDim = 8, hidden = 64;
  std::vector<float> tokenEmb;  // vocab * tokenDim
  std::vector<float> blockEmb;  // blocks * blockDim
  std::vector<float> prevEmb;   // experts * prevDim
  std::vector<float> noPrev;    // prevDim
  std::vector<float> w1;        // blocks * hidden * inputDim
  std::vector<float> b1;        // blocks * hidden
  std::vector<float> w2;        // blocks * experts * hidden
  std::vector<float> b2;        // blocks * experts
  uint32_t inputDim() const { return tokenDim + blockDim + prevDim; }

  void init(const Dataset &d, const FrequencyModel &freq, uint64_t seed) {
    tokenEmb.assign(size_t(d.vocab) * tokenDim, 0.0f);
    blockEmb.assign(size_t(d.blocks) * blockDim, 0.0f);
    prevEmb.assign(size_t(d.experts) * prevDim, 0.0f);
    noPrev.assign(prevDim, 0.0f);
    w1.assign(size_t(d.blocks) * hidden * inputDim(), 0.0f);
    b1.assign(size_t(d.blocks) * hidden, 0.0f);
    w2.assign(size_t(d.blocks) * d.experts * hidden, 0.0f);
    b2.assign(size_t(d.blocks) * d.experts, 0.0f);
    std::mt19937 rng(seed);
    std::normal_distribution<float> small(0.0f, 0.01f);
    for (auto &v : tokenEmb) v = small(rng);
    for (auto &v : blockEmb) v = small(rng);
    for (auto &v : prevEmb) v = small(rng);
    for (auto &v : noPrev) v = small(rng);
    std::normal_distribution<float> he1(0.0f, std::sqrt(2.0f / float(inputDim())));
    std::normal_distribution<float> he2(0.0f, std::sqrt(2.0f / float(hidden)));
    for (auto &v : w1) v = he1(rng);
    for (auto &v : w2) v = he2(rng);
    for (uint32_t b = 0; b < d.blocks; ++b) {
      double mean = 0;
      for (uint32_t e = 0; e < d.experts; ++e) mean += std::log1p(double(freq.popularity[b][e]));
      mean /= d.experts;
      for (uint32_t e = 0; e < d.experts; ++e)
        b2[size_t(b) * d.experts + e] = float(std::log1p(double(freq.popularity[b][e])) - mean);
    }
  }

  void forward(const Example &r, float *logits, float *x, float *h) const {
    const float *te = tokenEmb.data() + size_t(r.token) * tokenDim;
    const float *be = blockEmb.data() + size_t(r.block) * blockDim;
    std::copy(te, te + tokenDim, x);
    std::copy(be, be + blockDim, x + tokenDim);
    float *pv = x + tokenDim + blockDim;
    std::fill(pv, pv + prevDim, 0.0f);
    uint32_t prevCount = 0;
    if (r.flags & 1) {
      for (uint16_t s : r.prev) {
        if (s >= kExperts) continue;
        const float *pe = prevEmb.data() + size_t(s) * prevDim;
        for (uint32_t k = 0; k < prevDim; ++k) pv[k] += pe[k];
        prevCount += 1;
      }
      if (prevCount) for (uint32_t k = 0; k < prevDim; ++k) pv[k] /= float(prevCount);
    } else {
      std::copy(noPrev.begin(), noPrev.end(), pv);
    }
    const float *w1b = w1.data() + size_t(r.block) * hidden * inputDim();
    const float *b1b = b1.data() + size_t(r.block) * hidden;
    for (uint32_t j = 0; j < hidden; ++j) {
      float s = b1b[j];
      const float *w = w1b + size_t(j) * inputDim();
      for (uint32_t k = 0; k < inputDim(); ++k) s += w[k] * x[k];
      h[j] = s > 0 ? s : 0.0f;
    }
    const float *w2b = w2.data() + size_t(r.block) * kExperts * hidden;
    const float *b2b = b2.data() + size_t(r.block) * kExperts;
    for (uint32_t e = 0; e < kExperts; ++e) {
      float s = b2b[e];
      const float *w = w2b + size_t(e) * hidden;
      for (uint32_t j = 0; j < hidden; ++j) s += w[j] * h[j];
      logits[e] = s;
    }
  }

  std::array<uint16_t, kTopK> predict(const Example &r) const {
    float logits[kExperts], x[64], h[128];
    forward(r, logits, x, h);
    return topKFromScores(logits, kExperts);
  }
};

// ---------------- Training helpers ----------------

struct AdamRow {
  std::vector<float> m, v;
  void init(size_t n) { m.assign(n, 0.0f); v.assign(n, 0.0f); }
  void stepAt(float *p, const float *g, size_t offset, size_t n, float lr, uint64_t t, float wd) {
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    const float c1 = 1.0f - std::pow(b1, float(t));
    const float c2 = 1.0f - std::pow(b2, float(t));
    float *mm = m.data() + offset;
    float *vv = v.data() + offset;
    for (size_t i = 0; i < n; ++i) {
      float grad = g[i] + wd * p[i];
      mm[i] = b1 * mm[i] + (1 - b1) * grad;
      vv[i] = b2 * vv[i] + (1 - b2) * grad * grad;
      p[i] -= lr * (mm[i] / c1) / (std::sqrt(vv[i] / c2) + eps);
    }
  }
  void step(float *p, const float *g, size_t n, float lr, uint64_t t, float wd) {
    stepAt(p, g, 0, n, lr, t, wd);
  }
};

void softmaxTarget(const float *logits, const std::array<uint16_t, kTopK> &labels, float *p, float &loss) {
  float maxLogit = -std::numeric_limits<float>::infinity();
  for (uint32_t e = 0; e < kExperts; ++e) maxLogit = std::max(maxLogit, logits[e]);
  float sum = 0;
  for (uint32_t e = 0; e < kExperts; ++e) { p[e] = std::exp(logits[e] - maxLogit); sum += p[e]; }
  const float inv = 1.0f / sum;
  for (uint32_t e = 0; e < kExperts; ++e) p[e] *= inv;
  loss = 0;
  for (uint16_t e : labels) loss -= std::log(std::max(p[e], 1e-12f)) / float(kTopK);
}

// Train low-rank with per-example Adam. Returns best validation recall and restores best params.
Metrics trainLowRank(const Dataset &train, const Dataset &valid, const FrequencyModel &freq,
                     const Dataset &test, Metrics &testMetrics, uint32_t rank, uint32_t epochs, float lr, uint64_t seed, bool verbose, const std::string &checkpointPath) {
  if (rank == 0 || rank > 128) throw std::runtime_error("lowrank rank must be in 1..128");
  LowRankModel m;
  m.init(train, freq, rank, seed);
  std::vector<AdamRow> adam(4);
  adam[0].init(m.tokenEmb.size());
  adam[1].init(m.expertEmb.size());
  adam[2].init(m.prevEmb.size());
  adam[3].init(m.bias.size());
  auto best = m;
  Metrics bestMetrics;
  uint64_t step = 0;
  uint32_t stale = 0;
  std::vector<float> dExp(size_t(kExperts) * rank), dBias(kExperts), dToken(rank), dPrev(rank);
  for (uint32_t epoch = 0; epoch < epochs; ++epoch) {
    std::vector<uint32_t> order(train.rows.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(seed + epoch);
    std::shuffle(order.begin(), order.end(), rng);
    double totalLoss = 0;
    for (uint32_t idx : order) {
      const Example &r = train.rows[idx];
      float logits[kExperts], p[kExperts], tv[128], pv[128];
      m.forward(r, logits, tv, pv);
      float loss = 0;
      softmaxTarget(logits, r.labels, p, loss);
      totalLoss += loss;
      bool positive[kExperts] = {};
      for (uint16_t e : r.labels) positive[e] = true;
      float g[kExperts];
      for (uint32_t e = 0; e < kExperts; ++e)
        g[e] = p[e] - (positive[e] ? 1.0f / float(kTopK) : 0.0f);

      float *we = m.expertEmb.data() + size_t(r.block) * kExperts * rank;
      float *bb = m.bias.data() + size_t(r.block) * kExperts;
      std::fill(dExp.begin(), dExp.end(), 0.0f);
      std::fill(dBias.begin(), dBias.end(), 0.0f);
      std::fill(dToken.begin(), dToken.end(), 0.0f);
      std::fill(dPrev.begin(), dPrev.end(), 0.0f);
      for (uint32_t e = 0; e < kExperts; ++e) {
        dBias[e] = g[e];
        float *de = dExp.data() + size_t(e) * rank;
        for (uint32_t k = 0; k < rank; ++k) de[k] = g[e] * tv[k];
        const float *w = we + size_t(e) * rank;
        for (uint32_t k = 0; k < rank; ++k) dToken[k] += g[e] * w[k];
      }
      uint32_t prevCount = 0;
      if (r.flags & 1)
        for (uint16_t s : r.prev) if (s < kExperts) ++prevCount;
      if (prevCount)
        for (uint32_t k = 0; k < rank; ++k) dPrev[k] = dToken[k] / float(prevCount);

      ++step;
      adam[0].stepAt(m.tokenEmb.data() + size_t(r.token) * rank, dToken.data(),
                     size_t(r.token) * rank, rank, lr, step, 0.0f);
      adam[1].stepAt(we, dExp.data(), size_t(r.block) * kExperts * rank,
                     size_t(kExperts) * rank, lr, step, 1e-5f);
      adam[3].stepAt(bb, dBias.data(), size_t(r.block) * kExperts, kExperts, lr, step, 1e-5f);
      if (prevCount) {
        for (uint16_t s : r.prev) {
          if (s >= kExperts) continue;
          adam[2].stepAt(m.prevEmb.data() + size_t(s) * rank, dPrev.data(),
                         size_t(s) * rank, rank, lr, step, 0.0f);
        }
      }
    }
    Metrics vm;
    for (const auto &r : valid.rows) vm.add(m.predict(r), r, true);
    if (verbose)
      std::cerr << "lowrank epoch=" << epoch << " loss=" << totalLoss / train.rows.size()
                << " valid_recall=" << vm.recall() << "\n";
    if (vm.recall() > bestMetrics.recall()) {
      bestMetrics = vm;
      best = m;
      stale = 0;
    } else if (++stale >= 5) {
      break;
    }
  }
  m = std::move(best);
  if (!checkpointPath.empty()) {
    m.save(checkpointPath, train);
    LowRankModel restored = LowRankModel::load(checkpointPath, valid);
    for (const auto &r : valid.rows)
      if (m.predict(r) != restored.predict(r)) throw std::runtime_error("checkpoint round-trip changed predictions");
    m = std::move(restored);
  }
  for (const auto &r : test.rows) testMetrics.add(m.predict(r), r, true);
  return bestMetrics;
}

// Train MLP with per-example Adam.
Metrics trainMlp(const Dataset &train, const Dataset &valid, const FrequencyModel &freq,
                 const Dataset &test, Metrics &testMetrics, uint32_t epochs, float lr, uint64_t seed, bool verbose) {
  MlpModel m;
  m.init(train, freq, seed);
  std::vector<AdamRow> adam(8);
  adam[0].init(m.tokenEmb.size());
  adam[1].init(m.blockEmb.size());
  adam[2].init(m.prevEmb.size());
  adam[3].init(m.noPrev.size());
  adam[4].init(m.w1.size());
  adam[5].init(m.b1.size());
  adam[6].init(m.w2.size());
  adam[7].init(m.b2.size());
  auto best = m;
  Metrics bestMetrics;
  uint64_t step = 0;
  uint32_t stale = 0;
  const uint32_t inDim = m.inputDim();
  std::vector<float> gw2(size_t(kExperts) * m.hidden), gb2(kExperts);
  std::vector<float> gw1(size_t(m.hidden) * inDim), gb1(m.hidden);
  std::vector<float> dx(inDim), dToken(m.tokenDim), dBlock(m.blockDim);
  std::vector<float> dPrev(m.prevDim), dNoPrev(m.prevDim);
  for (uint32_t epoch = 0; epoch < epochs; ++epoch) {
    std::vector<uint32_t> order(train.rows.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(seed + epoch);
    std::shuffle(order.begin(), order.end(), rng);
    double totalLoss = 0;
    for (uint32_t idx : order) {
      const Example &r = train.rows[idx];
      float logits[kExperts], p[kExperts], x[64], h[128];
      m.forward(r, logits, x, h);
      float loss = 0;
      softmaxTarget(logits, r.labels, p, loss);
      totalLoss += loss;
      bool positive[kExperts] = {};
      for (uint16_t e : r.labels) positive[e] = true;
      float g[kExperts];
      for (uint32_t e = 0; e < kExperts; ++e)
        g[e] = p[e] - (positive[e] ? 1.0f / float(kTopK) : 0.0f);

      float *w2b = m.w2.data() + size_t(r.block) * kExperts * m.hidden;
      float *b2b = m.b2.data() + size_t(r.block) * kExperts;
      std::fill(gw2.begin(), gw2.end(), 0.0f);
      std::fill(gb2.begin(), gb2.end(), 0.0f);
      for (uint32_t e = 0; e < kExperts; ++e) {
        gb2[e] = g[e];
        float *w = gw2.data() + size_t(e) * m.hidden;
        for (uint32_t j = 0; j < m.hidden; ++j) w[j] = g[e] * h[j];
      }
      float dh[128] = {};
      for (uint32_t e = 0; e < kExperts; ++e) {
        const float *w = w2b + size_t(e) * m.hidden;
        for (uint32_t j = 0; j < m.hidden; ++j) dh[j] += g[e] * w[j];
      }
      float *w1b = m.w1.data() + size_t(r.block) * m.hidden * inDim;
      float *b1b = m.b1.data() + size_t(r.block) * m.hidden;
      for (uint32_t j = 0; j < m.hidden; ++j) if (h[j] <= 0) dh[j] = 0;
      std::fill(gw1.begin(), gw1.end(), 0.0f);
      std::fill(gb1.begin(), gb1.end(), 0.0f);
      for (uint32_t j = 0; j < m.hidden; ++j) {
        gb1[j] = dh[j];
        float *w = gw1.data() + size_t(j) * inDim;
        for (uint32_t k = 0; k < inDim; ++k) w[k] = dh[j] * x[k];
      }
      std::fill(dx.begin(), dx.end(), 0.0f);
      for (uint32_t j = 0; j < m.hidden; ++j) {
        const float *w = w1b + size_t(j) * inDim;
        for (uint32_t k = 0; k < inDim; ++k) dx[k] += dh[j] * w[k];
      }
      for (uint32_t k = 0; k < m.tokenDim; ++k) dToken[k] = dx[k];
      for (uint32_t k = 0; k < m.blockDim; ++k) dBlock[k] = dx[m.tokenDim + k];
      uint32_t prevCount = 0;
      if (r.flags & 1)
        for (uint16_t s : r.prev) if (s < kExperts) ++prevCount;
      if (prevCount) {
        for (uint32_t k = 0; k < m.prevDim; ++k)
          dPrev[k] = dx[m.tokenDim + m.blockDim + k] / float(prevCount);
        for (uint32_t k = 0; k < m.prevDim; ++k)
          dNoPrev[k] = 0.0f;
      } else {
        for (uint32_t k = 0; k < m.prevDim; ++k) dPrev[k] = 0.0f;
        for (uint32_t k = 0; k < m.prevDim; ++k)
          dNoPrev[k] = dx[m.tokenDim + m.blockDim + k];
      }

      ++step;
      adam[0].stepAt(m.tokenEmb.data() + size_t(r.token) * m.tokenDim, dToken.data(),
                     size_t(r.token) * m.tokenDim, m.tokenDim, lr, step, 0.0f);
      adam[1].stepAt(m.blockEmb.data() + size_t(r.block) * m.blockDim, dBlock.data(),
                     size_t(r.block) * m.blockDim, m.blockDim, lr, step, 0.0f);
      if (prevCount) {
        for (uint16_t s : r.prev) {
          if (s >= kExperts) continue;
          adam[2].stepAt(m.prevEmb.data() + size_t(s) * m.prevDim, dPrev.data(),
                         size_t(s) * m.prevDim, m.prevDim, lr, step, 0.0f);
        }
      } else {
        adam[3].step(m.noPrev.data(), dNoPrev.data(), m.noPrev.size(), lr, step, 0.0f);
      }
      adam[4].stepAt(w1b, gw1.data(), size_t(r.block) * m.hidden * inDim,
                     size_t(m.hidden) * inDim, lr, step, 1e-4f);
      adam[5].stepAt(b1b, gb1.data(), size_t(r.block) * m.hidden, m.hidden, lr, step, 1e-4f);
      adam[6].stepAt(w2b, gw2.data(), size_t(r.block) * kExperts * m.hidden,
                     size_t(kExperts) * m.hidden, lr, step, 1e-4f);
      adam[7].stepAt(b2b, gb2.data(), size_t(r.block) * kExperts, kExperts, lr, step, 1e-4f);
    }
    Metrics vm;
    for (const auto &r : valid.rows) vm.add(m.predict(r), r, true);
    if (verbose)
      std::cerr << "mlp epoch=" << epoch << " loss=" << totalLoss / train.rows.size()
                << " valid_recall=" << vm.recall() << "\n";
    if (vm.recall() > bestMetrics.recall()) {
      bestMetrics = vm;
      best = m;
      stale = 0;
    } else if (++stale >= 5) {
      break;
    }
  }
  m = std::move(best);
  for (const auto &r : test.rows) testMetrics.add(m.predict(r), r, true);
  return bestMetrics;
}

int benchmarkCheckpoint(const std::string &checkpoint, const std::string &datasetPath, uint32_t repeats) {
  Dataset d = readDataset(datasetPath);
  LowRankModel m = LowRankModel::load(checkpoint, d);
  if (d.rows.empty() || repeats == 0) throw std::runtime_error("benchmark requires rows and repetitions");
  volatile uint64_t sink = 0;
  const size_t warm = std::min<size_t>(1000, d.rows.size());
  for (size_t i = 0; i < warm; ++i) sink += m.predict(d.rows[i])[i % kTopK];
  auto start = std::chrono::steady_clock::now();
  for (uint32_t rep = 0; rep < repeats; ++rep)
    for (const auto &r : d.rows) sink += m.predict(r)[sink % kTopK];
  auto stop = std::chrono::steady_clock::now();
  uint64_t predictions = uint64_t(d.rows.size()) * repeats;
  double elapsedNs = std::chrono::duration<double, std::nano>(stop-start).count();
  std::ifstream f(checkpoint, std::ios::binary | std::ios::ate);
  std::cout << "{\"model\":\"lowrank_checkpoint\",\"rows_per_repeat\":" << d.rows.size()
            << ",\"repeats\":" << repeats << ",\"predictions\":" << predictions
            << ",\"elapsed_ns\":" << uint64_t(elapsedNs)
            << ",\"ns_per_prediction\":" << elapsedNs/predictions
            << ",\"checkpoint_bytes\":" << f.tellg()
            << ",\"sink\":" << sink << "}\n";
  return 0;
}

void printMetrics(const std::string &name, const Metrics &m, const Dataset &) {
  std::cout << "{\"model\":\"" << name << "\",\"rows\":" << m.rows
            << ",\"recall\":" << m.recall() << ",\"exact\":" << m.exactRate()
            << ",\"coverage\":" << m.coverage() << ",\"by_status\":{";
  static const char *names[] = {"anchor", "accepted", "rejected", "verified_unused"};
  for (size_t i = 0; i < m.byStatus.size(); ++i) {
    const auto &v = m.byStatus[i]; if (i) std::cout << ',';
    std::cout << "\"" << names[i] << "\":{\"rows\":" << v.rows << ",\"recall\":" << (v.labels ? double(v.hits)/v.labels : 0.0) << ",\"exact\":" << (v.rows ? double(v.exact)/v.rows : 0.0) << "}";
  }
  std::cout << "}}\n";
}

} // namespace

int main(int argc, char **argv) {
  if (argc >= 4 && std::string(argv[1]) == "--bench-checkpoint") {
    try { return benchmarkCheckpoint(argv[2], argv[3], argc > 4 ? std::stoul(argv[4]) : 5); }
    catch (const std::exception &e) { std::cerr << "route_model_lab: " << e.what() << "\n"; return 1; }
  }
  if (argc < 5) {
    std::cerr << "usage: route_model_lab TRAIN.bin VALID.bin TEST.bin MODE [epochs] [rank] [lr] [--save-checkpoint FILE]\n";
    std::cerr << "       route_model_lab --bench-checkpoint FILE DATASET.bin [repeats]\n";
    return 2;
  }
  try {
    Dataset train = readDataset(argv[1]);
    Dataset valid = readDataset(argv[2]);
    Dataset test;
    if (std::string(argv[3]) != "-") test = readDataset(argv[3]);
    std::string mode = argv[4];
    uint32_t epochs = argc > 5 ? std::stoul(argv[5]) : 20;
    uint32_t rank = argc > 6 ? std::stoul(argv[6]) : 16;
    float lr = argc > 7 ? std::stof(argv[7]) : 0.003f;
    std::cerr << "train=" << train.rows.size() << " valid=" << valid.rows.size()
              << " vocab=" << train.vocab << " mode=" << mode << "\n";
    FrequencyModel freq;
    freq.train(train);
    if (mode == "frequency" || mode == "popularity") {
      FrequencyModel model = freq;
      if (mode == "popularity") model.tokenCounts.clear();
      printMetrics(mode + "_validation", model.evaluate(valid), valid);
      printMetrics(mode + "_test", model.evaluate(test), test);
    } else if (mode == "lowrank") {
      Metrics testMetrics;
      std::string checkpointPath;
      if (argc > 8) {
        if (std::string(argv[8]) != "--save-checkpoint" || argc != 10) throw std::runtime_error("expected --save-checkpoint FILE");
        checkpointPath = argv[9];
      }
      auto metrics = trainLowRank(train, valid, freq, test, testMetrics, rank, epochs, lr, 1, true, checkpointPath);
      printMetrics("lowrank_validation", metrics, valid);
      if (!test.rows.empty()) printMetrics("lowrank_test", testMetrics, test);
    } else if (mode == "mlp") {
      Metrics testMetrics;
      auto metrics = trainMlp(train, valid, freq, test, testMetrics, epochs, lr, 1, true);
      printMetrics("mlp_validation", metrics, valid);
      if (!test.rows.empty()) printMetrics("mlp_test", testMetrics, test);
    } else {
      std::cerr << "unknown mode\n";
      return 2;
    }
  } catch (const std::exception &e) {
    std::cerr << "route_model_lab: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
