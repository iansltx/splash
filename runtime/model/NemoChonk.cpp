#include "model/NemoChonk.hpp"

#include "StderrLine.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "metal/abi/NemoChonk.h"
#include "metal/abi/QuantFormat.h"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "ops/Embedding.hpp"
#include "ops/ResidentOps.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

namespace splash::model {
namespace {

constexpr uint64_t kAlign = 256;
constexpr uint32_t kMaxDecodeSplits = 32;
constexpr uint32_t kDsaDecodeRowCutoff = 32;
constexpr uint32_t kArgmaxGroups = 32;
// Measured for the APEX-I-Mini MXFP4 NemoChonk pack (36.8 GiB weights): peak
// memory is 42.77 GiB with MTP at 64K on the ANE path (base ~40.5-40.7 GiB).
// The old constants assumed the 49.7 GiB MXFP4 pack and overbooked by 13 GiB.
constexpr uint64_t kBaseBytesGpu = (37ULL << 30) + (512ULL << 20);
constexpr uint64_t kBaseBytesAne = 41ULL << 30;
constexpr uint64_t kAutoContextReserve = 1ULL << 30;

// Bytes one GDP layer devotes to its convolution history and ssm state.
uint64_t convStateBytes(const NemoChonkConfig &config) noexcept {
  const uint64_t convChannels =
      uint64_t{config.ssmHeads} *
      (config.ssmKeyDim + uint64_t{config.householder} * (uint64_t{config.ssmKeyDim} + config.ssmValDim));
  const uint64_t taps = config.ssmConvK > 0 ? uint64_t{config.ssmConvK - 1} : 0;
  return taps * convChannels * sizeof(float);
}

uint64_t ssmStateBytes(const NemoChonkConfig &config) noexcept {
  return uint64_t{config.ssmHeads} * config.ssmValDim * config.ssmKeyDim * sizeof(float);
}

bool envDisables(const char *name) noexcept {
  const char *v = std::getenv(name);
  if (!v || !*v) return false;
  const std::string_view sv(v);
  return sv == "0" || sv == "false" || sv == "off" || sv == "no";
}

uint64_t alignUp(uint64_t v, uint64_t align = kAlign) noexcept {
  return (v + align - 1) & ~(align - 1);
}

uint32_t requireU32(const GgufFile &file, std::string_view key) {
  if (const auto v = file.metadata().integerValue(key)) return static_cast<uint32_t>(*v);
  if (const auto arr = file.numericArray(key)) {
    uint32_t best = 0;
    for (double d : *arr) {
      if (d > 0.0) best = std::max(best, static_cast<uint32_t>(d));
    }
    if (best > 0) return best;
  }
  throw std::runtime_error("missing NemoChonk GGUF key: " + std::string(key));
}

float requireF32(const GgufMetadata &meta, std::string_view key, float fallback) {
  const auto v = meta.floatValue(key);
  return v ? static_cast<float>(*v) : fallback;
}

gguf::TensorRows makeTensorRows(const GgufFile &file, const GgufTensor &t) {
  gguf::TensorRows r;
  r.name = t.name;
  r.type = t.type;
  r.offset = t.offset;
  r.rows = t.rows();
  const GgmlTypeTraits *traits = ggmlTypeTraits(t.type);
  if (!traits) throw std::runtime_error("unsupported ggml type for " + t.name);
  r.rowBytes = (t.columns() / traits->blockElements) * traits->blockBytes;
  r.file = &file.source(t.file);
  r.first = 0;
  r.windows = 1;
  r.window = 0;
  return r;
}

// Helper to incrementally pack copies and repacks into one gguf::Image buffer.
struct ImagePacker final {
  gguf::Image plan;
  uint64_t cursor = 0;

  struct CopySlice final {
    uint64_t offset = 0;
    uint64_t bytes = 0;
  };
  struct RepackSlice final {
    uint32_t format = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint64_t p0Off = 0, p0Bytes = 0;
    uint64_t p1Off = 0, p1Bytes = 0;
    uint64_t metaOff = 0, metaBytes = 0;
  };

  CopySlice addCopy(const GgufFile &file, const GgufTensor &t, uint64_t reserveBytes = 0) {
    cursor = alignUp(cursor);
    const uint64_t dst = cursor;
    const gguf::TensorRows src = makeTensorRows(file, t);
    const uint64_t copyLen = src.rows * src.rowBytes;
    const uint64_t totalLen = std::max(copyLen, reserveBytes);
    plan.copies.push_back(gguf::Copy{dst, src, gguf::Conversion::None});
    cursor += totalLen;
    return {dst, totalLen};
  }

  RepackSlice addRepack(const GgufFile &file, std::span<const GgufTensor *const> sources, uint32_t paddedRows = 0) {
    if (sources.empty()) throw std::invalid_argument("empty repack sources");
    const uint32_t fmt = gguf_format_of(sources[0]->type);
    if (fmt >= GGUF_FMT_COUNT) throw std::runtime_error("unsupported quantized type for " + sources[0]->name);
    const uint64_t cols = sources[0]->columns();
    uint64_t totalRows = 0;
    std::vector<gguf::TensorRows> rowsVec;
    rowsVec.reserve(sources.size());
    for (const GgufTensor *t : sources) {
      if (t->type != sources[0]->type || t->columns() != cols)
        throw std::runtime_error("mismatched fused repack tensor: " + t->name);
      rowsVec.push_back(makeTensorRows(file, *t));
      totalRows += t->rows();
    }
    const uint64_t finalRows = paddedRows ? std::max<uint64_t>(paddedRows, totalRows) : totalRows;
    if (finalRows % QUANT_TILE_ROWS)
      throw std::runtime_error("repack rows not aligned to QUANT_TILE_ROWS for " + sources[0]->name);

    const GgufPlaneBytes pb = ggufPlaneBytes(kQuantFormats[fmt], finalRows, cols);
    RepackSlice s;
    s.format = fmt;
    s.rows = static_cast<uint32_t>(finalRows);
    s.cols = static_cast<uint32_t>(cols);
    s.p0Bytes = pb.plane0;
    s.p1Bytes = pb.plane1;
    s.metaBytes = pb.meta;

    cursor = alignUp(cursor);
    s.p0Off = cursor;
    cursor += pb.plane0;

    if (pb.plane1) {
      cursor = alignUp(cursor);
      s.p1Off = cursor;
      cursor += pb.plane1;
    } else {
      s.p1Off = 0;
    }

    cursor = alignUp(cursor);
    s.metaOff = cursor;
    cursor += pb.meta;

    plan.repacks.push_back(gguf::Repack{fmt, finalRows, cols, s.p0Off, s.p1Off, s.metaOff, std::move(rowsVec)});
    return s;
  }

  metal::MetalBuffer finalize(metal::MetalBackend &backend, WeightImages &storage, std::string label) {
    plan.bytes = alignUp(std::max<uint64_t>(cursor, kAlign), 4096);
    plan.residentBytes = plan.bytes;
    return storage.loadBuffer(std::move(label), plan.bytes,
                              [&backend, p = std::move(plan)](std::span<uint8_t>, const metal::MetalBuffer &buf) {
                                writeGgufImage(backend, buf, p);
                              });
  }
};

ops::QuantizedSegment segmentOf(const metal::MetalBackend &backend, const metal::MetalBuffer &img,
                                const ImagePacker::RepackSlice &s) {
  metal::MetalBuffer p0 = backend.view(img, s.p0Off, s.p0Bytes);
  metal::MetalBuffer p1 = s.p1Bytes ? backend.view(img, s.p1Off, s.p1Bytes) : metal::MetalBuffer{};
  metal::MetalBuffer meta = backend.view(img, s.metaOff, s.metaBytes);
  return ops::QuantizedSegment::planes(s.format, s.rows, s.cols, std::move(p0), std::move(p1), std::move(meta));
}

ops::Projection projectionOf(const metal::MetalBackend &backend, const metal::MetalBuffer &img,
                             const ImagePacker::RepackSlice &s,
                             ops::FloatOutput dest = ops::FloatOutput::BFloat16) {
  ops::BlockWeights bw;
  bw.segments.push_back(segmentOf(backend, img, s));
  ops::Projection p(s.rows, s.cols, std::move(bw));
  p.destination = dest;
  return p;
}

} // namespace

class NemoChonkModel::ManagedWeights final : public WeightMemory {
public:
  ManagedWeights(NemoChonkModel &owner, metal::MetalBackend &backend)
      : owner_(owner), storage_(backend, {}) {}

  WeightImages &storage() noexcept { return storage_; }
  const WeightImages &storage() const noexcept { return storage_; }

  bool released() const noexcept override { return storage_.released(); }
  bool writing() const noexcept override { return storage_.writing(); }
  void setCompletionNotifier(std::function<void()> notifier) override {
    storage_.setCompletionNotifier(std::move(notifier));
  }

  void release() override {
    owner_.releaseAne();
    storage_.release();
  }

  bool restore(const metal::AllocationAdmission &admit) override {
    if (!storage_.released()) return true;
    const bool done = storage_.restore(admit);
    if (done) owner_.restoreAne();
    return done;
  }

private:
  NemoChonkModel &owner_;
  WeightImages storage_;
};

uint64_t NemoChonkModel::requiredBytes(uint32_t context, bool aneEnabled) noexcept {
  const uint64_t pages = pageCount(context);
  const uint64_t positions = pages * kv::kPageTokens;
  const uint64_t kvBytes = pages * pageBytes();
  const uint64_t scoreBytes = uint64_t{kScoreRows} * positions * sizeof(float);
  return (aneEnabled ? kBaseBytesAne : kBaseBytesGpu) + kvBytes + scoreBytes;
}

uint32_t NemoChonkModel::autoContext(uint64_t budgetBytes, bool aneEnabled,
                                     const std::filesystem::path &mtpDirectory) noexcept {
  constexpr std::array<uint32_t, 9> kCandidates{
      1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096};
  const uint64_t targetBudget = budgetBytes > kAutoContextReserve ? budgetBytes - kAutoContextReserve : budgetBytes;
  for (uint32_t ctx : kCandidates) {
    const uint64_t mtp = mtpDirectory.empty() ? 0 : mtpRequiredBytes(mtpDirectory, ctx);
    if (requiredBytes(ctx, aneEnabled) + mtp <= targetBudget) return ctx;
  }
  return 4096;
}

NemoChonkOptions NemoChonkModel::optionsForServing(uint32_t context, bool aneEnabled) noexcept {
  NemoChonkOptions opts;
  opts.maxSeqLen = std::clamp(context, 1u, maximumContext);
  opts.maxChunkRows = defaultChunkRows;
  opts.aneMixer = aneEnabled && !envDisables("SPLASH_ANE_MIXER");
  opts.aneFfn = aneEnabled && !envDisables("SPLASH_ANE_NEMO_FFN");
  return opts;
}

std::filesystem::path NemoChonkModel::findGgufInDirectory(const std::filesystem::path &path) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) return path;
  if (!std::filesystem::is_directory(path, ec))
    throw std::runtime_error("NemoChonk model path does not exist: " + path.string());
  std::vector<std::filesystem::path> ggufs;
  for (const auto &entry : std::filesystem::directory_iterator(path, ec)) {
    const auto name = entry.path().filename().string();
    // mtp-*.gguf is the builder's MTP predictor head, never the target model.
    if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf" && name.rfind("mtp-", 0) != 0)
      ggufs.push_back(entry.path());
  }
  if (ggufs.empty())
    throw std::runtime_error("no GGUF file found in " + path.string());
  std::sort(ggufs.begin(), ggufs.end());
  return ggufs.front();
}

std::filesystem::path NemoChonkModel::resolveMtpFile(const std::filesystem::path &ggufOrDir,
                                                    const NemoChonkOptions &options) {
  if (const char *env = std::getenv("SPLASH_NEMO_MTP"); env && *env) {
    if (envDisables("SPLASH_NEMO_MTP")) return {};
    return std::filesystem::path(env);
  }
  if (!options.mtpPath.empty()) return options.mtpPath;
  const auto target = findGgufInDirectory(ggufOrDir);
  std::error_code ec;
  std::vector<std::filesystem::path> found;
  for (const auto &entry : std::filesystem::directory_iterator(target.parent_path(), ec)) {
    const auto name = entry.path().filename().string();
    if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf" && name.rfind("mtp-", 0) == 0)
      found.push_back(entry.path());
  }
  std::sort(found.begin(), found.end());
  if (found.size() > 1)
    throw std::runtime_error("multiple mtp-*.gguf beside " + target.string() + ": pick one with SPLASH_NEMO_MTP");
  return found.empty() ? std::filesystem::path{} : found.front();
}

uint64_t NemoChonkModel::mtpRequiredBytes(const std::filesystem::path &ggufOrDir, uint32_t context,
                                          const NemoChonkOptions &options) {
  std::filesystem::path mtp;
  try {
    mtp = resolveMtpFile(ggufOrDir, options);
  } catch (...) {
    return 0;
  }
  if (mtp.empty() || options.mtpMaxDepth == 0) return 0;
  std::error_code ec;
  const uint64_t fileBytes = std::filesystem::file_size(mtp, ec);
  if (ec) return 0;
  // The MTP file also carries its own Q8_0 copies of token_embd.weight / output.weight
  // (the model keeps the target's embedding and LM head, so those are not loaded).
  constexpr uint64_t kOwnHeads = 2ULL * vocabulary * 3072ULL * 17ULL / 16ULL;
  const uint64_t weights = fileBytes > kOwnHeads ? fileBytes - kOwnHeads : fileBytes;
  // One more DSA KV layer (1/8 of pageBytes()) plus the per-row GDP verify snapshots:
  // 32 GDP layers * depth slots * (3 conv taps * 16896 channels + 24 * 64 * 128 ssm).
  const uint32_t depth = std::min<uint32_t>(options.mtpMaxDepth, 3u);
  const uint64_t kv = uint64_t(pageCount(context)) * (pageBytes() / 8);
  const uint64_t snaps =
      32ULL * depth * (3ULL * 24ULL * (128ULL + 3ULL * (128ULL + 64ULL)) + 24ULL * 64ULL * 128ULL) * sizeof(float);
  const uint64_t scratch = uint64_t(64) << 20; // pair input, per-row readouts, verify logits
  return weights + kv + snaps + scratch;
}

bool NemoChonkModel::isNemoChonkDirectory(const std::filesystem::path &targetDir) noexcept {
  try {
    const auto ggufPath = findGgufInDirectory(targetDir);
    const OpenGguf open({ggufPath}, SourceContents::Headers);
    return open.file().metadata().architecture() == "nemochonk";
  } catch (...) {
    return false;
  }
}

void NemoChonkModel::inspect(const std::filesystem::path &targetDir) {
  const auto ggufPath = findGgufInDirectory(targetDir);
  const OpenGguf open({ggufPath}, SourceContents::Headers);
  const GgufFile &file = open.file();
  if (file.metadata().architecture() != "nemochonk")
    throw std::invalid_argument("expected nemochonk GGUF architecture, got: " + file.metadata().architecture());
  const uint32_t blocks = requireU32(file, "nemochonk.block_count");
  const uint32_t vocab = requireU32(file, "nemochonk.vocab_size");
  if (vocab != vocabulary)
    throw std::invalid_argument("unexpected NemoChonk vocabulary size: " + std::to_string(vocab));
  static_cast<void>(file.require("token_embd.weight"));
  static_cast<void>(file.require("output_norm.weight"));
  static_cast<void>(file.require("hc_head_read.weight"));
  static_cast<void>(file.require("output.weight"));
  for (uint32_t i = 0; i < blocks; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    static_cast<void>(file.require(p + "attn_norm.weight"));
    static_cast<void>(file.require(p + "attn_q.weight"));
    static_cast<void>(file.require(p + "attn_output.weight"));
  }
}

NemoChonkModel::NemoChonkModel(metal::MetalBackend &backend, const std::filesystem::path &ggufPath,
                               NemoChonkOptions options)
    : backend_(backend),
      weightMemory_(std::make_unique<ManagedWeights>(*this, backend)),
      options_(options),
      totalPages_(pageCount(options.maxSeqLen)),
      totalPositions_(totalPages_ * kv::kPageTokens),
      linearPrefill_(backend.capabilities(), options.int8Activations, ops::StepKind::Prefill),
      linearDecode_(backend.capabilities(), options.int8Activations, ops::StepKind::Decode),
      useMmaMoe_(backend.capabilities().isApple7Or8()) {
  const auto gguf = findGgufInDirectory(ggufPath);
  loadWeights(gguf);
  if (const char *depth = std::getenv("SPLASH_NEMO_MTP_DEPTH"); depth && *depth) {
    const long requested = std::atoi(depth);
    if (requested > 1)
      throw std::runtime_error("SPLASH_NEMO_MTP_DEPTH supports only 0 or 1: depth >= 2 verifies 3+ rows at once, "
                               "which leaves the Apple7 decode tile for arithmetic that can flip greedy near-ties");
    options_.mtpMaxDepth = static_cast<uint32_t>(std::clamp<long>(requested, 0, 1));
  }
  const auto mtpFile = resolveMtpFile(gguf, options);
  if (!mtpFile.empty() && options.mtpMaxDepth > 0) loadPredictor(mtpFile);
  allocateStateAndScratch();
  initAneMixer();
  initAneFfn();
  reset();
}

NemoChonkModel::~NemoChonkModel() {
  aneFfn_.reset();
  aneMixer_.reset();
  weightMemory_.reset();
  openGguf_.reset();
}

WeightMemory &NemoChonkModel::weightMemory() noexcept { return *weightMemory_; }

NemoAneStats NemoChonkModel::aneStats() const {
  NemoAneStats stats;
  stats.configured = options_.aneMixer || options_.aneFfn;
  stats.released = weightMemory_->released();
  stats.minimumRows = options_.aneMinRows;
  stats.commands = savedAneCommands_;
  stats.evaluations = savedAneEvaluations_;
  stats.milliseconds = savedAneMilliseconds_;
  const bool mixerLive = aneMixer_ && !aneMixer_->retired();
  const bool ffnLive = aneFfn_ && !aneFfn_->retired();
  stats.active = mixerLive || ffnLive;
  if (aneMixer_) {
    stats.commands = std::max(stats.commands, savedAneCommands_ + aneMixer_->served().commands);
    stats.evaluations += aneMixer_->served().evaluations;
    stats.milliseconds += aneMixer_->served().milliseconds;
    stats.allocatedBytes += aneMixer_->allocatedBytes();
  }
  if (aneFfn_) {
    stats.commands = std::max(stats.commands, savedAneCommands_ + aneFfn_->served().commands);
    stats.evaluations += aneFfn_->served().evaluations;
    stats.milliseconds += aneFfn_->served().milliseconds;
    stats.allocatedBytes += aneFfn_->allocatedBytes();
  }
  if (mixerLive && ffnLive)
    stats.description = "NemoChonk FP16 mixer + FFN";
  else if (mixerLive)
    stats.description = "NemoChonk FP16 mixer";
  else if (ffnLive)
    stats.description = "NemoChonk FP16 FFN";
  else if (stats.configured && stats.released)
    stats.description = "NemoChonk FP16 mixer + FFN (released)";
  return stats;
}

void NemoChonkModel::releaseAne() {
  if (aneMixer_ || aneFfn_) {
    const uint64_t cmds = std::max(aneMixer_ ? aneMixer_->served().commands : 0,
                                   aneFfn_ ? aneFfn_->served().commands : 0);
    savedAneCommands_ += cmds;
    if (aneMixer_) {
      savedAneEvaluations_ += aneMixer_->served().evaluations;
      savedAneMilliseconds_ += aneMixer_->served().milliseconds;
    }
    if (aneFfn_) {
      savedAneEvaluations_ += aneFfn_->served().evaluations;
      savedAneMilliseconds_ += aneFfn_->served().milliseconds;
    }
  }
  aneFfn_.reset();
  aneMixer_.reset();
}

void NemoChonkModel::restoreAne() {
  try {
    initAneMixer();
  } catch (const std::exception &e) {
    logWarning("NemoChonk ANE mixer restore skipped (", e.what(), ")");
    aneMixer_.reset();
  }
  try {
    initAneFfn();
  } catch (const std::exception &e) {
    logWarning("NemoChonk ANE FFN restore skipped (", e.what(), ")");
    aneFfn_.reset();
  }
}

void NemoChonkModel::loadWeights(const std::filesystem::path &ggufPath) {
  openGguf_ = std::make_unique<OpenGguf>(std::vector<std::filesystem::path>{ggufPath});
  const GgufFile &file = openGguf_->file();
  const GgufMetadata &meta = file.metadata();

  if (meta.architecture() != "nemochonk")
    throw std::runtime_error("expected nemochonk GGUF architecture, got: " + meta.architecture());

  config_.blocks = requireU32(file, "nemochonk.block_count");
  config_.hidden = requireU32(file, "nemochonk.embedding_length");
  config_.vocab = requireU32(file, "nemochonk.vocab_size");
  config_.denseFfn = requireU32(file, "nemochonk.feed_forward_length");
  config_.attnHeads = requireU32(file, "nemochonk.attention.head_count");
  config_.headDim = requireU32(file, "nemochonk.attention.key_length");
  config_.idxHeads = requireU32(file, "nemochonk.attention.indexer.head_count");
  config_.idxDim = requireU32(file, "nemochonk.attention.indexer.key_length");
  config_.idxTopK = requireU32(file, "nemochonk.attention.indexer.top_k");
  config_.ssmHeads = requireU32(file, "nemochonk.ssm.group_count");
  config_.ssmKeyDim = requireU32(file, "nemochonk.ssm.state_size");
  config_.ssmInner = requireU32(file, "nemochonk.ssm.inner_size");
  config_.ssmValDim = config_.ssmInner / config_.ssmHeads;
  config_.ssmConvK = requireU32(file, "nemochonk.ssm.conv_kernel");
  config_.householder = 3;
  config_.experts = requireU32(file, "nemochonk.expert_count");
  config_.expertsPerToken = requireU32(file, "nemochonk.expert_used_count");
  config_.moeLatent = requireU32(file, "nemochonk.moe_latent_size");
  config_.rmsEps = requireF32(meta, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
  config_.lnEps = requireF32(meta, "nemochonk.attention.layer_norm_epsilon", 1e-6f);
  config_.routedScale = requireF32(meta, "nemochonk.expert_weights_scale", 3.16f);
  config_.reluClamp = 16.0f;

  // Global weights: token_embd (raw Q8_0 rows), output_norm, hc_head_read, output (repacked Q8_0).
  {
    ImagePacker gp;
    const GgufTensor &tok = file.require("token_embd.weight");
    const GgufTensor &outNorm = file.require("output_norm.weight");
    const GgufTensor &headRead = file.require("hc_head_read.weight");
    const GgufTensor &lm = file.require("output.weight");

    const auto tokSlice = gp.addCopy(file, tok);
    const auto outNormSlice = gp.addCopy(file, outNorm);
    const auto headReadSlice = gp.addCopy(file, headRead);
    const std::array<const GgufTensor *, 1> lmSrc{&lm};
    const auto lmSlice = gp.addRepack(file, lmSrc);

    globalImage_ = gp.finalize(backend_, weightMemory_->storage(), "nemochonk/global");
    weightBytes_ += globalImage_.allocatedBytes();

    const uint32_t tokFmt = gguf_format_of(tok.type);
    tokenEmbd_ = ops::EmbeddingWeights{
        config_.vocab, config_.hidden,
        ops::StoredRows{backend_.view(globalImage_, tokSlice.offset, tokSlice.bytes), tokFmt}};
    outputNorm_ = backend_.view(globalImage_, outNormSlice.offset, outNormSlice.bytes);
    hcHeadRead_ = backend_.view(globalImage_, headReadSlice.offset, headReadSlice.bytes);
    lmHead_ = projectionOf(backend_, globalImage_, lmSlice, ops::FloatOutput::Float32);
  }

  // Shared MoE constants (identity slot table [0..511], scales = 1.0f).
  slotTable_ = backend_.allocateBuffer(uint64_t{config_.experts} * sizeof(uint32_t),
                                       metal::BufferStorage::Shared, "nemochonk/moe-slots");
  auto *slotsPtr = static_cast<uint32_t *>(slotTable_.contents());
  for (uint32_t e = 0; e < config_.experts; ++e) slotsPtr[e] = e;

  expertScales_ = backend_.allocateBuffer(uint64_t{3} * config_.experts * sizeof(float),
                                          metal::BufferStorage::Shared, "nemochonk/moe-scales");
  auto *scalesPtr = static_cast<float *>(expertScales_.contents());
  std::fill(scalesPtr, scalesPtr + 3 * config_.experts, 1.0f);

  layers_.resize(config_.blocks);
  uint32_t nextDsa = 0, nextGdp = 0;

  for (uint32_t i = 0; i < config_.blocks; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    LayerWeights &l = layers_[i];
    l.isDsa = file.find(p + "indexer.attn_k.weight") != nullptr;
    l.hasDenseFfn = file.find(p + "ffn_up.weight") != nullptr;
    l.hasMoe = file.find(p + "ffn_up_exps.weight") != nullptr;
    if (l.isDsa) l.dsaIndex = nextDsa++;
    else l.gdpIndex = nextGdp++;

    ImagePacker lp;
    const auto attnNormS = lp.addCopy(file, file.require(p + "attn_norm.weight"));
    const auto hcAttnReadS = lp.addCopy(file, file.require(p + "hc_attn_read.weight"));
    const auto hcAttnWriteS = lp.addCopy(file, file.require(p + "hc_attn_write.weight"));
    const auto hcAttnMixS = lp.addCopy(file, file.require(p + "hc_attn_mix.weight"));

    ImagePacker::RepackSlice qkvgS{}, baS{}, woS{};
    ImagePacker::CopySlice convS{}, ssmAS{}, ssmDtBS{}, ssmNormS{};

    ImagePacker::RepackSlice dsaQkvS{}, dsaWoS{}, idxQBS{}, idxKS{};
    ImagePacker::CopySlice idxProjS{}, idxQNormWS{}, idxQNormBS{}, idxKNormWS{}, idxKNormBS{};

    if (!l.isDsa) {
      const GgufTensor &wq = file.require(p + "attn_q.weight");
      const GgufTensor &wk = file.require(p + "attn_k.weight");
      const GgufTensor &wv = file.require(p + "attn_v.weight");
      const GgufTensor &wg = file.require(p + "attn_gate.weight");
      const std::array<const GgufTensor *, 4> qkvgSrc{&wq, &wk, &wv, &wg};
      qkvgS = lp.addRepack(file, qkvgSrc);

      const GgufTensor &sb = file.require(p + "ssm_beta.weight");
      const GgufTensor &sa = file.require(p + "ssm_alpha.weight");
      const std::array<const GgufTensor *, 2> baSrc{&sb, &sa};
      const uint32_t baPadded = static_cast<uint32_t>(
          ((sb.rows() + sa.rows() + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS) * QUANT_TILE_ROWS);
      baS = lp.addRepack(file, baSrc, baPadded);

      const GgufTensor &woT = file.require(p + "attn_output.weight");
      const std::array<const GgufTensor *, 1> woSrc{&woT};
      woS = lp.addRepack(file, woSrc);

      convS = lp.addCopy(file, file.require(p + "ssm_conv1d.weight"));
      ssmAS = lp.addCopy(file, file.require(p + "ssm_a.weight"));
      ssmDtBS = lp.addCopy(file, file.require(p + "ssm_dt.bias"));
      ssmNormS = lp.addCopy(file, file.require(p + "ssm_norm.weight"));
    } else {
      const GgufTensor &wq = file.require(p + "attn_q.weight");
      const GgufTensor &wk = file.require(p + "attn_k.weight");
      const GgufTensor &wv = file.require(p + "attn_v.weight");
      const std::array<const GgufTensor *, 3> qkvSrc{&wq, &wk, &wv};
      dsaQkvS = lp.addRepack(file, qkvSrc);

      const GgufTensor &woT = file.require(p + "attn_output.weight");
      const std::array<const GgufTensor *, 1> woSrc{&woT};
      dsaWoS = lp.addRepack(file, woSrc);

      const GgufTensor &iqbT = file.require(p + "indexer.attn_q_b.weight");
      const std::array<const GgufTensor *, 1> iqbSrc{&iqbT};
      idxQBS = lp.addRepack(file, iqbSrc);

      const GgufTensor &ikT = file.require(p + "indexer.attn_k.weight");
      const std::array<const GgufTensor *, 1> ikSrc{&ikT};
      idxKS = lp.addRepack(file, ikSrc);

      // Pad indexer.proj from 4 rows to 8 rows for addGgufFloat (requires n % 8 == 0).
      const GgufTensor &ipT = file.require(p + "indexer.proj.weight");
      idxProjS = lp.addCopy(file, ipT, uint64_t{8} * config_.hidden * sizeof(float));

      idxQNormWS = lp.addCopy(file, file.require(p + "indexer.q_norm.weight"));
      idxQNormBS = lp.addCopy(file, file.require(p + "indexer.q_norm.bias"));
      idxKNormWS = lp.addCopy(file, file.require(p + "indexer.k_norm.weight"));
      idxKNormBS = lp.addCopy(file, file.require(p + "indexer.k_norm.bias"));
    }

    ImagePacker::CopySlice ffnNormS{}, hcFfnReadS{}, hcFfnWriteS{}, hcFfnMixS{};
    ImagePacker::RepackSlice ffnUpS{}, ffnDownS{};
    ImagePacker::CopySlice hcMoeReadS{}, preExpNormS{}, routedNormS{}, expProbsBS{}, routerS{};
    ImagePacker::RepackSlice latDownS{}, latUpS{}, shUpS{}, shDownS{}, upExpsS{}, downExpsS{};

    if (l.hasDenseFfn || l.hasMoe) {
      ffnNormS = lp.addCopy(file, file.require(p + "ffn_norm.weight"));
      hcFfnReadS = lp.addCopy(file, file.require(p + "hc_ffn_read.weight"));
      hcFfnWriteS = lp.addCopy(file, file.require(p + "hc_ffn_write.weight"));
      hcFfnMixS = lp.addCopy(file, file.require(p + "hc_ffn_mix.weight"));
    }

    if (l.hasDenseFfn) {
      const GgufTensor &upT = file.require(p + "ffn_up.weight");
      const GgufTensor &dnT = file.require(p + "ffn_down.weight");
      const std::array<const GgufTensor *, 1> upSrc{&upT}, dnSrc{&dnT};
      ffnUpS = lp.addRepack(file, upSrc);
      ffnDownS = lp.addRepack(file, dnSrc);
    }

    if (l.hasMoe) {
      hcMoeReadS = lp.addCopy(file, file.require(p + "hc_moe_read.weight"));
      preExpNormS = lp.addCopy(file, file.require(p + "ffn_pre_exp_norm.weight"));
      routedNormS = lp.addCopy(file, file.require(p + "ffn_routed_norm.weight"));
      expProbsBS = lp.addCopy(file, file.require(p + "exp_probs_b.bias"));
      routerS = lp.addCopy(file, file.require(p + "ffn_gate_inp.weight"));

      const GgufTensor &ldT = file.require(p + "ffn_latent_down.weight");
      const GgufTensor &luT = file.require(p + "ffn_latent_up.weight");
      const GgufTensor &suT = file.require(p + "ffn_up_shexp.weight");
      const GgufTensor &sdT = file.require(p + "ffn_down_shexp.weight");
      const GgufTensor &ueT = file.require(p + "ffn_up_exps.weight");
      const GgufTensor &deT = file.require(p + "ffn_down_exps.weight");
      if (!config_.moeExpertFfn) config_.moeExpertFfn = static_cast<uint32_t>(ueT.dims.at(1));

      const std::array<const GgufTensor *, 1> ldSrc{&ldT}, luSrc{&luT}, suSrc{&suT}, sdSrc{&sdT},
          ueSrc{&ueT}, deSrc{&deT};
      latDownS = lp.addRepack(file, ldSrc);
      latUpS = lp.addRepack(file, luSrc);
      shUpS = lp.addRepack(file, suSrc);
      shDownS = lp.addRepack(file, sdSrc);
      upExpsS = lp.addRepack(file, ueSrc);
      downExpsS = lp.addRepack(file, deSrc);
    }

    l.image = lp.finalize(backend_, weightMemory_->storage(), "nemochonk/layer-" + std::to_string(i));
    weightBytes_ += l.image.allocatedBytes();

    const auto viewC = [&](const ImagePacker::CopySlice &s) {
      return backend_.view(l.image, s.offset, s.bytes);
    };
    l.attnNorm = viewC(attnNormS);
    l.hcAttnRead = viewC(hcAttnReadS);
    l.hcAttnWrite = viewC(hcAttnWriteS);
    l.hcAttnMix = viewC(hcAttnMixS);

    if (!l.isDsa) {
      l.qkvg = projectionOf(backend_, l.image, qkvgS);
      l.ba = projectionOf(backend_, l.image, baS);
      l.wo = projectionOf(backend_, l.image, woS);
      l.ssmConv1d = viewC(convS);
      l.ssmA = viewC(ssmAS);
      l.ssmDtB = viewC(ssmDtBS);
      l.ssmNorm = viewC(ssmNormS);
    } else {
      l.dsaQkv = projectionOf(backend_, l.image, dsaQkvS);
      l.dsaWo = projectionOf(backend_, l.image, dsaWoS);
      l.indexerQB = projectionOf(backend_, l.image, idxQBS);
      l.indexerK = projectionOf(backend_, l.image, idxKS);
      l.indexerProj = ops::QuantizedSegment::floats(8, config_.hidden, viewC(idxProjS));
      l.idxQNormW = viewC(idxQNormWS);
      l.idxQNormB = viewC(idxQNormBS);
      l.idxKNormW = viewC(idxKNormWS);
      l.idxKNormB = viewC(idxKNormBS);
    }

    if (l.hasDenseFfn || l.hasMoe) {
      l.ffnNorm = viewC(ffnNormS);
      l.hcFfnRead = viewC(hcFfnReadS);
      l.hcFfnWrite = viewC(hcFfnWriteS);
      l.hcFfnMix = viewC(hcFfnMixS);
    }
    if (l.hasDenseFfn) {
      l.ffnUp = projectionOf(backend_, l.image, ffnUpS);
      l.ffnDown = projectionOf(backend_, l.image, ffnDownS);
    }
    if (l.hasMoe) {
      l.hcMoeRead = viewC(hcMoeReadS);
      l.ffnPreExpNorm = viewC(preExpNormS);
      l.ffnRoutedNorm = viewC(routedNormS);
      l.expProbsB = viewC(expProbsBS);
      l.router = ops::QuantizedSegment::floats(config_.experts, config_.hidden, viewC(routerS));
      l.latentDown = projectionOf(backend_, l.image, latDownS);
      l.latentUp = projectionOf(backend_, l.image, latUpS);
      l.sharedUp = projectionOf(backend_, l.image, shUpS);
      l.sharedDown = projectionOf(backend_, l.image, shDownS);
      l.routedUp = segmentOf(backend_, l.image, upExpsS);
      l.routedDown = segmentOf(backend_, l.image, downExpsS);

      // Build ExpertChunks pointing projection 0 & 1 to routedUp, projection 2 to routedDown.
      std::vector<metal::MetalBuffer> planes{
          l.routedUp.plane0, l.routedUp.plane1Slot(), l.routedUp.meta,
          l.routedUp.plane0, l.routedUp.plane1Slot(), l.routedUp.meta,
          l.routedDown.plane0, l.routedDown.plane1Slot(), l.routedDown.meta};
      l.expertChunks = ops::ExpertChunks::of(std::move(planes), config_.experts, config_.experts,
                                             config_.experts, l.routedUp, l.routedUp, l.routedDown);
    }
  }

  gdpStates_.resize(nextGdp);
  dsaStates_.resize(nextDsa);
}

void NemoChonkModel::loadPredictor(const std::filesystem::path &mtpFile) {
  // The minted MTP GGUF holds the target's last block + 1 (block 40: DSA sparse
  // attention + latent MoE, plain pre-norm residual - no hyper-connection tensors)
  // plus the nextn glue (enorm / hnorm / eh_proj / shared_head_norm). Its own Q8_0
  // copies of token_embd.weight and output.weight are ignored: the predictor shares
  // the target's embedding and LM head.
  OpenGguf source(std::vector<std::filesystem::path>{mtpFile});
  const GgufFile &file = source.file();
  if (file.metadata().architecture() != "nemochonk")
    throw std::invalid_argument("expected nemochonk MTP GGUF, got: " + file.metadata().architecture());
  const uint32_t blocks = requireU32(file, "nemochonk.block_count");
  if (blocks < config_.blocks + 1)
    throw std::invalid_argument("MTP GGUF holds " + std::to_string(blocks) + " blocks; expected at least " +
                                std::to_string(config_.blocks + 1));
  const std::string p = "blk." + std::to_string(config_.blocks) + ".";
  const uint32_t hidden = config_.hidden;

  ImagePacker gp;
  LayerWeights &l = pred_.block;
  l.isDsa = true;
  l.hasMoe = true;

  const auto attnNormS = gp.addCopy(file, file.require(p + "attn_norm.weight"));
  const GgufTensor &wq = file.require(p + "attn_q.weight");
  const GgufTensor &wk = file.require(p + "attn_k.weight");
  const GgufTensor &wv = file.require(p + "attn_v.weight");
  const std::array<const GgufTensor *, 3> qkvSrc{&wq, &wk, &wv};
  const auto dsaQkvS = gp.addRepack(file, qkvSrc);
  const GgufTensor &woT = file.require(p + "attn_output.weight");
  const std::array<const GgufTensor *, 1> woSrc{&woT};
  const auto dsaWoS = gp.addRepack(file, woSrc);
  const GgufTensor &iqbT = file.require(p + "indexer.attn_q_b.weight");
  const std::array<const GgufTensor *, 1> iqbSrc{&iqbT};
  const auto idxQBS = gp.addRepack(file, iqbSrc);
  const GgufTensor &ikT = file.require(p + "indexer.attn_k.weight");
  const std::array<const GgufTensor *, 1> ikSrc{&ikT};
  const auto idxKS = gp.addRepack(file, ikSrc);
  // Pad indexer.proj from 4 rows to 8 rows for addGgufFloat (requires n % 8 == 0).
  const GgufTensor &ipT = file.require(p + "indexer.proj.weight");
  const auto idxProjS = gp.addCopy(file, ipT, uint64_t{8} * hidden * sizeof(float));
  const auto idxQNormWS = gp.addCopy(file, file.require(p + "indexer.q_norm.weight"));
  const auto idxQNormBS = gp.addCopy(file, file.require(p + "indexer.q_norm.bias"));
  const auto idxKNormWS = gp.addCopy(file, file.require(p + "indexer.k_norm.weight"));
  const auto idxKNormBS = gp.addCopy(file, file.require(p + "indexer.k_norm.bias"));

  const auto ffnNormS = gp.addCopy(file, file.require(p + "ffn_norm.weight"));
  const auto preExpNormS = gp.addCopy(file, file.require(p + "ffn_pre_exp_norm.weight"));
  const auto routedNormS = gp.addCopy(file, file.require(p + "ffn_routed_norm.weight"));
  const auto expProbsBS = gp.addCopy(file, file.require(p + "exp_probs_b.bias"));
  const auto routerS = gp.addCopy(file, file.require(p + "ffn_gate_inp.weight"));
  const GgufTensor &ldT = file.require(p + "ffn_latent_down.weight");
  const GgufTensor &luT = file.require(p + "ffn_latent_up.weight");
  const GgufTensor &suT = file.require(p + "ffn_up_shexp.weight");
  const GgufTensor &sdT = file.require(p + "ffn_down_shexp.weight");
  const GgufTensor &ueT = file.require(p + "ffn_up_exps.weight");
  const GgufTensor &deT = file.require(p + "ffn_down_exps.weight");
  if (!config_.moeExpertFfn) config_.moeExpertFfn = static_cast<uint32_t>(ueT.dims.at(1));
  const std::array<const GgufTensor *, 1> ldSrc{&ldT}, luSrc{&luT}, suSrc{&suT}, sdSrc{&sdT}, ueSrc{&ueT},
      deSrc{&deT};
  const auto latDownS = gp.addRepack(file, ldSrc);
  const auto latUpS = gp.addRepack(file, luSrc);
  const auto shUpS = gp.addRepack(file, suSrc);
  const auto shDownS = gp.addRepack(file, sdSrc);
  const auto upExpsS = gp.addRepack(file, ueSrc);
  const auto downExpsS = gp.addRepack(file, deSrc);

  const auto enormS = gp.addCopy(file, file.require(p + "nextn.enorm.weight"));
  const auto hnormS = gp.addCopy(file, file.require(p + "nextn.hnorm.weight"));
  const auto headNormS = gp.addCopy(file, file.require(p + "nextn.shared_head_norm.weight"));
  const GgufTensor &ehT = file.require(p + "nextn.eh_proj.weight");
  const std::array<const GgufTensor *, 1> ehSrc{&ehT};
  const auto ehS = gp.addRepack(file, ehSrc);

  l.image = gp.finalize(backend_, weightMemory_->storage(), "nemochonk/mtp-predictor");
  weightBytes_ += l.image.allocatedBytes();

  const auto viewC = [&](const ImagePacker::CopySlice &s) { return backend_.view(l.image, s.offset, s.bytes); };
  l.attnNorm = viewC(attnNormS);
  l.dsaQkv = projectionOf(backend_, l.image, dsaQkvS);
  l.dsaWo = projectionOf(backend_, l.image, dsaWoS);
  l.indexerQB = projectionOf(backend_, l.image, idxQBS);
  l.indexerK = projectionOf(backend_, l.image, idxKS);
  l.indexerProj = ops::QuantizedSegment::floats(8, hidden, viewC(idxProjS));
  l.idxQNormW = viewC(idxQNormWS);
  l.idxQNormB = viewC(idxQNormBS);
  l.idxKNormW = viewC(idxKNormWS);
  l.idxKNormB = viewC(idxKNormBS);
  l.ffnNorm = viewC(ffnNormS);
  l.ffnPreExpNorm = viewC(preExpNormS);
  l.ffnRoutedNorm = viewC(routedNormS);
  l.expProbsB = viewC(expProbsBS);
  l.router = ops::QuantizedSegment::floats(config_.experts, hidden, viewC(routerS));
  l.latentDown = projectionOf(backend_, l.image, latDownS);
  l.latentUp = projectionOf(backend_, l.image, latUpS);
  l.sharedUp = projectionOf(backend_, l.image, shUpS);
  l.sharedDown = projectionOf(backend_, l.image, shDownS);
  l.routedUp = segmentOf(backend_, l.image, upExpsS);
  l.routedDown = segmentOf(backend_, l.image, downExpsS);
  std::vector<metal::MetalBuffer> planes{
      l.routedUp.plane0, l.routedUp.plane1Slot(), l.routedUp.meta,
      l.routedUp.plane0, l.routedUp.plane1Slot(), l.routedUp.meta,
      l.routedDown.plane0, l.routedDown.plane1Slot(), l.routedDown.meta};
  l.expertChunks = ops::ExpertChunks::of(std::move(planes), config_.experts, config_.experts, config_.experts,
                                         l.routedUp, l.routedUp, l.routedDown);

  pred_.enorm = viewC(enormS);
  pred_.hnorm = viewC(hnormS);
  pred_.sharedHeadNorm = viewC(headNormS);
  pred_.ehProj = projectionOf(backend_, l.image, ehS);

  mtpMaxDepth_ = std::clamp<uint32_t>(options_.mtpMaxDepth, 0u, 3u);
  mtpEnabled_ = mtpMaxDepth_ > 0;
}

void NemoChonkModel::allocateStateAndScratch() {
  const auto allocState = [&](uint64_t bytes, const std::string &label) {
    metal::MetalBuffer b = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    stateBytes_ += b.allocatedBytes();
    return b;
  };
  const auto allocScratch = [&](uint64_t bytes, const std::string &label) {
    metal::MetalBuffer b = backend_.allocateBuffer(std::max<uint64_t>(bytes, 256),
                                                   metal::BufferStorage::Shared, label);
    scratchBytes_ += b.allocatedBytes();
    return b;
  };

  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;

  for (size_t i = 0; i < gdpStates_.size(); ++i) {
    gdpStates_[i].convState = allocState(uint64_t{config_.ssmConvK - 1} * convChannels * sizeof(float),
                                         "nemochonk/gdp-conv-state-" + std::to_string(i));
    gdpStates_[i].ssmState = allocState(uint64_t{config_.ssmHeads} * config_.ssmValDim *
                                            config_.ssmKeyDim * sizeof(float),
                                        "nemochonk/gdp-ssm-state-" + std::to_string(i));
  }
  const auto allocKv = [&](uint64_t bytes, std::string label) {
    // Release KV buffers alongside weights when idle; every visible row is
    // overwritten by the next request before it is read.
    metal::MetalBuffer b = weightMemory_->storage().loadBuffer(
        std::move(label), bytes, [](std::span<uint8_t>, const metal::MetalBuffer &) {});
    stateBytes_ += b.allocatedBytes();
    return b;
  };
  for (size_t i = 0; i < dsaStates_.size(); ++i) {
    const uint64_t kvBlocks = config_.headDim / 128u;
    dsaStates_[i].kCache = allocKv(uint64_t{totalPositions_} * config_.headDim,
                                   "nemochonk/dsa-k-cache-" + std::to_string(i));
    dsaStates_[i].kScales = allocKv(uint64_t{totalPositions_} * kvBlocks,
                                    "nemochonk/dsa-k-scales-" + std::to_string(i));
    dsaStates_[i].vCache = allocKv(uint64_t{totalPositions_} * config_.headDim,
                                   "nemochonk/dsa-v-cache-" + std::to_string(i));
    dsaStates_[i].vScales = allocKv(uint64_t{totalPositions_} * kvBlocks,
                                    "nemochonk/dsa-v-scales-" + std::to_string(i));
    dsaStates_[i].ikCache = allocKv(uint64_t{totalPositions_} * config_.idxDim,
                                    "nemochonk/dsa-ik-cache-" + std::to_string(i));
    dsaStates_[i].ikScales = allocKv(uint64_t{totalPositions_},
                                     "nemochonk/dsa-ik-scales-" + std::to_string(i));
  }

  // Compute maximum storage rows and LinearScratch across all projections at decode (1) and prefill (maxChunk).
  const uint32_t maxChunk = options_.maxChunkRows;
  uint32_t maxStoreRows = maxChunk;
  ops::LinearScratchSize linSz{};
  const auto accountProj = [&](const ops::Projection &proj, bool includePrefill) {
    const ops::ProjectionShape sh = proj.shape();
    maxStoreRows = std::max(maxStoreRows, linearDecode_.storageRows(1, sh));
    linSz.include(linearDecode_.scratchSize(sh, 1));
    if (includePrefill) {
      maxStoreRows = std::max(maxStoreRows, linearPrefill_.storageRows(maxChunk, sh));
      linSz.include(linearPrefill_.scratchSize(sh, maxChunk));
      linSz.include(linearPrefill_.prefillSplitScratchSize(sh, maxChunk));
    }
  };
  accountProj(lmHead_, false);
  for (const LayerWeights &l : layers_) {
    if (!l.isDsa) {
      accountProj(l.qkvg, true);
      accountProj(l.ba, true);
      accountProj(l.wo, true);
    } else {
      accountProj(l.dsaQkv, true);
      accountProj(l.dsaWo, true);
      accountProj(l.indexerQB, true);
      accountProj(l.indexerK, true);
    }
    if (l.hasDenseFfn) {
      accountProj(l.ffnUp, true);
      accountProj(l.ffnDown, true);
    }
    if (l.hasMoe) {
      accountProj(l.latentDown, true);
      accountProj(l.latentUp, true);
      accountProj(l.sharedUp, true);
      accountProj(l.sharedDown, true);
    }
  }
  if (mtpEnabled_) {
    // MTP predictor block 40 (its own DSA+MoE projections and eh_proj), plus the
    // target LM head run as a short prefill over the verify rows (1 + depth).
    const LayerWeights &pl = pred_.block;
    accountProj(pl.dsaQkv, true);
    accountProj(pl.dsaWo, true);
    accountProj(pl.indexerQB, true);
    accountProj(pl.indexerK, true);
    accountProj(pl.latentDown, true);
    accountProj(pl.latentUp, true);
    accountProj(pl.sharedUp, true);
    accountProj(pl.sharedDown, true);
    accountProj(pred_.ehProj, true);
    const ops::ProjectionShape lmSh = lmHead_.shape();
    verifyStorageRows_ = linearPrefill_.storageRows(mtpMaxDepth_ + 1, lmSh);
    linSz.include(linearPrefill_.scratchSize(lmSh, mtpMaxDepth_ + 1));
    linSz.include(linearPrefill_.prefillSplitScratchSize(lmSh, mtpMaxDepth_ + 1));
  }
  const uint32_t lmRows = linearDecode_.storageRows(1, lmHead_.shape());

  tokensBuf_ = allocScratch(uint64_t{maxChunk} * sizeof(uint32_t), "nemochonk/tokens");
  pageTableBuf_ = allocScratch(uint64_t{totalPages_} * sizeof(uint32_t), "nemochonk/page-table");
  streams_ = allocScratch(uint64_t{maxChunk} * 3 * config_.hidden * sizeof(float), "nemochonk/streams");
  normOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/norm-out");
  shortcutOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/shortcut-out");
  subUpdate_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/sub-update");
  routedOut_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/routed-out");
  lastNormOut_ = allocScratch(uint64_t{std::max(lmRows, 8u)} * config_.hidden * sizeof(uint16_t), "nemochonk/last-norm");
  logitsF32_ = allocScratch(uint64_t{lmRows} * config_.vocab * sizeof(float), "nemochonk/logits-f32");
  argmaxBuf_ = allocScratch(uint64_t{kArgmaxGroups} * sizeof(NemoArgmaxPartial), "nemochonk/argmax");

  // GDP scratch.
  qkvg_ = allocScratch(uint64_t{maxStoreRows} * qkvgStride * sizeof(uint16_t), "nemochonk/gdp-qkvg");
  ba_ = allocScratch(uint64_t{maxStoreRows} * 128 * sizeof(uint16_t), "nemochonk/gdp-ba");
  convOut_ = allocScratch(uint64_t{maxChunk} * convChannels * sizeof(float), "nemochonk/gdp-conv-out");
  gdpBeta_ = allocScratch(uint64_t{maxChunk} * config_.householder * config_.ssmHeads * sizeof(float), "nemochonk/gdp-beta");
  gdpDecay_ = allocScratch(uint64_t{maxChunk} * config_.ssmHeads * sizeof(float), "nemochonk/gdp-decay");
  gdpOutF32_ = allocScratch(uint64_t{maxChunk} * config_.ssmInner * sizeof(float), "nemochonk/gdp-out-f32");
  gdpGated_ = allocScratch(uint64_t{maxStoreRows} * config_.ssmInner * sizeof(uint16_t), "nemochonk/gdp-gated");

  // DSA scratch.
  const uint32_t dsaQkvCols = config_.attnHeads * config_.headDim + 2 * config_.headDim;
  dsaQkv_ = allocScratch(uint64_t{maxStoreRows} * dsaQkvCols * sizeof(uint16_t), "nemochonk/dsa-qkv");
  dsaIqIn_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/dsa-iq-in");
  dsaIq_ = allocScratch(uint64_t{maxStoreRows} * config_.idxHeads * config_.idxDim * sizeof(uint16_t), "nemochonk/dsa-iq");
  dsaIkRaw_ = allocScratch(uint64_t{maxStoreRows} * config_.idxDim * sizeof(uint16_t), "nemochonk/dsa-ik-raw");
  dsaIw_ = allocScratch(uint64_t{maxChunk} * 8 * sizeof(float), "nemochonk/dsa-iw");
  dsaScores_ = allocScratch(uint64_t{std::min(maxChunk, kScoreRows)} * totalPositions_ * sizeof(float),
                            "nemochonk/dsa-scores");
  dsaTopkScratch_ = allocScratch(uint64_t{2184} * sizeof(uint32_t), "nemochonk/dsa-topk-scratch");
  std::memset(dsaTopkScratch_.contents(), 0, dsaTopkScratch_.sizeBytes());
  dsaTopk_ = allocScratch(uint64_t{maxChunk} * config_.idxTopK * sizeof(uint32_t), "nemochonk/dsa-topk");
  const uint64_t maxDecodePartialSlots = uint64_t{kDsaDecodeRowCutoff} * kMaxDecodeSplits * config_.attnHeads;
  dsaPartialM_ = allocScratch(maxDecodePartialSlots * sizeof(float), "nemochonk/dsa-partial-m");
  dsaPartialL_ = allocScratch(maxDecodePartialSlots * sizeof(float), "nemochonk/dsa-partial-l");
  dsaPartialO_ = allocScratch(maxDecodePartialSlots * config_.headDim * sizeof(float), "nemochonk/dsa-partial-o");
  dsaAttnOut_ = allocScratch(uint64_t{maxStoreRows} * config_.attnHeads * config_.headDim * sizeof(uint16_t),
                             "nemochonk/dsa-attn-out");

  // Built-in MTP predictor state and scratch.
  if (mtpEnabled_) {
    DsaState &st = predDsa_;
    const uint64_t kvBlocks = config_.headDim / 128u;
    st.kCache = allocKv(uint64_t{totalPositions_} * config_.headDim, "nemochonk/mtp-k-cache");
    st.kScales = allocKv(uint64_t{totalPositions_} * kvBlocks, "nemochonk/mtp-k-scales");
    st.vCache = allocKv(uint64_t{totalPositions_} * config_.headDim, "nemochonk/mtp-v-cache");
    st.vScales = allocKv(uint64_t{totalPositions_} * kvBlocks, "nemochonk/mtp-v-scales");
    st.ikCache = allocKv(uint64_t{totalPositions_} * config_.idxDim, "nemochonk/mtp-ik-cache");
    st.ikScales = allocKv(uint64_t{totalPositions_}, "nemochonk/mtp-ik-scales");
    const uint64_t ssmFloats = uint64_t{config_.ssmHeads} * config_.ssmValDim * config_.ssmKeyDim;
    gdpConvSnaps_.resize(gdpStates_.size());
    gdpSsmSnaps_.resize(gdpStates_.size());
    for (size_t i = 0; i < gdpStates_.size(); ++i) {
      gdpConvSnaps_[i] = allocState(uint64_t{mtpMaxDepth_} * 3u * convChannels * sizeof(float),
                                    "nemochonk/mtp-conv-snap-" + std::to_string(i));
      gdpSsmSnaps_[i] = allocState(uint64_t{mtpMaxDepth_} * ssmFloats * sizeof(float),
                                   "nemochonk/mtp-ssm-snap-" + std::to_string(i));
    }
    mtpHidden_ = allocState(uint64_t{config_.hidden} * sizeof(uint16_t), "nemochonk/mtp-hidden");
    readouts_ = allocScratch(uint64_t{std::max(maxChunk, verifyStorageRows_)} * config_.hidden * sizeof(uint16_t),
                             "nemochonk/mtp-readouts");
    predPair_ = allocScratch(uint64_t{maxChunk} * 2u * config_.hidden * sizeof(uint16_t), "nemochonk/mtp-pair");
    // The one-row predictor buffers must hold the decode tiles' storage rows: a
    // projection requires its input to span storageRows(rows) rows, not just `rows`.
    const LayerWeights &pl = pred_.block;
    predRows_ = std::max({8u, lmRows,
                          linearDecode_.storageRows(1, pred_.ehProj.shape()),
                          linearDecode_.storageRows(1, pl.dsaQkv.shape()),
                          linearDecode_.storageRows(1, pl.dsaWo.shape()),
                          linearDecode_.storageRows(1, pl.indexerQB.shape()),
                          linearDecode_.storageRows(1, pl.indexerK.shape()),
                          linearDecode_.storageRows(1, pl.sharedUp.shape()),
                          linearDecode_.storageRows(1, pl.sharedDown.shape()),
                          linearDecode_.storageRows(1, pl.latentDown.shape()),
                          linearDecode_.storageRows(1, pl.latentUp.shape())});
    const uint64_t oneRow = uint64_t{predRows_} * config_.hidden * sizeof(uint16_t);
    predEmb_ = allocScratch(oneRow, "nemochonk/mtp-emb");
    predX_ = allocScratch(oneRow, "nemochonk/mtp-x");
    predHidden_ = allocScratch(2u * oneRow, "nemochonk/mtp-hidden-out");
    predShortcut_ = allocScratch(oneRow, "nemochonk/mtp-shortcut");
    predInput_ = allocScratch(oneRow, "nemochonk/mtp-input");
    predUpdate_ = allocScratch(oneRow, "nemochonk/mtp-update");
    predHout_ = allocScratch(oneRow, "nemochonk/mtp-hout");
    predTopkScratch_ = allocScratch(uint64_t{2184} * sizeof(uint32_t), "nemochonk/mtp-topk-scratch");
    std::memset(predTopkScratch_.contents(), 0, predTopkScratch_.sizeBytes());
    verifyLogits_ = allocScratch(uint64_t{verifyStorageRows_} * config_.vocab * sizeof(float),
                                 "nemochonk/mtp-verify-logits");
    verifyArgmax_ = allocScratch(uint64_t{mtpMaxDepth_ + 1} * kArgmaxGroups * sizeof(NemoArgmaxPartial),
                                 "nemochonk/mtp-verify-argmax");
  }

  // Dense FFN & MoE scratch.
  const uint32_t maxInter = std::max(config_.denseFfn, config_.moeExpertFfn);
  denseInter_ = allocScratch(uint64_t{maxStoreRows} * maxInter * sizeof(uint16_t), "nemochonk/dense-inter");
  moeLatent_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-latent");
  moeRouted_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-routed");
  moeNormed_ = allocScratch(uint64_t{maxStoreRows} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-normed");
  zeroLatent_ = allocScratch(uint64_t{maxChunk} * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-zero-latent");
  std::memset(zeroLatent_.contents(), 0, zeroLatent_.sizeBytes());
  zeroHidden_ = allocScratch(uint64_t{maxStoreRows} * config_.hidden * sizeof(uint16_t), "nemochonk/zero-hidden");
  std::memset(zeroHidden_.contents(), 0, zeroHidden_.sizeBytes());

  const uint64_t maxRoutes = uint64_t{maxChunk} * config_.expertsPerToken;
  const uint32_t maxTileRows = 32;
  const uint32_t maxTiles = static_cast<uint32_t>(std::min<uint64_t>(maxRoutes / 8 + config_.experts, maxRoutes));
  const uint64_t matmulRows = maxRoutes + maxTileRows - 1;
  const uint64_t scoreBytes = uint64_t{maxChunk} * SPLASH_MOE_WIDE_EXPERT_SLOTS * sizeof(float);
  const uint64_t groupedInBytes = std::max(scoreBytes, matmulRows * config_.moeLatent * sizeof(uint16_t));

  moeScratch_.selectedExperts = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-selected");
  moeScratch_.routingWeights = allocScratch(maxRoutes * sizeof(float), "nemochonk/moe-weights");
  moeScratch_.tileDescriptors = allocScratch(uint64_t{maxTiles} * sizeof(MoeTileDescriptor), "nemochonk/moe-tiles");
  moeScratch_.tileCount = allocScratch(sizeof(MoeTileCount), "nemochonk/moe-tile-count");
  moeScratch_.groupedRoutes = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-grouped-routes");
  moeScratch_.routeRows = allocScratch(maxRoutes * sizeof(uint32_t), "nemochonk/moe-route-rows");
  moeScratch_.expertSlots = allocScratch(uint64_t{config_.experts} * sizeof(uint32_t), "nemochonk/moe-expert-slots");
  moeScratch_.groupedInput = allocScratch(groupedInBytes, "nemochonk/moe-grouped-input");
  moeScratch_.expertIntermediate = allocScratch(matmulRows * config_.moeExpertFfn * sizeof(uint16_t),
                                                "nemochonk/moe-intermediate");
  moeScratch_.expertOutput = allocScratch(maxRoutes * config_.moeLatent * sizeof(uint16_t), "nemochonk/moe-output");

  linearScratch_.input = allocScratch(linSz.input, "nemochonk/lin-input");
  linearScratch_.sums = allocScratch(linSz.sums, "nemochonk/lin-sums");
  linearScratch_.partials = allocScratch(linSz.partials, "nemochonk/lin-partials");
  linearScratch_.counters = allocScratch(linSz.counters, "nemochonk/lin-counters");
  std::memset(linearScratch_.counters.contents(), 0, linearScratch_.counters.sizeBytes());
}

void NemoChonkModel::initAneMixer() {
  if (!options_.aneMixer) return;
  if (const auto why = ops::AneNemoMixer::unavailable()) {
    logWarning("NemoChonk ANE mixer disabled (", *why, ")");
    return;
  }
  constexpr uint32_t kAneBlockWidth = 4608;
  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;
  const uint32_t dsaQkvStride = config_.attnHeads * config_.headDim + 2 * config_.headDim;

  if (qkvgStride % kAneBlockWidth != 0 || dsaQkvStride != kAneBlockWidth) return;

  std::vector<ops::NemoAneMixerLayer> specs(layers_.size());
  uint32_t totalBlocks = 0;
  for (size_t i = 0; i < layers_.size(); ++i) {
    const LayerWeights &l = layers_[i];
    if (!l.isDsa) {
      const uint32_t blocks = std::min(l.hasMoe ? options_.aneGdpMoeBlocks : options_.aneGdpDenseBlocks,
                                       qkvgStride / kAneBlockWidth);
      if (blocks > 0) {
        specs[i] = {&l.qkvg.blocks().segments.front(), qkvgStride, blocks};
        totalBlocks += blocks;
      }
    } else if (l.hasMoe && options_.aneDsaMoe) {
      specs[i] = {&l.dsaQkv.blocks().segments.front(), dsaQkvStride, 1u};
      totalBlocks += 1u;
    }
  }
  if (!totalBlocks) return;

  aneMixer_ = std::make_unique<ops::AneNemoMixer>(backend_, specs, kAneBlockWidth, options_.aneMinRows,
                                                  options_.maxChunkRows);
}

void NemoChonkModel::initAneFfn() {
  if (!options_.aneFfn || !options_.aneFfnBlockCols) return;
  if (const auto why = ops::AneNemoMixer::unavailable()) {
    logWarning("NemoChonk ANE FFN disabled (", *why, ")");
    return;
  }
  const uint32_t blockCols = options_.aneFfnBlockCols;
  std::vector<ops::NemoAneFfnLayer> specs(layers_.size());
  uint32_t totalBlocks = 0;
  for (size_t i = 0; i < layers_.size(); ++i) {
    const LayerWeights &l = layers_[i];
    if (l.hasDenseFfn && options_.aneDenseFfnBlocks > 0) {
      const uint32_t maxBlocks = (config_.denseFfn - 64u) / blockCols;
      const uint32_t blocks = std::min(options_.aneDenseFfnBlocks, maxBlocks);
      if (blocks > 0 && (config_.denseFfn - blocks * blockCols) % 64u == 0) {
        specs[i] = {&l.ffnUp, &l.ffnDown, blocks};
        totalBlocks += blocks;
      }
    } else if (l.hasMoe && options_.aneSharedFfnBlocks > 0) {
      const uint32_t maxBlocks = (config_.moeExpertFfn - 64u) / blockCols;
      const uint32_t blocks = std::min(options_.aneSharedFfnBlocks, maxBlocks);
      if (blocks > 0 && (config_.moeExpertFfn - blocks * blockCols) % 64u == 0) {
        specs[i] = {&l.sharedUp, &l.sharedDown, blocks};
        totalBlocks += blocks;
      }
    }
  }
  if (!totalBlocks) return;

  aneFfn_ = std::make_unique<ops::AneNemoFfn>(backend_, specs, blockCols, config_.reluClamp, options_.aneMinRows,
                                              options_.maxChunkRows);
}

void NemoChonkModel::addShortcutMoe(metal::CommandGraph &graph, const LayerWeights &l, uint32_t rows,
                                    const metal::MetalBuffer *shortcutIn) const {
  const uint32_t H = config_.hidden;
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;
  const metal::MetalBuffer &shortcut = shortcutIn ? *shortcutIn : shortcutOut_;

  const ops::FloatTile rTile = lin.ggufFloatTile(rows, config_.experts, ops::QuantizedSegment::kFloat32);
  ops::addGgufFloat(graph, shortcut, l.router, moeScratch_.groupedInput, rows,
                    SPLASH_MOE_WIDE_EXPERT_SLOTS, 0, ops::FloatOutput::Float32, rTile);

  const uint32_t tileRows = (rows > 32) ? 32u : 8u;
  const uint32_t upCols = config_.moeExpertFfn / GGUF_TILE_COLUMNS;
  const uint32_t dnCols = config_.moeLatent / GGUF_TILE_COLUMNS;
  const uint32_t maxTiles = static_cast<uint32_t>(std::min<uint64_t>(
      uint64_t{rows} * config_.expertsPerToken / tileRows + config_.experts,
      uint64_t{rows} * config_.expertsPerToken));

  ops::resident::addBiasedRouteAndGroup(
      graph, moeScratch_, l.expProbsB, slotTable_,
      MoeBiasedRouteParams{{rows, H, config_.experts, config_.expertsPerToken}, config_.routedScale},
      MoeGroupParams{rows, config_.expertsPerToken, tileRows, config_.experts, upCols, dnCols, 0, 0, 0});

  addLinear(graph, shortcut, l.latentDown, moeLatent_, rows);
  ops::resident::addLatentExperts(graph, moeLatent_, moeScratch_, slotTable_, expertScales_, l.expertChunks,
                                  l.ffnRoutedNorm, moeNormed_, rows, tileRows, maxTiles, config_.moeLatent,
                                  config_.moeExpertFfn, config_.experts, config_.expertsPerToken, l.routedUp.formatId,
                                  l.routedDown.formatId, config_.rmsEps, useMmaMoe_);
  addLinear(graph, moeNormed_, l.latentUp, routedOut_, rows);
}

void NemoChonkModel::reset() {
  for (GdpState &s : gdpStates_) {
    std::memset(s.convState.contents(), 0, s.convState.sizeBytes());
    std::memset(s.ssmState.contents(), 0, s.ssmState.sizeBytes());
  }
  auto *pages = static_cast<uint32_t *>(pageTableBuf_.contents());
  for (uint32_t i = 0; i < totalPages_; ++i) pages[i] = i;
  std::memset(dsaTopkScratch_.contents(), 0, dsaTopkScratch_.sizeBytes());
  if (mtpEnabled_) {
    std::memset(predTopkScratch_.contents(), 0, predTopkScratch_.sizeBytes());
    std::memset(mtpHidden_.contents(), 0, mtpHidden_.sizeBytes());
  }
  verifyRows_ = 0;
  position_ = 0;
}

void NemoChonkModel::copyPage(uint32_t from, uint32_t to) {
  if (std::max(from, to) >= totalPages_) throw std::out_of_range("NemoChonk KV page out of range");
  if (from == to) return;
  const auto copyState = [&](DsaState &st) {
    const auto copyBuf = [&](const metal::MetalBuffer &buf) {
      const size_t pageBytes = buf.sizeBytes() / totalPages_;
      auto *base = static_cast<uint8_t *>(buf.contents());
      std::memmove(base + size_t{to} * pageBytes, base + size_t{from} * pageBytes, pageBytes);
    };
    copyBuf(st.kCache);
    copyBuf(st.kScales);
    copyBuf(st.vCache);
    copyBuf(st.vScales);
    copyBuf(st.ikCache);
    copyBuf(st.ikScales);
  };
  for (DsaState &st : dsaStates_) copyState(st);
  if (mtpEnabled_) copyState(predDsa_);
}

void NemoChonkModel::clearPage(uint32_t page) {
  if (page >= totalPages_) throw std::out_of_range("NemoChonk KV page out of range");
  const auto zeroState = [&](DsaState &st) {
    const auto zeroBuf = [&](const metal::MetalBuffer &buf) {
      const size_t pageBytes = buf.sizeBytes() / totalPages_;
      std::memset(static_cast<uint8_t *>(buf.contents()) + size_t{page} * pageBytes, 0, pageBytes);
    };
    zeroBuf(st.kCache);
    zeroBuf(st.kScales);
    zeroBuf(st.vCache);
    zeroBuf(st.vScales);
    zeroBuf(st.ikCache);
    zeroBuf(st.ikScales);
  };
  for (DsaState &st : dsaStates_) zeroState(st);
  if (mtpEnabled_) zeroState(predDsa_);
}

uint64_t NemoChonkModel::stateSnapshotBytes(const NemoChonkConfig &config, uint32_t gdpLayers) noexcept {
  return uint64_t{gdpLayers} * (convStateBytes(config) + ssmStateBytes(config));
}

uint64_t NemoChonkModel::snapshotBytes() const noexcept {
  // With the built-in MTP predictor the snapshot also carries the predictor's
  // hidden input (the last committed row's readout); its own KV lives in pages.
  const uint64_t hiddenBytes = mtpEnabled_ ? uint64_t{config_.hidden} * sizeof(uint16_t) : 0;
  return stateSnapshotBytes(config_, static_cast<uint32_t>(gdpStates_.size())) + hiddenBytes;
}

void NemoChonkModel::captureState(std::span<uint8_t> dst) const {
  if (dst.size() != snapshotBytes())
    throw std::invalid_argument("invalid NemoChonk state snapshot size");
  const uint64_t convBytes = convStateBytes(config_);
  const uint64_t ssmBytes = ssmStateBytes(config_);
  size_t off = 0;
  for (const GdpState &s : gdpStates_) {
    if (s.convState.sizeBytes() != convBytes || s.ssmState.sizeBytes() != ssmBytes)
      throw std::logic_error("NemoChonk GDP state buffers do not match model shapes");
    std::memcpy(dst.data() + off, s.convState.contents(), convBytes);
    off += convBytes;
    std::memcpy(dst.data() + off, s.ssmState.contents(), ssmBytes);
    off += ssmBytes;
  }
  if (mtpEnabled_) {
    const auto hiddenBytes = uint64_t{config_.hidden} * sizeof(uint16_t);
    std::memcpy(dst.data() + off, mtpHidden_.contents(), hiddenBytes);
    off += hiddenBytes;
  }
}

void NemoChonkModel::restoreState(uint32_t boundary, std::span<const uint8_t> src) {
  if (boundary > options_.maxSeqLen || src.size() != snapshotBytes())
    throw std::invalid_argument("invalid NemoChonk state restore");
  const uint64_t convBytes = convStateBytes(config_);
  const uint64_t ssmBytes = ssmStateBytes(config_);
  size_t off = 0;
  for (GdpState &s : gdpStates_) {
    if (s.convState.sizeBytes() != convBytes || s.ssmState.sizeBytes() != ssmBytes)
      throw std::logic_error("NemoChonk GDP state buffers do not match model shapes");
    std::memcpy(s.convState.contents(), src.data() + off, convBytes);
    off += convBytes;
    std::memcpy(s.ssmState.contents(), src.data() + off, ssmBytes);
    off += ssmBytes;
  }
  if (mtpEnabled_) {
    const auto hiddenBytes = uint64_t{config_.hidden} * sizeof(uint16_t);
    std::memcpy(mtpHidden_.contents(), src.data() + off, hiddenBytes);
    off += hiddenBytes;
  }
  // The top-k radix scratch is seeded once per sequence; a restored sequence
  // starts from the same clean scratch as a fresh one at `boundary`.
  std::memset(dsaTopkScratch_.contents(), 0, dsaTopkScratch_.sizeBytes());
  if (mtpEnabled_) std::memset(predTopkScratch_.contents(), 0, predTopkScratch_.sizeBytes());
  verifyRows_ = 0;
  position_ = boundary;
}

ops::PreparedInput NemoChonkModel::addLinear(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                                             const ops::Projection &proj, const metal::MetalBuffer &output,
                                             uint32_t rows, ops::PreparedInput prepared) const {
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;
  const ops::LinearPlan plan = lin.plan(proj, rows);
  ops::LinearBuffers bufs;
  bufs.input = input;
  bufs.output = output;
  bufs.scratch = linearScratch_;
  bufs.prepared = std::move(prepared);
  return lin.add(graph, std::move(bufs), proj, plan);
}

// Predictor KV cache fill for rows [firstPos, firstPos + rows): each row pairs the
// target token at position q + 1 with the readout at position q (the predictor's
// block-40 input) and only writes the predictor's sparse-attention KV row.
void NemoChonkModel::addPredictCacheFill(metal::CommandGraph &graph, uint32_t firstPos, uint32_t rows,
                                         const metal::MetalBuffer &tokenRows,
                                         const metal::MetalBuffer &hiddenRows) const {
  if (!rows) return;
  const LayerWeights &l = pred_.block;
  const uint32_t H = config_.hidden;
  const uint32_t dsaQkvStride = config_.attnHeads * config_.headDim + 2 * config_.headDim;
  ops::Embedding::add(graph, tokenRows, tokenEmbd_, subUpdate_, rows);
  ops::resident::addMtpPair(graph, subUpdate_, hiddenRows, pred_.enorm, pred_.hnorm, predPair_,
                            NemoMtpPairParams{rows, H, config_.rmsEps});
  addLinear(graph, predPair_, pred_.ehProj, normOut_, rows);
  ops::resident::addRmsNorm(graph, normOut_, l.attnNorm, shortcutOut_, NemoNormParams{rows, H, config_.rmsEps});
  const ops::PreparedInput prep = addLinear(graph, shortcutOut_, l.dsaQkv, dsaQkv_, rows);
  addLinear(graph, shortcutOut_, l.indexerK, dsaIkRaw_, rows, prep);
  ops::resident::addDsaWriteCache(graph, dsaQkv_, dsaIkRaw_, l.idxKNormW, l.idxKNormB, predDsa_.kCache,
                                  predDsa_.kScales, predDsa_.vCache, predDsa_.vScales, predDsa_.ikCache,
                                  predDsa_.ikScales, pageTableBuf_,
                                  NemoDsaWriteParams{rows, firstPos, dsaQkvStride, config_.headDim, config_.idxDim,
                                                     config_.lnEps});
}

// One full predictor (block 40) row at predictor position `pos`: pair norm + eh_proj,
// sparse attention over the predictor's own KV pages (kv_len = pos + 1), shared +
// routed FFN, shared-head norm, then the target LM head to pick the draft token on
// GPU. `outHidden` receives the predictor hidden (the next draft step's pair input).
void NemoChonkModel::addPredictStep(metal::CommandGraph &graph, uint32_t pos, const metal::MetalBuffer &tokenRow,
                                    const metal::MetalBuffer &hidden, const metal::MetalBuffer &outHidden,
                                    const metal::MetalBuffer &draftToken) const {
  const LayerWeights &l = pred_.block;
  const DsaState &st = predDsa_;
  const uint32_t H = config_.hidden;
  const uint32_t dsaQkvStride = config_.attnHeads * config_.headDim + 2 * config_.headDim;
  const uint32_t kvLen = pos + 1;
  ops::Embedding::add(graph, tokenRow, tokenEmbd_, predEmb_, 1);
  ops::resident::addMtpPair(graph, predEmb_, hidden, pred_.enorm, pred_.hnorm, predPair_,
                            NemoMtpPairParams{1, H, config_.rmsEps});
  addLinear(graph, predPair_, pred_.ehProj, predX_, 1);
  // The routed MoE reads the pre-attention shortcut (rmsnorm with ffn_pre_exp_norm).
  ops::resident::addRmsNorm(graph, predX_, l.ffnPreExpNorm, predShortcut_, NemoNormParams{1, H, config_.rmsEps});
  ops::resident::addRmsNorm(graph, predX_, l.attnNorm, predInput_, NemoNormParams{1, H, config_.rmsEps});
  const ops::PreparedInput prep = addLinear(graph, predInput_, l.dsaQkv, dsaQkv_, 1);
  addLinear(graph, predInput_, l.indexerK, dsaIkRaw_, 1, prep);
  ops::resident::addDsaWriteCache(graph, dsaQkv_, dsaIkRaw_, l.idxKNormW, l.idxKNormB, st.kCache, st.kScales,
                                  st.vCache, st.vScales, st.ikCache, st.ikScales, pageTableBuf_,
                                  NemoDsaWriteParams{1, pos, dsaQkvStride, config_.headDim, config_.idxDim,
                                                     config_.lnEps});
  if (kvLen > config_.idxTopK) {
    ops::resident::addLayerNorm(graph, predInput_, l.idxQNormW, l.idxQNormB, dsaIqIn_,
                                NemoNormParams{1, H, config_.lnEps});
    addLinear(graph, dsaIqIn_, l.indexerQB, dsaIq_, 1);
    const ops::FloatTile iwTile = linearDecode_.ggufFloatTile(1, 8, ops::QuantizedSegment::kFloat32);
    ops::addGgufFloat(graph, predInput_, l.indexerProj, dsaIw_, 1, 8, 0, ops::FloatOutput::Float32, iwTile);
    const float weightScale = 1.0f / std::sqrt(float(config_.idxDim * config_.idxHeads));
    const uint64_t topkRowBytes = uint64_t{config_.idxTopK} * sizeof(uint32_t);
    const metal::MetalBuffer subTopk = backend_.view(dsaTopk_, 0, topkRowBytes);
    const NemoDsaIndexerParams idxP{1, pos, kvLen, config_.idxTopK, config_.idxHeads, config_.idxDim,
                                    totalPositions_, 8, weightScale};
    ops::resident::addDsaIndexerChunk(graph, dsaIq_, st.ikCache, st.ikScales, dsaIw_, dsaScores_, pageTableBuf_,
                                      predTopkScratch_, subTopk, idxP);
  }
  const float attnScale = 1.0f / std::sqrt(float(config_.headDim));
  const uint32_t effKeys = std::min(kvLen, config_.idxTopK);
  const uint32_t splits = std::clamp((effKeys + 15u) / 16u, 1u, kMaxDecodeSplits);
  const NemoDsaMqaParams mqaP{1, pos, kvLen, config_.idxTopK, config_.attnHeads, config_.headDim, dsaQkvStride,
                              splits, attnScale};
  ops::resident::addDsaMqaDecode(graph, dsaQkv_, st.kCache, st.kScales, st.vCache, st.vScales, dsaTopk_,
                                 dsaPartialM_, dsaPartialL_, dsaPartialO_, pageTableBuf_, dsaAttnOut_, mqaP);
  addLinear(graph, dsaAttnOut_, l.dsaWo, predUpdate_, 1);
  ops::resident::addBf16AddInplace(graph, predX_, predUpdate_, H);
  // FFN: shared expert on the post-attention norm, routed MoE on the shortcut.
  ops::resident::addRmsNorm(graph, predX_, l.ffnNorm, predInput_, NemoNormParams{1, H, config_.rmsEps});
  addShortcutMoe(graph, l, 1, &predShortcut_);
  addLinear(graph, predInput_, l.sharedUp, denseInter_, 1);
  ops::resident::addClampedRelu2(graph, denseInter_,
                                 NemoClampedRelu2Params{config_.moeExpertFfn, config_.reluClamp, 1.0f / config_.reluClamp});
  addLinear(graph, denseInter_, l.sharedDown, predUpdate_, 1);
  ops::resident::addBf16AddInplace(graph, predX_, predUpdate_, H);
  ops::resident::addBf16AddInplace(graph, predX_, routedOut_, H);
  ops::resident::addRmsNorm(graph, predX_, pred_.sharedHeadNorm, outHidden, NemoNormParams{1, H, config_.rmsEps});
  // Draft token: target LM head on the predictor hidden, argmax reduced to one id.
  addLinear(graph, outHidden, lmHead_, logitsF32_, 1);
  ops::resident::addArgmaxF32(graph, logitsF32_, argmaxBuf_, config_.vocab, NEMO_ALLOW_ALL, kArgmaxGroups);
  ops::resident::addArgmaxReduce(graph, argmaxBuf_, draftToken, kArgmaxGroups);
}

NemoPendingCommand NemoChonkModel::submitChunkImpl(std::span<const uint32_t> tokens, bool computeLogits,
                                                   uint32_t verifyProposals, std::span<const uint32_t> pages,
                                                   metal::CommandCompletion completion, uint32_t argmaxAllowMask) {
  if (weightMemory_->released())
    throw std::logic_error("NemoChonk command submitted while weights are released");
  const uint32_t rows = verifyProposals ? 1u + verifyProposals : static_cast<uint32_t>(tokens.size());
  if (!rows || rows > options_.maxChunkRows)
    throw std::invalid_argument("invalid NemoChonk chunk rows");
  if (verifyProposals && (!mtpEnabled_ || verifyProposals > mtpMaxDepth_ || tokens.size() != 1))
    throw std::invalid_argument("invalid NemoChonk MTP verify chunk");
  if (position_ + rows > options_.maxSeqLen)
    throw std::runtime_error("NemoChonk sequence exceeds maxSeqLen");
  for (uint32_t token : tokens) {
    if (token >= config_.vocab) throw std::invalid_argument("NemoChonk token id outside vocabulary");
  }
  if (!pages.empty()) {
    const size_t needed = (uint64_t{position_} + rows + kv::kPageTokens - 1) / kv::kPageTokens;
    if (pages.size() < needed) throw std::invalid_argument("NemoChonk page table too short");
    pages = pages.first(needed);
    for (uint32_t p : pages) {
      if (p >= totalPages_) throw std::invalid_argument("NemoChonk cache page out of range");
    }
    std::memcpy(pageTableBuf_.contents(), pages.data(), pages.size_bytes());
  }

  // Row 0 holds the anchor token; an MTP verify chunk's draft rows are written
  // into tokensBuf_[1..proposals] on GPU by the draft loop below.
  std::memcpy(tokensBuf_.contents(), tokens.data(), tokens.size_bytes());

  const bool useAneMixer = !verifyProposals && aneMixer_ && aneMixer_->offloads(rows) && aneMixer_->begin();
  const bool useAneFfn = !verifyProposals && aneFfn_ && aneFfn_->offloads(rows) && aneFfn_->begin();
  metal::CommandGraph graph((useAneMixer || useAneFfn) ? 2048 : 1024);
  const uint32_t H = config_.hidden;
  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;
  const uint32_t dsaQkvStride = config_.attnHeads * config_.headDim + 2 * config_.headDim;
  const uint32_t kvLen = position_ + rows;
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;

  try {
    // 0. MTP draft loop: the predictor proposes `verifyProposals` tokens after the
    // anchor row; each step's argmax token lands in tokensBuf_[j + 1] on GPU and is
    // then verified by the target rows below.
    if (verifyProposals) {
      if (position_ == 0) throw std::logic_error("NemoChonk MTP verify needs a non-empty context");
      const uint64_t rowH = uint64_t{predRows_} * H * sizeof(uint16_t);
      for (uint32_t j = 0; j < verifyProposals; ++j) {
        const uint32_t pos = position_ - 1 + j;
        const metal::MetalBuffer tok = backend_.view(tokensBuf_, uint64_t{j} * sizeof(uint32_t), sizeof(uint32_t));
        const metal::MetalBuffer draftTok =
            backend_.view(tokensBuf_, uint64_t{j + 1} * sizeof(uint32_t), sizeof(uint32_t));
        const metal::MetalBuffer hidden =
            j == 0 ? mtpHidden_ : backend_.view(predHidden_, uint64_t{(j - 1) & 1u} * rowH, rowH);
        const metal::MetalBuffer outH = backend_.view(predHidden_, uint64_t{j & 1u} * rowH, rowH);
        addPredictStep(graph, pos, tok, hidden, outH, draftTok);
      }
    }

    // 1. Token embeddings -> fused init + layer 0 pre-mixer wide residual read + RMSNorm.
    ops::Embedding::add(graph, tokensBuf_, tokenEmbd_, subUpdate_, rows);
    {
      const LayerWeights &l0 = layers_[0];
      ops::resident::addWideInitReadRms(graph, subUpdate_, streams_, l0.hcAttnRead, l0.attnNorm, normOut_,
                                        l0.hasMoe ? l0.hcMoeRead : l0.hcAttnRead,
                                        l0.hasMoe ? l0.ffnPreExpNorm : l0.attnNorm, shortcutOut_,
                                        NemoWideReadParams{rows, H, config_.rmsEps, l0.hasMoe ? 1u : 0u, 0u});
    }

    // 2. Run all 40 layers with fused wide-residual write+read boundaries and optional ANE mixer/FFN offload.
    for (uint32_t il = 0; il < config_.blocks; ++il) {
      const LayerWeights &l = layers_[il];
      const bool aneLayer = useAneMixer && aneMixer_->offloadsLayer(il);
      bool shortcutMoeRan = false;

      if (!l.isDsa) {
        // GDP mixer.
        const GdpState &st = gdpStates_[l.gdpIndex];
        if (aneLayer) {
          aneMixer_->start(graph, il, normOut_, rows);
          // Concurrently on GPU while ANE computes offloaded qkvg [4608, 3072] blocks:
          // run any remaining GPU qkvg columns + ba, plus the ENTIRE Shortcut MoE on MoE layers!
          ops::PreparedInput prep{};
          if (const auto &gp = aneMixer_->gpuProjection(il)) {
            prep = addLinear(graph, normOut_, *gp, qkvg_, rows);
          }
          addLinear(graph, normOut_, l.ba, ba_, rows, prep);
          if (l.hasMoe) {
            addShortcutMoe(graph, l, rows);
            shortcutMoeRan = true;
          }
          aneMixer_->join(graph, qkvg_);
        } else {
          const ops::PreparedInput prep = addLinear(graph, normOut_, l.qkvg, qkvg_, rows);
          addLinear(graph, normOut_, l.ba, ba_, rows, prep);
        }

        const NemoGdpParams gp{rows, config_.ssmHeads, config_.ssmKeyDim, config_.ssmValDim,
                               config_.householder, config_.ssmConvK, convChannels, qkvgStride, 128, config_.rmsEps,
                               0u, 0u};
        if (rows == 1) {
          ops::resident::addGdpDecodeFused(graph, qkvg_, ba_, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm, st.convState,
                                           st.ssmState, gdpGated_, gp, st.convState, st.ssmState);
        } else if (verifyProposals) {
          // Verify chunk: run each row through the single-token fused decode kernel
          // so every row and the state match one-row decode steps bit for bit (the
          // prefill scan sums its Householder dots in a different order, which can
          // flip a near-tie and break greedy losslessness), and keep the state
          // after each row 0..proposals-1 for commitVerified to roll back to.
          const uint64_t qkvgRowBytes = uint64_t{qkvgStride} * sizeof(uint16_t);
          const uint64_t baRowBytes = uint64_t{128} * sizeof(uint16_t);
          const uint64_t outRowBytes = uint64_t{config_.ssmInner} * sizeof(uint16_t);
          const metal::MetalBuffer &convSnap = gdpConvSnaps_[l.gdpIndex];
          const metal::MetalBuffer &ssmSnap = gdpSsmSnaps_[l.gdpIndex];
          for (uint32_t r = 0; r < rows; ++r) {
            const metal::MetalBuffer rowQkvg = backend_.view(qkvg_, uint64_t{r} * qkvgRowBytes, qkvgRowBytes);
            const metal::MetalBuffer rowBa = backend_.view(ba_, uint64_t{r} * baRowBytes, baRowBytes);
            const metal::MetalBuffer rowOut = backend_.view(gdpGated_, uint64_t{r} * outRowBytes, outRowBytes);
            NemoGdpParams gpr = gp;
            gpr.tokens = 1;
            gpr.capture_slots = r < verifyProposals ? 1u : 0u;
            gpr.capture_base = r;
            ops::resident::addGdpDecodeFused(graph, rowQkvg, rowBa, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm,
                                             st.convState, st.ssmState, rowOut, gpr, convSnap, ssmSnap);
          }
        } else {
          ops::resident::addGdpPrefill(graph, qkvg_, ba_, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm, st.convState,
                                       st.ssmState, convOut_, gdpBeta_, gdpDecay_, gdpOutF32_, gdpGated_, gp,
                                       st.convState, st.ssmState);
        }
        addLinear(graph, gdpGated_, l.wo, subUpdate_, rows);
      } else {
        // DSA sparse MQA mixer.
        const DsaState &st = dsaStates_[l.dsaIndex];
        if (aneLayer) {
          aneMixer_->start(graph, il, normOut_, rows);
          // Concurrently on GPU while ANE computes dsaQkv [4608, 3072]:
          // run indexerK + the ENTIRE Shortcut MoE on DSA+MoE layers!
          addLinear(graph, normOut_, l.indexerK, dsaIkRaw_, rows);
          if (l.hasMoe) {
            addShortcutMoe(graph, l, rows);
            shortcutMoeRan = true;
          }
          aneMixer_->join(graph, dsaQkv_);
        } else {
          const ops::PreparedInput prep = addLinear(graph, normOut_, l.dsaQkv, dsaQkv_, rows);
          addLinear(graph, normOut_, l.indexerK, dsaIkRaw_, rows, prep);
        }

        ops::resident::addDsaWriteCache(
            graph, dsaQkv_, dsaIkRaw_, l.idxKNormW, l.idxKNormB, st.kCache, st.kScales, st.vCache, st.vScales,
            st.ikCache, st.ikScales, pageTableBuf_,
            NemoDsaWriteParams{rows, position_, dsaQkvStride, config_.headDim, config_.idxDim, config_.lnEps});

        if (kvLen > config_.idxTopK) {
          ops::resident::addLayerNorm(graph, normOut_, l.idxQNormW, l.idxQNormB, dsaIqIn_,
                                      NemoNormParams{rows, H, config_.lnEps});
          addLinear(graph, dsaIqIn_, l.indexerQB, dsaIq_, rows);

          const ops::FloatTile iwTile = lin.ggufFloatTile(rows, 8, ops::QuantizedSegment::kFloat32);
          ops::addGgufFloat(graph, normOut_, l.indexerProj, dsaIw_, rows, 8, 0, ops::FloatOutput::Float32, iwTile);

          const float weightScale = 1.0f / std::sqrt(float(config_.idxDim * config_.idxHeads));
          if (verifyProposals) {
            // Verify chunk: one single-row indexer per row, so the scores and the
            // top-k selection come from the exact kernels a one-row decode step
            // uses (the batched top-k ranks ties its own way).
            const uint64_t iqRowBytes = uint64_t{config_.idxHeads} * config_.idxDim * sizeof(uint16_t);
            const uint64_t iwRowBytes = uint64_t{8} * sizeof(float);
            const uint64_t topkRowBytes = uint64_t{config_.idxTopK} * sizeof(uint32_t);
            for (uint32_t r = 0; r < rows; ++r) {
              const metal::MetalBuffer rowIq = backend_.view(dsaIq_, uint64_t{r} * iqRowBytes, iqRowBytes);
              const metal::MetalBuffer rowIw = backend_.view(dsaIw_, uint64_t{r} * iwRowBytes, iwRowBytes);
              const metal::MetalBuffer rowTopk = backend_.view(dsaTopk_, uint64_t{r} * topkRowBytes, topkRowBytes);
              const NemoDsaIndexerParams idxP{1, position_ + r, position_ + r + 1, config_.idxTopK, config_.idxHeads,
                                              config_.idxDim, totalPositions_, 8, weightScale};
              ops::resident::addDsaIndexerChunk(graph, rowIq, st.ikCache, st.ikScales, rowIw, dsaScores_, pageTableBuf_,
                                                dsaTopkScratch_, rowTopk, idxP);
            }
          } else {
            for (uint32_t rowOff = 0; rowOff < rows; rowOff += kScoreRows) {
              const uint32_t subRows = std::min(kScoreRows, rows - rowOff);
              const uint64_t iqRowBytes = uint64_t{config_.idxHeads} * config_.idxDim * sizeof(uint16_t);
              const uint64_t iwRowBytes = uint64_t{8} * sizeof(float);
              const uint64_t topkRowBytes = uint64_t{config_.idxTopK} * sizeof(uint32_t);
              const metal::MetalBuffer subIq =
                  backend_.view(dsaIq_, uint64_t{rowOff} * iqRowBytes, uint64_t{subRows} * iqRowBytes);
              const metal::MetalBuffer subIw =
                  backend_.view(dsaIw_, uint64_t{rowOff} * iwRowBytes, uint64_t{subRows} * iwRowBytes);
              const metal::MetalBuffer subTopk =
                  backend_.view(dsaTopk_, uint64_t{rowOff} * topkRowBytes, uint64_t{subRows} * topkRowBytes);
              const NemoDsaIndexerParams idxP{subRows, position_ + rowOff, kvLen, config_.idxTopK, config_.idxHeads,
                                              config_.idxDim, totalPositions_, 8, weightScale};
              ops::resident::addDsaIndexerChunk(graph, subIq, st.ikCache, st.ikScales, subIw, dsaScores_, pageTableBuf_,
                                                dsaTopkScratch_, subTopk, idxP);
            }
          }
        }

        const float attnScale = 1.0f / std::sqrt(float(config_.headDim));
        if (verifyProposals) {
          // Verify chunk: one single-row attention per row, with that row's own
          // position, key count and split count, so each row's mixer output is
          // bit-identical to a one-row decode step at the same position.
          const uint64_t qkvRowBytes = uint64_t{dsaQkvStride} * sizeof(uint16_t);
          const uint64_t topkRowBytes = uint64_t{config_.idxTopK} * sizeof(uint32_t);
          const uint64_t outRowBytes = uint64_t{config_.attnHeads} * config_.headDim * sizeof(uint16_t);
          for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t pos = position_ + r;
            const uint32_t rowKvLen = pos + 1;
            const uint32_t effKeys = std::min(rowKvLen, config_.idxTopK);
            const uint32_t splits = std::clamp((effKeys + 15u) / 16u, 1u, kMaxDecodeSplits);
            const metal::MetalBuffer rowQkv = backend_.view(dsaQkv_, uint64_t{r} * qkvRowBytes, qkvRowBytes);
            const metal::MetalBuffer rowTopk = backend_.view(dsaTopk_, uint64_t{r} * topkRowBytes, topkRowBytes);
            const metal::MetalBuffer rowOut = backend_.view(dsaAttnOut_, uint64_t{r} * outRowBytes, outRowBytes);
            const NemoDsaMqaParams mqaP{1, pos, rowKvLen, config_.idxTopK, config_.attnHeads, config_.headDim,
                                        dsaQkvStride, splits, attnScale};
            ops::resident::addDsaMqaDecode(graph, rowQkv, st.kCache, st.kScales, st.vCache, st.vScales, rowTopk,
                                           dsaPartialM_, dsaPartialL_, dsaPartialO_, pageTableBuf_, rowOut, mqaP);
          }
        } else if (rows < kDsaDecodeRowCutoff) {
          const uint32_t effKeys = std::min(kvLen, config_.idxTopK);
          const uint32_t splits = std::clamp((effKeys + 15u) / 16u, 1u, kMaxDecodeSplits);
          const NemoDsaMqaParams mqaP{rows, position_, kvLen, config_.idxTopK, config_.attnHeads,
                                      config_.headDim, dsaQkvStride, splits, attnScale};
          ops::resident::addDsaMqaDecode(graph, dsaQkv_, st.kCache, st.kScales, st.vCache, st.vScales, dsaTopk_,
                                         dsaPartialM_, dsaPartialL_, dsaPartialO_, pageTableBuf_, dsaAttnOut_, mqaP);
        } else {
          const NemoDsaMqaParams mqaP{rows, position_, kvLen, config_.idxTopK, config_.attnHeads,
                                      config_.headDim, dsaQkvStride, 1, attnScale};
          ops::resident::addDsaMqaPrefill(graph, dsaQkv_, st.kCache, st.kScales, st.vCache, st.vScales, dsaTopk_,
                                          dsaAttnOut_, pageTableBuf_, mqaP);
        }
        addLinear(graph, dsaAttnOut_, l.dsaWo, subUpdate_, rows);
      }

      if (!l.hasDenseFfn && !l.hasMoe) {
        // No FFN in this block: fuse mixer write directly with next block's pre-mixer read (+ shortcut).
        if (il + 1 < config_.blocks) {
          const LayerWeights &nxt = layers_[il + 1];
          ops::resident::addWideWriteReadRms(graph, streams_, subUpdate_, subUpdate_, l.hcAttnMix, l.hcAttnWrite,
                                             nxt.hcAttnRead, nxt.attnNorm, normOut_,
                                             nxt.hasMoe ? nxt.hcMoeRead : nxt.hcAttnRead,
                                             nxt.hasMoe ? nxt.ffnPreExpNorm : nxt.attnNorm, shortcutOut_,
                                             NemoWideReadParams{rows, H, config_.rmsEps, nxt.hasMoe ? 1u : 0u, 0u});
        } else {
          ops::resident::addWideWrite(graph, streams_, subUpdate_, l.hcAttnMix, l.hcAttnWrite,
                                      NemoWideWriteParams{rows, H});
        }
        continue;
      }

      // Fuse mixer write + FFN pre-norm read.
      ops::resident::addWideWriteReadRms(graph, streams_, subUpdate_, subUpdate_, l.hcAttnMix, l.hcAttnWrite,
                                         l.hcFfnRead, l.ffnNorm, normOut_, l.hcFfnRead, l.ffnNorm, normOut_,
                                         NemoWideReadParams{rows, H, config_.rmsEps, 0u, 0u});

      bool routedFused = false;
      const bool aneFfnLayer =
          useAneFfn && aneFfn_->offloadsLayer(il) &&
          linearPrefill_.plan(aneFfn_->gpuDown(il), rows, ops::LinearEpilogue::Residual).configuration().splits == 1;

      if (l.hasDenseFfn) {
        if (aneFfnLayer) {
          aneFfn_->start(graph, il, normOut_, rows);
          const uint32_t gpuCols = aneFfn_->gpuChannels(il);
          addLinear(graph, normOut_, aneFfn_->gpuUp(il), denseInter_, rows);
          const uint64_t count = uint64_t{rows} * gpuCols;
          ops::resident::addClampedRelu2(graph, denseInter_,
                                         NemoClampedRelu2Params{count, config_.reluClamp, 1.0f / config_.reluClamp});
          linearPrefill_.addResidualProjection(graph, denseInter_, aneFfn_->gpuDown(il), zeroHidden_, subUpdate_,
                                               rows, linearScratch_);
          aneFfn_->join(graph, subUpdate_);
        } else {
          addLinear(graph, normOut_, l.ffnUp, denseInter_, rows);
          const uint64_t count = uint64_t{rows} * config_.denseFfn;
          ops::resident::addClampedRelu2(graph, denseInter_,
                                         NemoClampedRelu2Params{count, config_.reluClamp, 1.0f / config_.reluClamp});
          addLinear(graph, denseInter_, l.ffnDown, subUpdate_, rows);
        }
      } else {
        if (!shortcutMoeRan) {
          addShortcutMoe(graph, l, rows);
        }
        // Shared expert on post-mixer normOut_.
        if (aneFfnLayer) {
          aneFfn_->start(graph, il, normOut_, rows);
          const uint32_t gpuCols = aneFfn_->gpuChannels(il);
          addLinear(graph, normOut_, aneFfn_->gpuUp(il), denseInter_, rows);
          const uint64_t shCount = uint64_t{rows} * gpuCols;
          ops::resident::addClampedRelu2(graph, denseInter_,
                                         NemoClampedRelu2Params{shCount, config_.reluClamp, 1.0f / config_.reluClamp});
          // Fuse routedOut_ residual directly into the GPU leading-inputs down projection;
          // ANE join then adds the remaining channel partial into subUpdate_.
          linearPrefill_.addResidualProjection(graph, denseInter_, aneFfn_->gpuDown(il), routedOut_, subUpdate_,
                                               rows, linearScratch_);
          aneFfn_->join(graph, subUpdate_);
          routedFused = true;
        } else {
          addLinear(graph, normOut_, l.sharedUp, denseInter_, rows);
          const uint64_t shCount = uint64_t{rows} * config_.moeExpertFfn;
          ops::resident::addClampedRelu2(graph, denseInter_,
                                         NemoClampedRelu2Params{shCount, config_.reluClamp, 1.0f / config_.reluClamp});
          addLinear(graph, denseInter_, l.sharedDown, subUpdate_, rows);
        }
      }

      // Fuse FFN write (+ optional MoE routedOut_ add if not already fused into sharedDown) with next read.
      const uint32_t hasAdd = (l.hasMoe && !routedFused) ? 1u : 0u;
      if (il + 1 < config_.blocks) {
        const LayerWeights &nxt = layers_[il + 1];
        ops::resident::addWideWriteReadRms(graph, streams_, subUpdate_, hasAdd ? routedOut_ : subUpdate_, l.hcFfnMix,
                                           l.hcFfnWrite, nxt.hcAttnRead, nxt.attnNorm, normOut_,
                                           nxt.hasMoe ? nxt.hcMoeRead : nxt.hcAttnRead,
                                           nxt.hasMoe ? nxt.ffnPreExpNorm : nxt.attnNorm, shortcutOut_,
                                           NemoWideReadParams{rows, H, config_.rmsEps, nxt.hasMoe ? 1u : 0u, hasAdd});
      } else if (mtpEnabled_ && (verifyProposals || rows > 1)) {
        // Final layer (il == 39): with the MTP predictor every row's readout is
        // kept - verify rows feed the per-row argmaxes and the predictor fill,
        // prefill rows feed the predictor fill.
        ops::resident::addWideWriteReadRms(graph, streams_, subUpdate_, hasAdd ? routedOut_ : subUpdate_, l.hcFfnMix,
                                           l.hcFfnWrite, hcHeadRead_, outputNorm_, readouts_, hcHeadRead_, outputNorm_,
                                           readouts_, NemoWideReadParams{rows, H, config_.rmsEps, 0u, hasAdd});
      } else if (computeLogits) {
        // Final layer (il == 39): only row (rows - 1) needs the head readout!
        const uint64_t lastOff = uint64_t{rows - 1} * 3 * H * sizeof(float);
        const uint64_t lastUpdOff = uint64_t{rows - 1} * H * sizeof(uint16_t);
        const metal::MetalBuffer lastStream = backend_.view(streams_, lastOff, uint64_t{3} * H * sizeof(float));
        const metal::MetalBuffer lastUpd = backend_.view(subUpdate_, lastUpdOff, uint64_t{H} * sizeof(uint16_t));
        const metal::MetalBuffer lastAdd =
            hasAdd ? backend_.view(routedOut_, lastUpdOff, uint64_t{H} * sizeof(uint16_t)) : lastUpd;
        ops::resident::addWideWriteReadRms(graph, lastStream, lastUpd, lastAdd, l.hcFfnMix, l.hcFfnWrite, hcHeadRead_,
                                           outputNorm_, lastNormOut_, hcHeadRead_, outputNorm_, lastNormOut_,
                                           NemoWideReadParams{1, H, config_.rmsEps, 0u, hasAdd});
      }
    }

    // 3. LM head + GPU argmax (only on the final token of this call), or the MTP
    // verification's per-row logits and argmaxes.
    if (verifyProposals) {
      addLinear(graph, readouts_, lmHead_, verifyLogits_, rows);
      const uint64_t logitRow = uint64_t{config_.vocab} * sizeof(float);
      const uint64_t argRow = uint64_t{kArgmaxGroups} * sizeof(NemoArgmaxPartial);
      for (uint32_t r = 0; r < rows; ++r) {
        const metal::MetalBuffer rowLogits = backend_.view(verifyLogits_, uint64_t{r} * logitRow, logitRow);
        const metal::MetalBuffer rowArgmax = backend_.view(verifyArgmax_, uint64_t{r} * argRow, argRow);
        ops::resident::addArgmaxF32(graph, rowLogits, rowArgmax, config_.vocab, argmaxAllowMask, kArgmaxGroups);
      }
    } else if (computeLogits) {
      // An MTP-enabled multi-row chunk kept every row's readout in readouts_;
      // the final row is this call's head input.
      const metal::MetalBuffer logitIn =
          (mtpEnabled_ && rows > 1)
              ? backend_.view(readouts_, uint64_t{rows - 1} * H * sizeof(uint16_t), uint64_t{H} * sizeof(uint16_t))
              : lastNormOut_;
      addLinear(graph, logitIn, lmHead_, logitsF32_, 1);
      ops::resident::addArgmaxF32(graph, logitsF32_, argmaxBuf_, config_.vocab, argmaxAllowMask, kArgmaxGroups);
    }

    // 4. Predictor KV cache fill for the rows this chunk produced readouts for.
    if (mtpEnabled_) {
      if (verifyProposals) {
        // Rows q = position_ .. position_ + proposals - 1: pair (row r's token, row
        // r - 1's readout) for r = 1..proposals. (Row position_ - 1 was written by
        // draft step 0, pairing the anchor with the previous readout.)
        const metal::MetalBuffer tokRows =
            backend_.view(tokensBuf_, sizeof(uint32_t), uint64_t{verifyProposals} * sizeof(uint32_t));
        const metal::MetalBuffer hidRows = backend_.view(readouts_, 0, uint64_t{verifyProposals} * H * sizeof(uint16_t));
        addPredictCacheFill(graph, position_, verifyProposals, tokRows, hidRows);
      } else {
        // Row q = position_ - 1 pairs the chunk's first token with the previous
        // readout; rows q = position_.. come from this chunk's own readouts.
        if (position_ > 0) {
          const metal::MetalBuffer tok0 = backend_.view(tokensBuf_, 0, sizeof(uint32_t));
          addPredictCacheFill(graph, position_ - 1, 1, tok0, mtpHidden_);
        }
        if (rows > 1) {
          const metal::MetalBuffer tokRows =
              backend_.view(tokensBuf_, sizeof(uint32_t), uint64_t{rows - 1} * sizeof(uint32_t));
          const metal::MetalBuffer hidRows = backend_.view(readouts_, 0, uint64_t{rows - 1} * H * sizeof(uint16_t));
          addPredictCacheFill(graph, position_, rows - 1, tokRows, hidRows);
        }
      }
    }
  } catch (const std::exception &e) {
    if (useAneMixer) aneMixer_->cancelPending(e.what());
    if (useAneFfn) aneFfn_->cancelPending(e.what());
    throw;
  } catch (...) {
    if (useAneMixer) aneMixer_->cancelPending("exception while encoding NemoChonk command");
    if (useAneFfn) aneFfn_->cancelPending("exception while encoding NemoChonk command");
    throw;
  }

  if (useAneMixer && aneMixer_->hasJobs()) aneMixer_->enqueuePending();
  if (useAneFfn && aneFfn_->hasJobs()) aneFfn_->enqueuePending();
  metal::Command command = graph.command();
  // ANE offload splits a prefill chunk into >100 short hostBeside command buffers;
  // allow the residency heartbeat to keep all resident layer weights wired across them.
  command.renewResidency = useAneMixer || useAneFfn;
  metal::CommandTicket ticket = backend_.submitCommandAsync(command, std::move(completion));
  verifyRows_ = verifyProposals ? rows : 0;
  const bool readout = verifyProposals != 0 || computeLogits || (mtpEnabled_ && rows > 1);
  return NemoPendingCommand{std::move(ticket), rows, useAneMixer, useAneFfn, readout};
}

NemoPendingCommand NemoChonkModel::submitChunk(std::span<const uint32_t> tokens, bool computeLogits,
                                               std::span<const uint32_t> pages,
                                               metal::CommandCompletion completion, uint32_t argmaxAllowMask) {
  return submitChunkImpl(tokens, computeLogits, 0, pages, std::move(completion), argmaxAllowMask);
}

NemoPendingCommand NemoChonkModel::submitMtpChunk(uint32_t anchor, uint32_t proposals, std::span<const uint32_t> pages,
                                                  metal::CommandCompletion completion, uint32_t argmaxAllowMask) {
  return submitChunkImpl(std::span<const uint32_t>{&anchor, 1}, true, proposals, pages, std::move(completion),
                         argmaxAllowMask);
}

uint32_t NemoChonkModel::verifiedArgmax(uint32_t row) const {
  if (!mtpEnabled_ || row >= verifyRows_) throw std::out_of_range("NemoChonk verify row out of range");
  const auto *parts = static_cast<const NemoArgmaxPartial *>(verifyArgmax_.contents()) + uint64_t{row} * kArgmaxGroups;
  float bestV = -std::numeric_limits<float>::infinity();
  uint32_t bestI = UINT32_MAX;
  for (uint32_t g = 0; g < kArgmaxGroups; ++g) {
    if (std::isnan(parts[g].val) || parts[g].val == std::numeric_limits<float>::infinity()) return UINT32_MAX;
    if (parts[g].val > bestV || (parts[g].val == bestV && parts[g].idx < bestI)) {
      bestV = parts[g].val;
      bestI = parts[g].idx;
    }
  }
  return bestI;
}

uint32_t NemoChonkModel::draftedToken(uint32_t index) const {
  if (!mtpEnabled_ || verifyRows_ < 2 || index + 1 >= verifyRows_)
    throw std::out_of_range("NemoChonk draft token out of range");
  return static_cast<const uint32_t *>(tokensBuf_.contents())[index + 1];
}

void NemoChonkModel::commitVerified(uint32_t acceptedProposals, uint32_t proposals) {
  if (!mtpEnabled_ || verifyRows_ != 1u + proposals || acceptedProposals > proposals)
    throw std::invalid_argument("invalid NemoChonk MTP commit");
  // The verify chunk advanced every GDP state through all rows; put back the state
  // snapshot from after the last accepted row (all accepted: the live state is it).
  if (acceptedProposals < proposals) {
    if (proposals == 1 && acceptedProposals == 0 && mtpMaxDepth_ == 1) {
      // Depth one rolls back with a buffer swap rather than a 31 MiB copy. The single
      // snapshot slot holds exactly the state as of after row 0, and the live state is
      // the same size, so the snapshot becomes the live state and the old live buffer
      // becomes the snapshot target that the next verify overwrites.
      for (size_t i = 0; i < gdpStates_.size(); ++i) {
        std::swap(gdpStates_[i].convState, gdpConvSnaps_[i]);
        std::swap(gdpStates_[i].ssmState, gdpSsmSnaps_[i]);
      }
    } else {
      const uint64_t convBytes = convStateBytes(config_);
      const uint64_t ssmBytes = ssmStateBytes(config_);
      for (size_t i = 0; i < gdpStates_.size(); ++i) {
        GdpState &s = gdpStates_[i];
        std::memcpy(s.convState.contents(),
                    static_cast<const uint8_t *>(gdpConvSnaps_[i].contents()) + uint64_t{acceptedProposals} * convBytes,
                    convBytes);
        std::memcpy(s.ssmState.contents(),
                    static_cast<const uint8_t *>(gdpSsmSnaps_[i].contents()) + uint64_t{acceptedProposals} * ssmBytes,
                    ssmBytes);
      }
    }
  }
  // The next draft step's predictor hidden input is the last committed row's readout.
  const uint64_t rowBytes = uint64_t{config_.hidden} * sizeof(uint16_t);
  std::memcpy(mtpHidden_.contents(),
              static_cast<const uint8_t *>(readouts_.contents()) + uint64_t{acceptedProposals} * rowBytes, rowBytes);
  verifyRows_ = 0;
  position_ -= proposals - acceptedProposals;
}

NemoChonkStepStats NemoChonkModel::finishChunk(NemoPendingCommand &pending) {
  const metal::CommandTiming t = pending.ticket.wait();
  const bool okMixer = !pending.useAneMixer || aneMixer_->finish(t);
  const bool okFfn = !pending.useAneFfn || aneFfn_->finish(t);
  if (!okMixer) {
    throw std::runtime_error("NemoChonk ANE mixer failed: " + aneMixer_->reason());
  }
  if (!okFfn) {
    throw std::runtime_error("NemoChonk ANE FFN failed: " + aneFfn_->reason());
  }
  position_ += pending.rows;
  if (mtpEnabled_ && pending.readout) {
    // Keep the last row's readout as the predictor's hidden input. (A verify chunk
    // overwrites this with the accepted row's readout in commitVerified.)
    const uint64_t rowBytes = uint64_t{config_.hidden} * sizeof(uint16_t);
    const void *src = pending.rows > 1
                          ? static_cast<const uint8_t *>(readouts_.contents()) + uint64_t{pending.rows - 1} * rowBytes
                          : lastNormOut_.contents();
    std::memcpy(mtpHidden_.contents(), src, rowBytes);
  }
  return {t.gpuSeconds, t.wallSeconds};
}

NemoChonkStepStats NemoChonkModel::runChunk(std::span<const uint32_t> tokens, bool computeLogits) {
  NemoPendingCommand cmd = submitChunk(tokens, computeLogits, {}, {});
  return finishChunk(cmd);
}

NemoChonkStepStats NemoChonkModel::prefill(std::span<const uint32_t> tokens) {
  if (tokens.empty()) throw std::invalid_argument("empty prefill token span");
  NemoChonkStepStats total{};
  size_t off = 0;
  while (off < tokens.size()) {
    const size_t n = std::min<size_t>(options_.maxChunkRows, tokens.size() - off);
    const bool last = (off + n == tokens.size());
    const NemoChonkStepStats st = runChunk(tokens.subspan(off, n), last);
    total.gpuSeconds += st.gpuSeconds;
    total.wallSeconds += st.wallSeconds;
    off += n;
  }
  return total;
}

NemoChonkStepStats NemoChonkModel::decode(uint32_t token) {
  return runChunk({&token, 1}, true);
}

std::span<const float> NemoChonkModel::logits() const noexcept {
  return {static_cast<const float *>(logitsF32_.contents()), config_.vocab};
}

uint32_t NemoChonkModel::argmaxToken(bool *nonfinite) const noexcept {
  const auto *parts = static_cast<const NemoArgmaxPartial *>(argmaxBuf_.contents());
  float bestV = -std::numeric_limits<float>::infinity();
  uint32_t bestI = UINT32_MAX;
  bool bad = false;
  for (uint32_t g = 0; g < kArgmaxGroups; ++g) {
    if (std::isnan(parts[g].val) || parts[g].val == std::numeric_limits<float>::infinity()) {
      bad = true;
      break;
    }
    if (parts[g].val > bestV || (parts[g].val == bestV && parts[g].idx < bestI)) {
      bestV = parts[g].val;
      bestI = parts[g].idx;
    }
  }
  if (nonfinite) *nonfinite = bad;
  return bad ? UINT32_MAX : bestI;
}

} // namespace splash::model
