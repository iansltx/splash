#include "model/NemoChonk.hpp"

#include "StderrLine.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"
#include "metal/abi/NemoChonk.h"
#include "metal/abi/QuantFormat.h"
#include "model/ExpertStore.hpp"
#include "model/SsdReaders.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/NemoWeights.hpp"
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
constexpr uint64_t kBaseBytesGpu = (50ULL << 30) + (256ULL << 20);
constexpr uint64_t kBaseBytesAne = (53ULL << 30) + (665ULL << 20);
constexpr uint64_t kAutoContextReserve = 1ULL << 30;

bool envDisables(const char *name) noexcept {
  const char *v = std::getenv(name);
  if (!v || !*v) return false;
  const std::string_view sv(v);
  return sv == "0" || sv == "false" || sv == "off" || sv == "no";
}

uint64_t alignUp(uint64_t v, uint64_t align = kAlign) noexcept {
  return (v + align - 1) & ~(align - 1);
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
  r.order = NemoWeights::rowOrder(t.name);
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
    auto conversion = gguf::Conversion::None;
    if (t.name.ends_with(".gdp_a_log.weight")) conversion = gguf::Conversion::Decay;
    if (t.name.ends_with(".idx_weights.weight")) conversion = gguf::Conversion::DequantizeToFloat32;
    plan.copies.push_back(gguf::Copy{dst, src, conversion});
    cursor += totalLen;
    return {dst, totalLen};
  }

  CopySlice residual(const NemoWeights &layout, const std::string &name) {
    const auto &t = layout.require(name);
    if (!layout.balanced) return addCopy(layout.source, t);
    // The writer consumes a diagonal 3x3 matrix and the reader consumes probabilities.
    std::array<float, 3> logits;
    const auto &source = layout.source.source(t.file);
    const bool retain = t.name.ends_with("_retain.weight");
    const uint64_t offset = alignUp(cursor), bytes = (retain ? 3 : 1) * sizeof(logits);
    cursor = offset + bytes;
    if (!source.dataOffset()) return {offset, bytes};
    source.readData(t.offset, {reinterpret_cast<uint8_t *>(logits.data()), sizeof(logits)});
    const auto values = NemoWeights::residual(t.name, logits);
    const auto *begin = reinterpret_cast<const uint8_t *>(values.data());
    plan.fills.push_back({offset, {begin, begin + bytes}});
    return {offset, bytes};
  }

  CopySlice convolution(const NemoWeights &layout, const std::string &prefix) {
    if (!layout.balanced) return addCopy(layout.source, layout.require(prefix + "ssm_conv1d.weight"));
    const uint64_t start = alignUp(cursor);
    cursor = start;
    for (const char *name : {"gdp_q_conv.weight", "gdp_k_conv.weight", "gdp_v_conv.weight"}) {
      const auto rows = makeTensorRows(layout.source, layout.require(prefix + name));
      plan.copies.push_back({cursor, rows, gguf::Conversion::None});
      cursor += rows.rows * rows.rowBytes;
    }
    return {start, cursor - start};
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

  metal::MetalBuffer finalize(metal::MetalBackend &backend, WeightImages &storage, const GgufFile &file,
                              std::string label) {
    plan.bytes = alignUp(std::max<uint64_t>(cursor, kAlign), 4096);
    plan.residentBytes = plan.bytes;
    return storage.loadBuffer(std::move(label), plan.bytes,
                              [&backend, &file, p = std::move(plan)](std::span<uint8_t>, const metal::MetalBuffer &buf) {
                                file.source().checkUnchanged();
                                writeGgufImage(backend, buf, p);
                                file.source().checkUnchanged();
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

  bool released() const noexcept override {
    return storage_.released() || (owner_.store_ && owner_.store_->released());
  }
  bool writing() const noexcept override { return storage_.writing(); }
  void setCompletionNotifier(std::function<void()> notifier) override {
    storage_.setCompletionNotifier(std::move(notifier));
  }

  void release() override {
    owner_.releaseAne();
    if (owner_.store_) owner_.store_->release();
    storage_.release();
  }

  bool restore(const metal::AllocationAdmission &admit) override {
    if (!released()) return true;
    if (storage_.released() && !storage_.restore(admit)) return false;
    if (owner_.store_ && !owner_.store_->restore(admit)) return false;
    owner_.restoreAne();
    return true;
  }

private:
  NemoChonkModel &owner_;
  WeightImages storage_;
};

uint64_t NemoChonkModel::requiredBytes(uint32_t context, bool aneEnabled, NemoWeightBytes weights) noexcept {
  const uint64_t pages = pageCount(context);
  const uint64_t positions = pages * kv::kPageTokens;
  const uint64_t kvBytes = pages * pageBytes();
  const uint64_t scoreBytes = uint64_t{kScoreRows} * positions * sizeof(float);
  // The calibrated base includes two MXFP4 projections of identical size.
  const uint64_t routed = weights.storeBytes ? weights.storeBytes : weights.up + weights.down;
  // Streamed GPU scratch grows by 350 KiB per extra row on Apple7. Round up for allocation padding.
  const uint64_t extraRows = optionsForServing(context, aneEnabled, weights.storeBytes).maxChunkRows - defaultChunkRows;
  return (aneEnabled ? kBaseBytesAne : kBaseBytesGpu) - 2 * weights.up + routed + kvBytes + scoreBytes +
         extraRows * (384ULL << 10);
}

uint32_t NemoChonkModel::autoContext(uint64_t budgetBytes, bool aneEnabled, NemoWeightBytes weights) noexcept {
  constexpr std::array<uint32_t, 9> kCandidates{
      1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096};
  const uint64_t targetBudget = budgetBytes > kAutoContextReserve ? budgetBytes - kAutoContextReserve : budgetBytes;
  for (uint32_t ctx : kCandidates) {
    if (requiredBytes(ctx, aneEnabled, weights) <= targetBudget) return ctx;
  }
  return 4096;
}

NemoChonkOptions NemoChonkModel::optionsForServing(uint32_t context, bool aneEnabled, uint64_t expertMemory) noexcept {
  NemoChonkOptions opts;
  opts.expertMemory = expertMemory;
  opts.maxSeqLen = std::clamp(context, 1u, maximumContext);
  opts.maxChunkRows = expertMemory && !aneEnabled ? streamedChunkRows : defaultChunkRows;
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
    if (entry.is_regular_file(ec) && entry.path().extension() == ".gguf")
      ggufs.push_back(entry.path());
  }
  if (ggufs.empty())
    throw std::runtime_error("no GGUF file found in " + path.string());
  if (ggufs.size() != 1) throw GgufError("expected one resident Nano GGUF in " + path.string());
  return ggufs.front();
}

bool NemoChonkModel::isNemoChonkDirectory(const std::filesystem::path &targetDir) noexcept {
  try {
    const auto ggufPath = findGgufInDirectory(targetDir);
    const OpenGguf open({ggufPath}, SourceContents::Headers);
    const auto &meta = open.file().metadata();
    return meta.architecture() == "nemochonk" ||
           (meta.architecture() == "mistral5" && meta.stringValue("mistral5.variant") == "nano");
  } catch (...) {
    return false;
  }
}

NemoWeightBytes NemoChonkModel::inspect(const std::filesystem::path &targetDir) {
  const OpenGguf open({findGgufInDirectory(targetDir)}, SourceContents::Headers);
  return NemoWeights(open.file()).bytes;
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
  if (options_.planOnly) weightMemory_->release();
  const auto load = [&] { loadWeights(findGgufInDirectory(ggufPath)); };
  if (!options_.planOnly && !options_.expertMemory && useMmaMoe_) backend_.withResidentLoad(load);
  else load();
  allocateStateAndScratch();
  if (!options_.planOnly) {
    initAneMixer();
    initAneFfn();
  }
  if (options_.planOnly || std::getenv("SPLASH_NANO_MEMORY")) {
    const auto stats = backend_.refreshMemoryStats();
    uint64_t planned = globalImage_.sizeBytes();
    for (const auto &layer : layers_) planned += layer.image.sizeBytes();
    logLine("Nano bytes shared_source=", payload_.shared, " up=", payload_.up, " down=", payload_.down,
               " planned_images=", planned, " allocated_images=", weightBytes_, " kv_index=", stateBytes_ - recurrentBytes_, " recurrent=", recurrentBytes_,
               " scratch=", scratchBytes_, " staging_limit=", 2 * kGgufRepackStagingBytes,
               " ane=", aneBytes(), " metal_allocated=", stats.allocatedBytes, " metal_peak=",
               stats.peakAllocatedBytes, " device_peak=", stats.devicePeakAllocatedBytes, " persistent_weight_mmap=0");
  }
  if (!options_.planOnly) reset();
}

NemoChonkModel::~NemoChonkModel() {
  aneFfn_.reset();
  aneMixer_.reset();
  weightMemory_.reset();
  store_.reset();
  openGguf_.reset();
}

WeightMemory &NemoChonkModel::weightMemory() noexcept { return *weightMemory_; }

std::optional<ExpertStoreStats> NemoChonkModel::streamedExperts() const {
  if (store_) return store_->stats();
  return std::nullopt;
}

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
  openGguf_ = std::make_shared<OpenGguf>(std::vector<std::filesystem::path>{ggufPath},
                                          options_.planOnly ? SourceContents::Headers : SourceContents::Files);
  const GgufFile &file = openGguf_->file();
  const NemoWeights layout(file);
  config_ = layout.config;
  payload_ = layout.bytes;
  StreamedBlocks streamed;
  if (options_.expertMemory && options_.planOnly)
    throw std::invalid_argument("streamed experts require a complete GGUF");

  // Global weights: token_embd (raw Q8_0 rows), output_norm, hc_head_read, output (repacked Q8_0).
  {
    ImagePacker gp;
    const GgufTensor &tok = layout.require("token_embd.weight");
    const GgufTensor &outNorm = layout.require("output_norm.weight");
    const GgufTensor &lm = layout.require("output.weight");

    const auto tokSlice = gp.addCopy(file, tok);
    const auto outNormSlice = gp.addCopy(file, outNorm);
    const auto headReadSlice = gp.residual(layout, "hc_head_read.weight");
    const std::array<const GgufTensor *, 1> lmSrc{&lm};
    const auto lmSlice = gp.addRepack(file, lmSrc);

    globalImage_ = gp.finalize(backend_, weightMemory_->storage(), file, "nemochonk/global");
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
    l.isDsa = layout.find(p + "indexer.attn_k.weight") != nullptr;
    l.hasDenseFfn = layout.find(p + "ffn_up.weight") != nullptr;
    l.hasMoe = layout.find(p + "ffn_up_exps.weight") != nullptr;
    if (l.isDsa) l.dsaIndex = nextDsa++;
    else l.gdpIndex = nextGdp++;

    ImagePacker lp;
    const auto attnNormS = lp.addCopy(file, layout.require(p + "attn_norm.weight"));
    const auto hcAttnReadS = lp.residual(layout, p + "hc_attn_read.weight");
    const auto hcAttnWriteS = lp.residual(layout, p + "hc_attn_write.weight");
    const auto hcAttnMixS = lp.residual(layout, p + "hc_attn_mix.weight");

    ImagePacker::RepackSlice qkvgS{}, baS{}, woS{};
    ImagePacker::CopySlice convS{}, ssmAS{}, ssmDtBS{}, ssmNormS{};

    ImagePacker::RepackSlice dsaQkvS{}, dsaWoS{}, idxQBS{}, idxKS{};
    ImagePacker::CopySlice idxProjS{}, idxQNormWS{}, idxQNormBS{}, idxKNormWS{}, idxKNormBS{};

    if (!l.isDsa) {
      const GgufTensor &wq = layout.require(p + "attn_q.weight");
      const GgufTensor &wk = layout.require(p + "attn_k.weight");
      const GgufTensor &wv = layout.require(p + "attn_v.weight");
      const GgufTensor &wg = layout.require(p + "attn_gate.weight");
      const std::array<const GgufTensor *, 4> qkvgSrc{&wq, &wk, &wv, &wg};
      qkvgS = lp.addRepack(file, qkvgSrc);

      const GgufTensor &sb = layout.require(p + "ssm_beta.weight");
      const GgufTensor &sa = layout.require(p + "ssm_alpha.weight");
      const std::array<const GgufTensor *, 2> baSrc{&sb, &sa};
      const uint32_t baPadded = static_cast<uint32_t>(
          ((sb.rows() + sa.rows() + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS) * QUANT_TILE_ROWS);
      baS = lp.addRepack(file, baSrc, baPadded);

      const GgufTensor &woT = layout.require(p + "attn_output.weight");
      const std::array<const GgufTensor *, 1> woSrc{&woT};
      woS = lp.addRepack(file, woSrc);

      convS = lp.convolution(layout, p);
      ssmAS = lp.addCopy(file, layout.require(p + "ssm_a.weight"));
      ssmDtBS = lp.addCopy(file, layout.require(p + "ssm_dt.bias"));
      ssmNormS = lp.addCopy(file, layout.require(p + "ssm_norm.weight"));
    } else {
      const GgufTensor &wq = layout.require(p + "attn_q.weight");
      const GgufTensor &wk = layout.require(p + "attn_k.weight");
      const GgufTensor &wv = layout.require(p + "attn_v.weight");
      const std::array<const GgufTensor *, 3> qkvSrc{&wq, &wk, &wv};
      dsaQkvS = lp.addRepack(file, qkvSrc);

      const GgufTensor &woT = layout.require(p + "attn_output.weight");
      const std::array<const GgufTensor *, 1> woSrc{&woT};
      dsaWoS = lp.addRepack(file, woSrc);

      const GgufTensor &iqbT = layout.require(p + "indexer.attn_q_b.weight");
      const std::array<const GgufTensor *, 1> iqbSrc{&iqbT};
      idxQBS = lp.addRepack(file, iqbSrc);

      const GgufTensor &ikT = layout.require(p + "indexer.attn_k.weight");
      const std::array<const GgufTensor *, 1> ikSrc{&ikT};
      idxKS = lp.addRepack(file, ikSrc);

      // Pad indexer.proj from 4 rows to 8 rows for addGgufFloat (requires n % 8 == 0).
      const GgufTensor &ipT = layout.require(p + "indexer.proj.weight");
      idxProjS = lp.addCopy(file, ipT, uint64_t{8} * config_.hidden * sizeof(float));

      idxQNormWS = lp.addCopy(file, layout.require(p + "indexer.q_norm.weight"));
      idxQNormBS = lp.addCopy(file, layout.require(p + "indexer.q_norm.bias"));
      idxKNormWS = lp.addCopy(file, layout.require(p + "indexer.k_norm.weight"));
      idxKNormBS = lp.addCopy(file, layout.require(p + "indexer.k_norm.bias"));
    }

    ImagePacker::CopySlice ffnNormS{}, hcFfnReadS{}, hcFfnWriteS{}, hcFfnMixS{};
    ImagePacker::RepackSlice ffnUpS{}, ffnDownS{};
    ImagePacker::CopySlice hcMoeReadS{}, preExpNormS{}, routedNormS{}, expProbsBS{}, routerS{};
    ImagePacker::RepackSlice latDownS{}, latUpS{}, shUpS{}, shDownS{}, upExpsS{}, downExpsS{};

    if (l.hasDenseFfn || l.hasMoe) {
      ffnNormS = lp.addCopy(file, layout.require(p + "ffn_norm.weight"));
      hcFfnReadS = lp.residual(layout, p + "hc_ffn_read.weight");
      hcFfnWriteS = lp.residual(layout, p + "hc_ffn_write.weight");
      hcFfnMixS = lp.residual(layout, p + "hc_ffn_mix.weight");
    }

    if (l.hasDenseFfn) {
      const GgufTensor &upT = layout.require(p + "ffn_up.weight");
      const GgufTensor &dnT = layout.require(p + "ffn_down.weight");
      const std::array<const GgufTensor *, 1> upSrc{&upT}, dnSrc{&dnT};
      ffnUpS = lp.addRepack(file, upSrc);
      ffnDownS = lp.addRepack(file, dnSrc);
    }

    if (l.hasMoe) {
      hcMoeReadS = lp.residual(layout, p + "hc_moe_read.weight");
      preExpNormS = lp.addCopy(file, layout.require(p + "ffn_pre_exp_norm.weight"));
      routedNormS = lp.addCopy(file, layout.require(p + "ffn_routed_norm.weight"));
      expProbsBS = lp.addCopy(file, layout.require(p + "exp_probs_b.bias"));
      routerS = lp.addCopy(file, layout.require(p + "ffn_gate_inp.weight"));

      const GgufTensor &ldT = layout.require(p + "ffn_latent_down.weight");
      const GgufTensor &luT = layout.require(p + "ffn_latent_up.weight");
      const GgufTensor &suT = layout.require(p + "ffn_up_shexp.weight");
      const GgufTensor &sdT = layout.require(p + "ffn_down_shexp.weight");
      const GgufTensor &ueT = layout.require(p + "ffn_up_exps.weight");
      const GgufTensor &deT = layout.require(p + "ffn_down_exps.weight");

      const std::array<const GgufTensor *, 1> ldSrc{&ldT}, luSrc{&luT}, suSrc{&suT}, sdSrc{&sdT},
          ueSrc{&ueT}, deSrc{&deT};
      latDownS = lp.addRepack(file, ldSrc);
      latUpS = lp.addRepack(file, luSrc);
      shUpS = lp.addRepack(file, suSrc);
      shDownS = lp.addRepack(file, sdSrc);
      if (options_.expertMemory) {
        l.streamBlock = static_cast<uint32_t>(streamed.blocks.size());
        auto &pair = streamed.blocks.emplace_back();
        pair.ungated = true;
        const auto projection = [&](const GgufTensor &t) {
          return gguf::Repack{gguf_format_of(t.type), t.rows(), t.columns(), 0, 0, 0, {makeTensorRows(file, t)}};
        };
        pair.projections[1] = projection(ueT);
        pair.projections[2] = projection(deT);
      } else {
        upExpsS = lp.addRepack(file, ueSrc);
        downExpsS = lp.addRepack(file, deSrc);
      }
    }

    l.image = lp.finalize(backend_, weightMemory_->storage(), file, "nemochonk/layer-" + std::to_string(i));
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
      if (options_.expertMemory) continue;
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

  if (options_.expertMemory) {
    streamed.sources = openGguf_;
    streamed.checks.emplace_back([source = openGguf_] { source->checkUnchanged(); });
    const auto shape = latentExpertShape(config_.moeLatent, config_.moeExpertFfn,
                                         config_.experts, config_.expertsPerToken);
    const ExpertStoreOptions opts{.memoryBytes = options_.expertMemory, .floorBytes = options_.expertMemory,
                                  .readers = std::make_shared<SsdReaders>(kSsdReaders),
                                  .floorChunkBytes = useMmaMoe_ ? kExpertElasticChunkBytes : 0};
    store_ = std::make_unique<ExpertStore>(backend_, std::move(streamed), shape, opts);
    for (auto &l : layers_) {
      if (!l.hasMoe) continue;
      ops::BlockMoeWeights cached;
      store_->bind(l.streamBlock, cached);
      l.routedUp = cached.up.routed;
      l.routedDown = cached.down.routed;
      l.expertChunks = cached.chunks;
      l.loadSlots = cached.loadSlotTable;
    }
    const auto stats = store_->stats();
    logLine("Nano SSD experts: ", stats.slots, " slots for ", stats.experts,
            " experts, arena=", stats.arenaBytes, " staging=", stats.stagingBytes);
  }
  gdpStates_.resize(nextGdp);
  dsaStates_.resize(nextDsa);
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
  recurrentBytes_ = stateBytes_;
  // The scheduler can deduplicate a recomputed page against an older prefix
  // even after idle release. Keep KV and index pages for the lifetime of the pool.
  for (size_t i = 0; i < dsaStates_.size(); ++i) {
    const uint64_t kvBlocks = config_.headDim / 128u;
    dsaStates_[i].kCache = allocState(uint64_t{totalPositions_} * config_.headDim,
                                   "nemochonk/dsa-k-cache-" + std::to_string(i));
    dsaStates_[i].kScales = allocState(uint64_t{totalPositions_} * kvBlocks,
                                    "nemochonk/dsa-k-scales-" + std::to_string(i));
    dsaStates_[i].vCache = allocState(uint64_t{totalPositions_} * config_.headDim,
                                   "nemochonk/dsa-v-cache-" + std::to_string(i));
    dsaStates_[i].vScales = allocState(uint64_t{totalPositions_} * kvBlocks,
                                    "nemochonk/dsa-v-scales-" + std::to_string(i));
    dsaStates_[i].ikCache = allocState(uint64_t{totalPositions_} * config_.idxDim,
                                    "nemochonk/dsa-ik-cache-" + std::to_string(i));
    dsaStates_[i].ikScales = allocState(uint64_t{totalPositions_},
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
  dsaTopkScratch_ = allocScratch(uint64_t{2120} * sizeof(uint32_t), "nemochonk/dsa-topk-scratch");
  std::memset(dsaTopkScratch_.contents(), 0, dsaTopkScratch_.sizeBytes());
  dsaTopk_ = allocScratch(uint64_t{maxChunk} * config_.idxTopK * sizeof(uint32_t), "nemochonk/dsa-topk");
  const uint64_t maxDecodePartialSlots = uint64_t{kDsaDecodeRowCutoff} * kMaxDecodeSplits * config_.attnHeads;
  dsaPartialM_ = allocScratch(maxDecodePartialSlots * sizeof(float), "nemochonk/dsa-partial-m");
  dsaPartialL_ = allocScratch(maxDecodePartialSlots * sizeof(float), "nemochonk/dsa-partial-l");
  dsaPartialO_ = allocScratch(maxDecodePartialSlots * config_.headDim * sizeof(float), "nemochonk/dsa-partial-o");
  dsaAttnOut_ = allocScratch(uint64_t{maxStoreRows} * config_.attnHeads * config_.headDim * sizeof(uint16_t),
                             "nemochonk/dsa-attn-out");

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

void NemoChonkModel::addShortcutMoe(metal::CommandGraph &graph, const LayerWeights &l, uint32_t rows) const {
  const uint32_t H = config_.hidden;
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;

  const ops::FloatTile rTile = lin.ggufFloatTile(rows, config_.experts, ops::QuantizedSegment::kFloat32);
  ops::addGgufFloat(graph, shortcutOut_, l.router, moeScratch_.groupedInput, rows,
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

  addLinear(graph, shortcutOut_, l.latentDown, moeLatent_, rows);
  if (store_) store_->addLatentLoad(graph, moeScratch_, rows, l.streamBlock);
  ops::resident::addLatentExperts(graph, moeLatent_, moeScratch_, store_ ? l.loadSlots : slotTable_,
                                  expertScales_, l.expertChunks,
                                  l.ffnRoutedNorm, moeNormed_, rows, tileRows, maxTiles, config_.moeLatent,
                                  config_.moeExpertFfn, config_.experts, config_.expertsPerToken, l.routedUp.formatId,
                                  l.routedDown.formatId, config_.rmsEps, useMmaMoe_, bool(store_));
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
  position_ = 0;
}

// The engine already owns the matching DSA pages. A checkpoint needs only GDP's FP32 histories.
void NemoChonkModel::copyRecurrent(const metal::MetalBuffer &saved, bool restore) {
  auto *cursor = static_cast<uint8_t *>(saved.contents());
  const auto copy = [&](const metal::MetalBuffer &part) {
    if (restore) std::memcpy(part.contents(), cursor, part.sizeBytes());
    else std::memcpy(cursor, part.contents(), part.sizeBytes());
    cursor += part.sizeBytes();
  };
  for (const GdpState &layer : gdpStates_) {
    copy(layer.convState);
    copy(layer.ssmState);
  }
}

metal::MetalBuffer NemoChonkModel::allocateRecurrent(const metal::AllocationAdmission &admit) {
  metal::MetalBuffer saved;
  if (!admit || !admit(recurrentBytes_, [&] {
        saved = backend_.allocateBuffer(recurrentBytes_, metal::BufferStorage::Shared, "nemochonk/cached-gdp");
      })) return {};
  return saved;
}

void NemoChonkModel::saveRecurrent(const metal::MetalBuffer &saved) {
  if (!saved || saved.sizeBytes() != recurrentBytes_)
    throw std::logic_error("invalid Nano recurrent buffer");
  copyRecurrent(saved, false);
}

void NemoChonkModel::restoreRecurrent(const metal::MetalBuffer &saved, uint32_t boundary) {
  if (!boundary || boundary >= options_.maxSeqLen || !saved || saved.sizeBytes() != recurrentBytes_)
    throw std::logic_error("invalid Nano recurrent checkpoint");
  copyRecurrent(saved, true);
  position_ = boundary;
}

void NemoChonkModel::copyPage(uint32_t from, uint32_t to) {
  if (std::max(from, to) >= totalPages_) throw std::out_of_range("NemoChonk KV page out of range");
  if (from == to) return;
  for (DsaState &st : dsaStates_) {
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
  }
}

void NemoChonkModel::clearPage(uint32_t page) {
  if (page >= totalPages_) throw std::out_of_range("NemoChonk KV page out of range");
  for (DsaState &st : dsaStates_) {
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
  }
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

NemoPendingCommand NemoChonkModel::submitChunk(std::span<const uint32_t> tokens, bool computeLogits,
                                               std::span<const uint32_t> pages,
                                               metal::CommandCompletion completion, uint32_t argmaxAllowMask) {
  if (weightMemory_->released())
    throw std::logic_error("NemoChonk command submitted while weights are released");
  const uint32_t rows = static_cast<uint32_t>(tokens.size());
  if (!rows || rows > options_.maxChunkRows)
    throw std::invalid_argument("invalid NemoChonk chunk rows");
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

  std::memcpy(tokensBuf_.contents(), tokens.data(), uint64_t{rows} * sizeof(uint32_t));

  const bool useAneMixer = aneMixer_ && aneMixer_->offloads(rows) && aneMixer_->begin();
  const bool useAneFfn = aneFfn_ && aneFfn_->offloads(rows) && aneFfn_->begin();
  metal::CommandGraph graph((useAneMixer || useAneFfn) ? 2048 : 1024);
  const uint32_t H = config_.hidden;
  const uint32_t convChannels = config_.ssmHeads * (config_.ssmKeyDim +
                                                    config_.householder * (config_.ssmKeyDim + config_.ssmValDim));
  const uint32_t qkvgStride = convChannels + config_.ssmInner;
  const uint32_t dsaQkvStride = config_.attnHeads * config_.headDim + 2 * config_.headDim;
  const uint32_t kvLen = position_ + rows;
  const ops::Linear &lin = (rows == 1) ? linearDecode_ : linearPrefill_;

  try {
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
                               config_.householder, config_.ssmConvK, convChannels, qkvgStride, 128, config_.rmsEps};
        if (rows == 1) {
          ops::resident::addGdpDecodeFused(graph, qkvg_, ba_, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm, st.convState,
                                           st.ssmState, gdpGated_, gp);
        } else {
          ops::resident::addGdpPrefill(graph, qkvg_, ba_, l.ssmConv1d, l.ssmA, l.ssmDtB, l.ssmNorm, st.convState,
                                       st.ssmState, convOut_, gdpBeta_, gdpDecay_, gdpOutF32_, gdpGated_, gp);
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

        const float attnScale = 1.0f / std::sqrt(float(config_.headDim));
        if (rows < kDsaDecodeRowCutoff) {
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

    // 3. LM head + GPU argmax (only on the final token of this call).
    if (computeLogits) {
      addLinear(graph, lastNormOut_, lmHead_, logitsF32_, 1);
      ops::resident::addArgmaxF32(graph, logitsF32_, argmaxBuf_, config_.vocab, argmaxAllowMask, kArgmaxGroups);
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
  return NemoPendingCommand{std::move(ticket), rows, useAneMixer, useAneFfn};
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
