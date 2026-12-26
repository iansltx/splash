#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/NemoChonk.h"
#include "model/WeightImages.hpp"
#include "model/WeightMemory.hpp"
#include "ops/AneNemoFfn.hpp"
#include "ops/AneNemoMixer.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedKv.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::model {

class OpenGguf;

struct NemoChonkConfig final {
  uint32_t blocks = 0;
  uint32_t hidden = 0;
  uint32_t vocab = 0;
  uint32_t denseFfn = 0;
  uint32_t attnHeads = 0;
  uint32_t headDim = 0;
  uint32_t idxHeads = 0;
  uint32_t idxDim = 0;
  uint32_t idxTopK = 0;
  uint32_t ssmHeads = 0;
  uint32_t ssmKeyDim = 0;
  uint32_t ssmValDim = 0;
  uint32_t ssmInner = 0;
  uint32_t ssmConvK = 4;
  uint32_t householder = 3;
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t moeLatent = 0;
  uint32_t moeExpertFfn = 0;
  float rmsEps = 1e-5f;
  float lnEps = 1e-6f;
  float routedScale = 3.16f;
  float reluClamp = 16.0f;
};

struct NemoChonkOptions final {
  uint32_t maxSeqLen = 8192;
  uint32_t maxChunkRows = 2048;
  ops::Int8Activations int8Activations = ops::Int8Activations::Off;
  bool aneMixer = true;
  uint32_t aneGdpMoeBlocks = 4;    // 0..4 blocks of [4608, 3072] on GDP+MoE layers (overlapped with Shortcut MoE)
  uint32_t aneGdpDenseBlocks = 1;  // 0..3 blocks of [4608, 3072] on non-MoE GDP layers (1 ANE + 3 GPU balanced)
  bool aneDsaMoe = true;           // Offload dsaQkv [4608, 3072] on DSA+MoE layers (overlapped with Shortcut MoE)
  bool aneFfn = true;              // Channel-split MoE Shared Experts & Dense FFNs onto ANE (FP16 clamped-ReLU^2)
  uint32_t aneFfnBlockCols = 1536; // Intermediate channels per ANE FFN eval (1024, 1536, 2048)
  uint32_t aneDenseFfnBlocks = 3;  // Blocks of aneFfnBlockCols per Dense FFN layer (4608 ANE / 7680 GPU balanced)
  uint32_t aneSharedFfnBlocks = 1; // Blocks of aneFfnBlockCols per MoE Shared Expert layer (1536 ANE / 2560 GPU balanced)
  uint32_t aneMinRows = 256;       // Minimum prefill chunk rows to trigger ANE offload

  // Built-in MTP draft head (NemoChonk predictor block, mtp-*.gguf). The predictor
  // file is auto-paired from the target's directory when mtpPath is empty; set
  // SPLASH_NEMO_MTP=0 to disable or SPLASH_NEMO_MTP=<file> to pick one explicitly.
  std::string mtpPath;
  // Max speculative draft tokens per cycle (rows = 1 + depth). Only depth 0 or 1
  // keeps a lossless greedy stream: up to two rows run the same GgufColumn tile as
  // a one-row decode step, while 3+ rows take the prefill tile whose arithmetic
  // can flip a near-tie.
  uint32_t mtpMaxDepth = 1;
};

struct NemoChonkStepStats final {
  double gpuSeconds = 0.0;
  double wallSeconds = 0.0;
};

struct NemoAneStats final {
  bool configured = false;
  bool active = false;
  bool released = false;
  uint32_t minimumRows = 0;
  uint64_t commands = 0;
  uint64_t evaluations = 0;
  uint64_t allocatedBytes = 0;
  double milliseconds = 0.0;
  std::string description;
};

struct NemoPendingCommand final {
  metal::CommandTicket ticket;
  uint32_t rows = 0;
  bool useAneMixer = false;
  bool useAneFfn = false;
  // The chunk wrote the head readouts (lastNormOut_ or readouts_) the MTP
  // predictor takes as its next hidden input.
  bool readout = false;
};

class NemoChonkModel final {
public:
  static constexpr std::string_view family = "NemoChonk-Nano-95B-A7B";
  static constexpr uint32_t vocabulary = 262144;
  static constexpr uint32_t maximumContext = 1048576;
  static constexpr uint32_t defaultChunkRows = 2048;
  static constexpr uint32_t kScoreRows = 64;

  static constexpr uint32_t pageCount(uint32_t context) noexcept {
    return (context + SPLASH_SPECULATIVE_SCRATCH_TOKENS + kv::kPageTokens - 1) / kv::kPageTokens;
  }
  static constexpr uint64_t pageBytes() noexcept {
    // 8 DSA layers * kv::kPageTokens (32) * (2*(256+2) K/V + (128+1) IK) block-scaled FP8 E4M3 + UE8M0 scales.
    return 8ULL * kv::kPageTokens * (2ULL * (256u + 2u) + (128u + 1u));
  }
  [[nodiscard]] static uint64_t requiredBytes(uint32_t context, bool aneEnabled) noexcept;
  // Largest candidate context whose target fits the budget after the 1 GiB
  // growth reserve; with `mtpDirectory` set the paired predictor's own bytes
  // are subtracted too, so auto-pairing an mtp-*.gguf never overcommits.
  [[nodiscard]] static uint32_t autoContext(uint64_t budgetBytes, bool aneEnabled,
                                            const std::filesystem::path &mtpDirectory = {}) noexcept;
  [[nodiscard]] static NemoChonkOptions optionsForServing(uint32_t context, bool aneEnabled) noexcept;
  [[nodiscard]] static std::filesystem::path findGgufInDirectory(const std::filesystem::path &path);
  [[nodiscard]] static bool isNemoChonkDirectory(const std::filesystem::path &targetDir) noexcept;
  static void inspect(const std::filesystem::path &targetDir);

  // Resolves the built-in MTP predictor file: SPLASH_NEMO_MTP (0/off disables, a
  // path picks it), else options.mtpPath, else the single mtp-*.gguf beside the
  // target GGUF. Empty when no predictor is paired.
  [[nodiscard]] static std::filesystem::path resolveMtpFile(const std::filesystem::path &ggufOrDir,
                                                            const NemoChonkOptions &options = {});
  // Extra resident bytes the MTP predictor needs at `context`: its block-40 weights,
  // one more DSA KV layer, and one set of GDP verification snapshots. 0 when disabled.
  [[nodiscard]] static uint64_t mtpRequiredBytes(const std::filesystem::path &ggufOrDir, uint32_t context,
                                                 const NemoChonkOptions &options = {});

  NemoChonkModel(metal::MetalBackend &backend, const std::filesystem::path &ggufPath,
                 NemoChonkOptions options = {});
  ~NemoChonkModel();
  NemoChonkModel(const NemoChonkModel &) = delete;
  NemoChonkModel &operator=(const NemoChonkModel &) = delete;

  [[nodiscard]] const NemoChonkConfig &config() const noexcept { return config_; }
  [[nodiscard]] const NemoChonkOptions &options() const noexcept { return options_; }
  [[nodiscard]] uint32_t position() const noexcept { return position_; }
  [[nodiscard]] uint32_t length() const noexcept { return position_; }
  [[nodiscard]] uint64_t weightBytes() const noexcept { return weightBytes_; }
  [[nodiscard]] uint64_t stateBytes() const noexcept { return stateBytes_; }
  [[nodiscard]] uint64_t scratchBytes() const noexcept { return scratchBytes_; }
  [[nodiscard]] uint64_t aneBytes() const noexcept {
    return (aneMixer_ ? aneMixer_->allocatedBytes() : 0) + (aneFfn_ ? aneFfn_->allocatedBytes() : 0);
  }
  [[nodiscard]] const ops::AneNemoMixer *aneMixer() const noexcept { return aneMixer_.get(); }
  [[nodiscard]] const ops::AneNemoFfn *aneFfn() const noexcept { return aneFfn_.get(); }
  [[nodiscard]] NemoAneStats aneStats() const;
  [[nodiscard]] WeightMemory &weightMemory() noexcept;

  // Reset all recurrent GDP states and page table to position 0.
  void reset();

  // Paged KV management for Splash's resident server path.
  void copyPage(uint32_t from, uint32_t to);
  void clearPage(uint32_t page);

  // Recurrent state snapshot: every GDP layer's conv + ssm state, in layer
  // order (conv state first, ssm state second per layer). The DSA KV pages
  // live in the paged KV cache and move with copyPage/clearPage, so a snapshot
  // does not hold them.
  // Bytes a snapshot of `gdpLayers` GDP layers occupies; fixed by the shapes.
  [[nodiscard]] static uint64_t stateSnapshotBytes(const NemoChonkConfig &config, uint32_t gdpLayers) noexcept;
  [[nodiscard]] uint64_t snapshotBytes() const noexcept;
  // Copy the live recurrent state into dst (dst.size() == snapshotBytes()).
  // The caller waits for any in-flight chunk before capturing.
  void captureState(std::span<uint8_t> dst) const;
  // Load recurrent state from src and resume at `boundary`. The page table is
  // left as-is; the next submitChunk supplies the restored KV pages.
  void restoreState(uint32_t boundary, std::span<const uint8_t> src);

  // Asynchronous chunk submission for ResidentDecoder.
  [[nodiscard]] NemoPendingCommand submitChunk(std::span<const uint32_t> tokens, bool computeLogits,
                                               std::span<const uint32_t> pages,
                                               metal::CommandCompletion completion = {},
                                               uint32_t argmaxAllowMask = NEMO_ALLOW_ALL);
  [[nodiscard]] NemoChonkStepStats finishChunk(NemoPendingCommand &pending);

  // Built-in MTP speculative decode (the NemoChonk predictor head, block 40, loaded
  // from the model directory's mtp-*.gguf). `submitMtpChunk` runs `proposals` draft
  // steps of the predictor on GPU, then verifies the anchor token plus the drafts in
  // one target chunk (rows = 1 + proposals) and records the target argmax of every
  // row (row r's argmax predicts the token that follows input row r). The chunk is
  // lossless for greedy: the caller only accepts a draft that equals the target's
  // own argmax, and `commitVerified` rolls the GDP state back to the last accepted
  // row. `anchor` must be the single token this cycle would have submitted normally
  // (its predict readout is the previous committed row's readout).
  [[nodiscard]] bool mtpEnabled() const noexcept { return mtpEnabled_; }
  [[nodiscard]] uint32_t mtpMaxDepth() const noexcept { return mtpEnabled_ ? mtpMaxDepth_ : 0; }
  [[nodiscard]] NemoPendingCommand submitMtpChunk(uint32_t anchor, uint32_t proposals,
                                                  std::span<const uint32_t> pages,
                                                  metal::CommandCompletion completion = {},
                                                  uint32_t argmaxAllowMask = NEMO_ALLOW_ALL);
  // Target argmax for verify row `row` (0 = anchor row; row r's argmax follows row r)
  // of the finished `submitMtpChunk`. Valid until the next chunk submission.
  [[nodiscard]] uint32_t verifiedArgmax(uint32_t row) const;
  // Draft token `index` (0-based) the predictor proposed for verify row `index + 1`,
  // as the GPU wrote it into the verify chunk's token buffer. Valid until
  // commitVerified or the next chunk submission.
  [[nodiscard]] uint32_t draftedToken(uint32_t index) const;
  // Keep `acceptedProposals` of the `proposals` verified drafts: restores the GDP
  // state to the snapshot after row `acceptedProposals`, remembers that row's
  // readout as the predictor's next hidden input, and sets the position so the
  // next chunk starts right after the last committed row.
  void commitVerified(uint32_t acceptedProposals, uint32_t proposals);

  // Prefill a sequence of prompt tokens (chunked into <= maxChunkRows commands).
  // Computes FP32 logits for the final token of the sequence.
  NemoChonkStepStats prefill(std::span<const uint32_t> tokens);

  // Decode a single next token and compute its FP32 logits.
  NemoChonkStepStats decode(uint32_t token);

  // Host-readable view of the most recently computed FP32 logits [vocab].
  [[nodiscard]] std::span<const float> logits() const noexcept;

  // Greedy argmax token id from the most recent logits (honors argmaxAllowMask passed to submitChunk).
  // Sets *nonfinite = true and returns UINT32_MAX if any allowed logit was NaN or Inf.
  [[nodiscard]] uint32_t argmaxToken(bool *nonfinite = nullptr) const noexcept;

private:
  struct LayerWeights final {
    bool isDsa = false;
    bool hasDenseFfn = false;
    bool hasMoe = false;
    uint32_t dsaIndex = 0;
    uint32_t gdpIndex = 0;

    metal::MetalBuffer image;
    metal::MetalBuffer attnNorm, hcAttnRead, hcAttnWrite, hcAttnMix;

    // GDP mixer
    ops::Projection qkvg, ba, wo;
    metal::MetalBuffer ssmConv1d, ssmA, ssmDtB, ssmNorm;

    // DSA mixer
    ops::Projection dsaQkv, dsaWo, indexerQB, indexerK;
    ops::QuantizedSegment indexerProj;
    metal::MetalBuffer idxQNormW, idxQNormB, idxKNormW, idxKNormB;

    // FFN (Dense or MoE)
    metal::MetalBuffer ffnNorm, hcFfnRead, hcFfnWrite, hcFfnMix;
    ops::Projection ffnUp, ffnDown;

    // MoE
    metal::MetalBuffer hcMoeRead, ffnPreExpNorm, ffnRoutedNorm, expProbsB;
    ops::QuantizedSegment router;
    ops::Projection latentDown, latentUp, sharedUp, sharedDown;
    ops::QuantizedSegment routedUp, routedDown;
    ops::ExpertChunks expertChunks;
  };

  // Built-in MTP predictor (block 40 in the mtp-*.gguf): a plain pre-norm DSA+MoE
  // block (no hyper-connections) fed by `eh_proj` of the pair-normed next-token
  // embedding and previous readout, sharing the target's embedding and LM head.
  struct PredictorWeights final {
    LayerWeights block; // block 40: DSA mixer + MoE FFN (no hc_* tensors)
    metal::MetalBuffer enorm, hnorm, sharedHeadNorm;
    ops::Projection ehProj; // [2H -> H]
  };

  struct GdpState final {
    metal::MetalBuffer convState; // FP32 [3, conv_channels]
    metal::MetalBuffer ssmState;  // FP32 [24, 64, 128]
  };

  struct DsaState final {
    metal::MetalBuffer kCache;   // FP8 E4M3 [totalPositions, 256]
    metal::MetalBuffer kScales;  // UE8M0    [totalPositions, 2]
    metal::MetalBuffer vCache;   // FP8 E4M3 [totalPositions, 256]
    metal::MetalBuffer vScales;  // UE8M0    [totalPositions, 2]
    metal::MetalBuffer ikCache;  // FP8 E4M3 [totalPositions, 128]
    metal::MetalBuffer ikScales; // UE8M0    [totalPositions]
  };

  void loadWeights(const std::filesystem::path &ggufPath);
  void loadPredictor(const std::filesystem::path &mtpFile);
  void allocateStateAndScratch();
  void initAneMixer();
  void initAneFfn();
  void releaseAne();
  void restoreAne();
  void addShortcutMoe(metal::CommandGraph &graph, const LayerWeights &l, uint32_t rows,
                      const metal::MetalBuffer *shortcutIn = nullptr) const;
  // One predictor (MTP block 40) row at predictor position `pos` (0..). `tokenRow` is
  // a one-row uint32 view of the input token id; `hidden` is the previous readout.
  // Writes the predictor KV row at `pos`, runs attention + FFN + head norm into
  // `outHidden`, then the target LM head's argmax picks the draft token in `draftToken`.
  void addPredictStep(metal::CommandGraph &graph, uint32_t pos, const metal::MetalBuffer &tokenRow,
                      const metal::MetalBuffer &hidden, const metal::MetalBuffer &outHidden,
                      const metal::MetalBuffer &draftToken) const;
  // Predictor KV cache fill for rows [firstPos, firstPos + rows): pairs the target
  // token at position q + 1 with the readout at position q and writes only the
  // predictor's KV row (no attention, no FFN).
  void addPredictCacheFill(metal::CommandGraph &graph, uint32_t firstPos, uint32_t rows,
                           const metal::MetalBuffer &tokenRows, const metal::MetalBuffer &hiddenRows) const;
  // Shared encoder for submitChunk (verifyProposals == 0) and submitMtpChunk (> 0).
  NemoPendingCommand submitChunkImpl(std::span<const uint32_t> tokens, bool computeLogits, uint32_t verifyProposals,
                                     std::span<const uint32_t> pages, metal::CommandCompletion completion,
                                     uint32_t argmaxAllowMask);
  NemoChonkStepStats runChunk(std::span<const uint32_t> tokens, bool computeLogits);
  ops::PreparedInput addLinear(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                               const ops::Projection &proj, const metal::MetalBuffer &output,
                               uint32_t rows, ops::PreparedInput prepared = {}) const;

  class ManagedWeights;

  metal::MetalBackend &backend_;
  std::unique_ptr<OpenGguf> openGguf_;
  std::unique_ptr<ManagedWeights> weightMemory_;
  NemoChonkConfig config_{};
  NemoChonkOptions options_{};
  uint32_t totalPages_ = 0;
  uint32_t totalPositions_ = 0;
  ops::Linear linearPrefill_;
  ops::Linear linearDecode_;
  bool useMmaMoe_ = true;

  metal::MetalBuffer globalImage_;
  ops::EmbeddingWeights tokenEmbd_;
  metal::MetalBuffer outputNorm_;
  metal::MetalBuffer hcHeadRead_;
  ops::Projection lmHead_;

  std::vector<LayerWeights> layers_;
  std::vector<GdpState> gdpStates_;
  std::vector<DsaState> dsaStates_;

  // Shared constant buffers for MoE.
  metal::MetalBuffer slotTable_;
  metal::MetalBuffer expertScales_;
  metal::MetalBuffer zeroLatent_;
  metal::MetalBuffer zeroHidden_;

  // Scratch buffers.
  metal::MetalBuffer tokensBuf_;
  metal::MetalBuffer pageTableBuf_;
  metal::MetalBuffer streams_;
  metal::MetalBuffer normOut_;
  metal::MetalBuffer shortcutOut_;
  metal::MetalBuffer subUpdate_;
  metal::MetalBuffer routedOut_;
  metal::MetalBuffer lastNormOut_;
  metal::MetalBuffer logitsF32_;
  metal::MetalBuffer argmaxBuf_;

  // GDP scratch.
  metal::MetalBuffer qkvg_;
  metal::MetalBuffer ba_;
  metal::MetalBuffer convOut_;
  metal::MetalBuffer gdpBeta_;
  metal::MetalBuffer gdpDecay_;
  metal::MetalBuffer gdpOutF32_;
  metal::MetalBuffer gdpGated_;

  // DSA scratch.
  metal::MetalBuffer dsaQkv_;
  metal::MetalBuffer dsaIqIn_;
  metal::MetalBuffer dsaIq_;
  metal::MetalBuffer dsaIkRaw_;
  metal::MetalBuffer dsaIw_;
  metal::MetalBuffer dsaScores_;
  metal::MetalBuffer dsaTopkScratch_;
  metal::MetalBuffer dsaTopk_;
  metal::MetalBuffer dsaPartialM_;
  metal::MetalBuffer dsaPartialL_;
  metal::MetalBuffer dsaPartialO_;
  metal::MetalBuffer dsaAttnOut_;

  // Dense FFN & MoE scratch.
  metal::MetalBuffer denseInter_;
  metal::MetalBuffer moeLatent_;
  metal::MetalBuffer moeRouted_;
  metal::MetalBuffer moeNormed_;
  ops::MoeScratch moeScratch_{};
  ops::LinearScratch linearScratch_{};
  std::unique_ptr<ops::AneNemoMixer> aneMixer_;
  std::unique_ptr<ops::AneNemoFfn> aneFfn_;

  // Built-in MTP predictor weights, state and scratch (empty when disabled).
  PredictorWeights pred_;
  DsaState predDsa_;
  bool mtpEnabled_ = false;
  uint32_t mtpMaxDepth_ = 0;      // 0..3: max drafts per cycle
  uint32_t verifyRows_ = 0;       // rows of the last submitMtpChunk (0 = none)
  std::vector<metal::MetalBuffer> gdpConvSnaps_; // per GDP layer [mtpMaxDepth, 3 * convChannels]
  std::vector<metal::MetalBuffer> gdpSsmSnaps_;  // per GDP layer [mtpMaxDepth, ssmHeads, ssmValDim, ssmKeyDim]
  metal::MetalBuffer mtpHidden_;       // [H] bf16: readout of the last committed row (predictor hidden input)
  metal::MetalBuffer readouts_;        // [maxChunk, H] bf16: per-row readouts of a chunk (MTP cache fill / verify)
  metal::MetalBuffer predPair_;        // [maxChunk, 2H] bf16: concat(normE(emb), normH(hidden))
  metal::MetalBuffer predEmb_;         // [H] bf16
  metal::MetalBuffer predX_;           // [H] bf16: prediction residual stream
  metal::MetalBuffer predHidden_;      // [2][H] bf16: draft step output hidden (ping-pong)
  metal::MetalBuffer predShortcut_;    // [H] bf16: rmsnorm(pre-attention x, ffn_pre_exp_norm)
  metal::MetalBuffer predInput_;       // [H] bf16: rmsnorm(x, attn_norm / ffn_norm)
  metal::MetalBuffer predUpdate_;      // [H] bf16: attention / shared expert output
  metal::MetalBuffer predHout_;        // [H] bf16: rmsnorm(x, shared_head_norm)
  metal::MetalBuffer predTopkScratch_; // top-k radix scratch of the predictor's indexer
  metal::MetalBuffer verifyLogits_;    // [linearPrefill storage rows, vocab] f32
  metal::MetalBuffer verifyArgmax_;    // [verify rows, kArgmaxGroups] NemoArgmaxPartial
  uint32_t verifyStorageRows_ = 0;
  uint32_t predRows_ = 0; // rows the one-row predictor buffers are sized for (decode tile storage)

  uint32_t position_ = 0;
  uint64_t weightBytes_ = 0;
  uint64_t stateBytes_ = 0;
  uint64_t scratchBytes_ = 0;
  uint64_t savedAneCommands_ = 0;
  uint64_t savedAneEvaluations_ = 0;
  double savedAneMilliseconds_ = 0.0;
};

} // namespace splash::model
