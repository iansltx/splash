#pragma once

#include "model/Model.hpp"
#include "model/NemoChonk.hpp"
#include "model/WeightMemory.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace splash::model {

// One model command within a resident prefill chunk. A chunk splits into
// several stages only where a cached state has to commit at a token boundary
// inside it. `capture` indexes the chunk's stateCaptures entry captured at
// `end`, or `none`.
struct PrefillCaptureStage final {
  static constexpr uint32_t none = UINT32_MAX;
  uint32_t begin = 0;
  uint32_t end = 0;
  bool last = false;
  uint32_t capture = none;
};

// Plans a resident prefill chunk's stages from its state capture boundaries
// (tokens, ascending, within (logicalPosition, logicalPosition + tokenCount]).
// Throws std::logic_error when a boundary lies outside the chunk, does not
// ascend, or follows the chunk's end. Exposed so the staging rules can be
// tested without loading weights.
[[nodiscard]] std::vector<PrefillCaptureStage>
planPrefillCaptureStages(uint32_t logicalPosition, uint32_t tokenCount,
                         std::span<const uint32_t> captureTokens);

// A single-lane resident target that owns its recurrent state and DSA KV cache.
// After preemption the engine replays the committed tokens, so no page alone is
// a reusable prompt.
class ResidentDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr uint32_t maximumContext = NemoChonkModel::maximumContext;
  static constexpr uint32_t vocabulary = NemoChonkModel::vocabulary;

  [[nodiscard]] static uint64_t requiredBytes(uint32_t context, bool aneEnabled) noexcept {
    return NemoChonkModel::requiredBytes(context, aneEnabled);
  }
  [[nodiscard]] static uint32_t autoContext(uint64_t budgetBytes, bool aneEnabled,
                                            const std::filesystem::path &mtpDirectory = {}) noexcept {
    return NemoChonkModel::autoContext(budgetBytes, aneEnabled, mtpDirectory);
  }
  [[nodiscard]] static bool aneRequested(bool neuralEngine) noexcept {
    const NemoChonkOptions opts = NemoChonkModel::optionsForServing(1, neuralEngine);
    return opts.aneMixer || opts.aneFfn;
  }
  // Extra resident bytes the built-in MTP predictor needs beside the model
  // directory (0 when no mtp-*.gguf is paired or SPLASH_NEMO_MTP=0).
  [[nodiscard]] static uint64_t mtpRequiredBytes(const std::filesystem::path &directory, uint32_t context) noexcept {
    return NemoChonkModel::mtpRequiredBytes(directory, context);
  }

  ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                  bool aneEnabled);
  ~ResidentDecoder() override;

  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] CommandWork prefillWork(std::span<const PrefillLane> lanes, uint32_t pass,
                                        uint32_t passes) const override;
  [[nodiscard]] uint32_t prefillCommandBuffers() const noexcept override;
  [[nodiscard]] uint32_t prefillTailAlignment() const noexcept override;
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t id, uint32_t boundary, std::shared_ptr<const CompositeState> state,
                                             bool restoreDraft, std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::shared_ptr<StateReservation> reserveState(uint64_t id, uint32_t tokens,
                                                 metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t id) override;
  uint64_t releaseIdleBuffer(bool) noexcept override { return 0; }
  std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                         std::span<const uint32_t> forced) override;
  std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                           std::function<void()> completion) override;

  [[nodiscard]] ModelTelemetry telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] NemoAneStats aneStats() const { return model_.aneStats(); }
  [[nodiscard]] WeightMemory &weightMemory() noexcept { return model_.weightMemory(); }
  // Built-in MTP predictor paired with this NemoChonk target, and the deepest
  // draft it runs per verify cycle (1..3).
  [[nodiscard]] bool mtpEnabled() const noexcept { return model_.mtpEnabled(); }
  [[nodiscard]] uint32_t mtpMaxDepth() const noexcept { return model_.mtpMaxDepth(); }

  uint32_t pageCount() const noexcept override { return pages_; }
  uint32_t extentPages() const noexcept override { return pages_; }
  uint64_t bytesPerPage(kv::PageForm form) const noexcept override;
  metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override;
  void releaseExtent(uint32_t extent) override;
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;

private:
  struct Sequence;
  // Verify the finished MTP chunk `proposals` drafts deep: accept the drafts the
  // target's own greedy argmax agrees with, stop at the first mismatch (its argmax
  // is the next cycle's pending token), roll the state back and report the
  // accepted tokens on `result`.
  void completeMtp(ModelStepResult &result, Sequence &sequence, uint32_t proposals);
  ModelTelemetry telemetry_;
  uint32_t pages_ = 0;
  bool allocated_ = false;
  NemoChonkModel model_;
  std::optional<uint64_t> active_;
  std::unordered_map<uint64_t, std::unique_ptr<Sequence>> sequences_;
  // Counts state slots still holding bytes: reservations in flight and cached
  // states alike. Shared with the slots so a state outliving this decoder
  // still frees its share.
  std::shared_ptr<std::atomic<uint32_t>> liveStates_;
};

} // namespace splash::model
