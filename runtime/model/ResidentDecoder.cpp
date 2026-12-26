#include "model/ResidentDecoder.hpp"

#include "AwakeClock.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace splash::model {
namespace {

constexpr uint32_t kRows = NemoChonkModel::defaultChunkRows;
constexpr uint32_t kEnd = 2, kTools = 5, kCall = 9, kArgs = 32, kThink = 34, kEndThink = 35, kText = 1000;
// States that can hold bytes at once: reservations being filled and cached
// states alike. When it is reached a reservation is refused and the engine
// retires a cached state before asking again.
constexpr uint32_t kMaxCachedStates = 8;

class Step final : public ModelBatchTicket {
public:
  struct Stage final {
    std::function<NemoPendingCommand(metal::CommandCompletion)> start;
    std::function<void(ModelStepResult &)> complete;
  };

  explicit Step(uint64_t requestId, NemoChonkModel &model, ModelTelemetry &metrics,
                std::function<void()> completion = {})
      : model(model), telemetry(metrics), wake(std::move(completion)) {
    result.requestId = requestId;
  }

  void startNextStage() {
    if (stages.empty()) return;
    Stage next = std::move(stages.front());
    stages.pop_front();
    activeComplete = std::move(next.complete);
    auto notifier = stages.empty() ? std::move(wake) : wake;
    pending = next.start(std::move(notifier));
  }

  void advance() override {
    while (pending && pending->ticket.ready() && !stages.empty()) {
      gpuSeconds += model.finishChunk(*pending).gpuSeconds;
      pending.reset();
      if (activeComplete) {
        auto fn = std::move(activeComplete);
        activeComplete = {};
        fn(result);
      }
      startNextStage();
    }
  }

  bool ready() const noexcept override { return stages.empty() && (!pending || pending->ticket.ready()); }

  std::vector<ModelStepResult> wait() override {
    while (!stages.empty()) {
      if (pending) {
        gpuSeconds += model.finishChunk(*pending).gpuSeconds;
        pending.reset();
      }
      if (activeComplete) {
        auto fn = std::move(activeComplete);
        activeComplete = {};
        fn(result);
      }
      startNextStage();
    }
    if (pending) {
      gpuSeconds += model.finishChunk(*pending).gpuSeconds;
      pending.reset();
    }
    if (activeComplete) {
      auto fn = std::move(activeComplete);
      activeComplete = {};
      fn(result);
    }
    if (finish) finish(result);
    timing.wallMilliseconds = awakeMilliseconds() - started;
    if (result.consumedPromptTokens) {
      telemetry.targetPrefillRows += result.consumedPromptTokens;
      telemetry.totalPrefillGpuSeconds += telemetry.lastPrefillGpuSeconds = gpuSeconds;
      telemetry.totalPrefillWallSeconds += telemetry.lastPrefillWallSeconds = timing.wallMilliseconds / 1000.0;
    } else {
      telemetry.totalDecodeGpuSeconds += telemetry.lastDecodeGpuSeconds = gpuSeconds;
      telemetry.totalDecodeWallSeconds += telemetry.lastDecodeWallSeconds = timing.wallMilliseconds / 1000.0;
    }
    return {std::move(result)};
  }

  CommandSample sample() const noexcept override { return timing; }

  NemoChonkModel &model;
  ModelTelemetry &telemetry;
  double started = awakeMilliseconds();
  double gpuSeconds = 0.0;
  CommandSample timing;
  ModelStepResult result;
  std::function<void()> wake;
  std::deque<Stage> stages;
  std::function<void(ModelStepResult &)> activeComplete;
  std::function<void(ModelStepResult &)> finish;
  // Declared last so dropping an unconsumed ticket waits for Metal before
  // releasing stage closures, captured slots, or results.
  std::optional<NemoPendingCommand> pending;
};

// A captured resident state in host memory: every GDP layer's conv + ssm
// state. A reservation and the cached CompositeState made from it share one
// slot; live counts every slot that still holds bytes.
struct NemoStateSlot final {
  NemoStateSlot(uint64_t bytes, std::shared_ptr<std::atomic<uint32_t>> counter)
      : bytes(static_cast<size_t>(bytes)), live(std::move(counter)) {
    live->fetch_add(1, std::memory_order_relaxed);
  }
  ~NemoStateSlot() { live->fetch_sub(1, std::memory_order_relaxed); }
  NemoStateSlot(const NemoStateSlot &) = delete;
  NemoStateSlot &operator=(const NemoStateSlot &) = delete;

  std::vector<uint8_t> bytes;
  std::shared_ptr<std::atomic<uint32_t>> live;
};

class NemoStateReservation final : public StateReservation {
public:
  explicit NemoStateReservation(std::shared_ptr<NemoStateSlot> s) : slot(std::move(s)) {}
  std::shared_ptr<NemoStateSlot> slot;
};

class NemoCompositeState final : public CompositeState {
public:
  explicit NemoCompositeState(std::shared_ptr<NemoStateSlot> s) : slot(std::move(s)) {}
  [[nodiscard]] uint64_t bytes() const noexcept override { return slot->bytes.size(); }
  [[nodiscard]] uint64_t residentBytes() const noexcept override { return slot->bytes.size(); }
  std::shared_ptr<NemoStateSlot> slot;
};

} // namespace

std::vector<PrefillCaptureStage> planPrefillCaptureStages(uint32_t logicalPosition, uint32_t tokenCount,
                                                          std::span<const uint32_t> captureTokens) {
  if (!tokenCount) throw std::logic_error("a resident prefill stage has no tokens");
  const uint64_t endPosition = uint64_t{logicalPosition} + tokenCount;
  std::vector<PrefillCaptureStage> stages;
  stages.reserve(captureTokens.size() + 1);
  uint32_t cursor = 0;
  for (uint32_t i = 0; i < captureTokens.size(); ++i) {
    const uint64_t tokens = captureTokens[i];
    if (tokens <= logicalPosition || tokens > endPosition)
      throw std::logic_error("resident prefill state capture outside the chunk");
    const auto target = static_cast<uint32_t>(tokens - logicalPosition);
    if (target <= cursor) throw std::logic_error("unordered prefill state capture boundary");
    if (target == tokenCount) {
      if (i + 1 != captureTokens.size()) throw std::logic_error("unexpected trailing prefill state capture");
      stages.push_back({cursor, tokenCount, true, i});
      cursor = tokenCount;
      break;
    }
    stages.push_back({cursor, target, false, i});
    cursor = target;
  }
  if (cursor < tokenCount) stages.push_back({cursor, tokenCount, true, PrefillCaptureStage::none});
  return stages;
}

struct ResidentDecoder::Sequence final {
  explicit Sequence(const ModelRequest &request)
      : sampling(request.sampling),
        random(sampling.seed),
        constrained(request.constraint == ConstraintMode::TokenMask),
        ignoreEos((request.flags & RequestIgnoreEndOfSequence) != 0),
        tools(std::ranges::find(request.prompt, kTools) != request.prompt.end()),
        thinking(!request.prompt.empty() && request.prompt.back() == kThink),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (request.thinkingBudget) budget = *request.thinkingBudget;
  }

  SamplingParameters sampling;
  std::mt19937_64 random;
  bool constrained = false;
  bool ignoreEos = false;
  bool tools = false;
  bool thinking = false;
  std::optional<ThinkingBudget> budget;
  uint32_t prefill = 0;
  uint32_t limit = 0;
  uint32_t generated = 0;
  std::vector<uint32_t> mask;
  std::vector<uint32_t> scoreTokens;
  std::unordered_map<uint32_t, uint32_t> counts;
  bool gpuArgmaxValid = false;
  // Greedy token the last verify cycle already picked for this step (the target
  // argmax at the first draft mismatch, or the bonus after all drafts matched).
  std::optional<uint32_t> pendingToken;

  bool hasPenalties() const noexcept {
    return sampling.presencePenalty != 0.0F || sampling.frequencyPenalty != 0.0F || sampling.repetitionPenalty != 1.0F;
  }

  // A token the target's argmax picked while it was still allowed, which flips
  // the mask the next argmax must run under (the thinking switch or a thinking
  // budget's end tokens). Verify stops before it so the next chunk's argmaxes
  // use the mask the switch leaves behind.
  bool flipsMask(uint32_t token) const noexcept {
    return thinking && (token == kEndThink || (budget && (token == budget->end.back() || token == budget->alsoEnds)));
  }

  // The built-in MTP draft may verify ahead for this sequence: exact greedy on
  // the GPU argmax, unconstrained, unpenalised, and no thinking budget forcing
  // tokens by count.
  bool mtpEligible(const NemoChonkModel &model) const noexcept {
    return model.mtpEnabled() && sampling.temperature == 0.0F && !constrained && !hasPenalties() &&
           !(thinking && budget);
  }

  uint32_t allowMask() const noexcept {
    uint32_t m = 0u;
    if (!ignoreEos) m |= NEMO_ALLOW_END;
    if (thinking) m |= NEMO_ALLOW_END_THINK;
    if (tools && !thinking) m |= NEMO_ALLOW_CALL | NEMO_ALLOW_ARGS;
    return m;
  }

  bool canUseGpuArgmax() const noexcept {
    return gpuArgmaxValid && sampling.temperature == 0.0F && !constrained && !hasPenalties() &&
           !(thinking && budget && generated >= budget->tokens);
  }

  bool tokenAllowed(uint32_t id) const noexcept {
    if (id < kText && !(id == kEnd && !ignoreEos) && !(id == kEndThink && thinking) &&
        !(tools && !thinking && (id == kCall || id == kArgs))) {
      return false;
    }
    return !constrained || (mask[id / 32] & (1u << (id % 32))) != 0;
  }

  double adjustedScore(uint32_t id, float raw) const {
    double score = raw;
    if (!std::isfinite(score)) throw std::runtime_error("nonfinite target logits");
    if (!counts.empty()) {
      if (const auto it = counts.find(id); it != counts.end()) {
        score = score > 0.0 ? score / sampling.repetitionPenalty : score * sampling.repetitionPenalty;
        score -= sampling.presencePenalty + static_cast<double>(it->second) * sampling.frequencyPenalty;
      }
    }
    return score;
  }

  void accept(uint32_t token, ModelStepResult &result) {
    if (token == kEndThink || (thinking && budget && (token == budget->end.back() || token == budget->alsoEnds)))
      thinking = false;
    if (hasPenalties()) ++counts[token];
    result.outputTokens.push_back(token);
    ++generated;
  }

  std::optional<uint32_t> sample(std::span<const float> logits) {
    if (thinking && budget && generated >= budget->tokens) {
      const uint32_t token = budget->end.at(generated - budget->tokens);
      return tokenAllowed(token) ? std::optional{token} : std::nullopt;
    }
    const auto &p = sampling;
    double bestScore = -INFINITY;
    uint32_t bestId = 0;
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score > bestScore) {
        bestScore = score;
        bestId = id;
      }
    }
    if (!std::isfinite(bestScore)) return std::nullopt;
    if (p.temperature == 0.0F) return bestId;

    // O(N) threshold pre-filter before sorting (avoids O(V log V) sort over 262K vocab).
    struct Candidate {
      uint32_t id;
      double score;
    };
    const double cutoff = bestScore + p.temperature * std::log(std::max<double>(p.minP, 1e-8));
    std::vector<Candidate> candidates;
    candidates.reserve(256);
    for (uint32_t id = 0; id < logits.size(); ++id) {
      if (!tokenAllowed(id)) continue;
      const double score = adjustedScore(id, logits[id]);
      if (score >= cutoff) candidates.push_back({id, score});
    }
    if (candidates.empty()) candidates.push_back({bestId, bestScore});
    auto higher = [](const Candidate &a, const Candidate &b) {
      return a.score == b.score ? a.id < b.id : a.score > b.score;
    };
    if (p.topK && p.topK < candidates.size()) {
      std::partial_sort(candidates.begin(), candidates.begin() + p.topK, candidates.end(), higher);
      candidates.resize(p.topK);
    } else {
      std::sort(candidates.begin(), candidates.end(), higher);
    }
    double total = 0.0;
    std::vector<Candidate> dist;
    dist.reserve(candidates.size());
    for (const auto &c : candidates) {
      const double weight = std::exp((c.score - bestScore) / p.temperature);
      if (weight >= p.minP) {
        total += weight;
        dist.push_back({c.id, weight});
      }
    }
    if (dist.empty()) return bestId;
    double kept = 0.0;
    size_t keepCount = 0;
    const double topCutoff = total * p.topP;
    for (size_t i = 0; i < dist.size(); ++i) {
      kept += dist[i].score;
      keepCount = i + 1;
      if (kept >= topCutoff) break;
    }
    dist.resize(keepCount);
    const double draw = std::generate_canonical<double, 53>(random) * kept;
    double acc = 0.0;
    for (const auto &c : dist) {
      acc += c.score;
      if (draw <= acc) return c.id;
    }
    return dist.back().id;
  }
};

void ResidentDecoder::completeMtp(ModelStepResult &result, Sequence &sequence, uint32_t proposals) {
  // Read every verify row before commitVerified clears verifyRows_: verified[j]
  // is the target's greedy token after row j's input, drafted[j] the predictor's
  // guess for that same token (row 0 is the anchor; row j+1's input is drafted[j]).
  std::array<uint32_t, 4> verified{};
  std::array<uint32_t, 3> drafted{};
  for (uint32_t j = 0; j <= proposals; ++j) {
    verified[j] = model_.verifiedArgmax(j);
    if (verified[j] == UINT32_MAX) {
      model_.commitVerified(0, proposals);
      throw std::runtime_error("nonfinite target logits");
    }
    if (j < proposals) drafted[j] = model_.draftedToken(j);
  }

  uint32_t accepted = 0;
  std::optional<uint32_t> pending;
  bool finished = false;
  for (uint32_t j = 0; j < proposals; ++j) {
    const uint32_t next = verified[j];
    if (next == kEnd) {
      finished = true;
      break;
    }
    // Drafts that match the target are accepted one by one, in order. A token
    // that would flip the allow mask, or the first mismatch's target argmax,
    // becomes the next cycle's anchor so its chunk runs under the right mask.
    if (sequence.flipsMask(next) || next != drafted[j]) {
      pending = next;
      break;
    }
    sequence.accept(next, result);
    ++accepted;
    ++result.acceptedDraftTokens;
    if (sequence.generated == sequence.limit) break;
  }
  if (!finished && !pending && accepted == proposals && sequence.generated < sequence.limit) {
    pending = verified[proposals];
    if (*pending == kEnd) {
      pending.reset();
      finished = true;
    }
  }

  result.draftedTokens = proposals;
  result.finished = result.finished || finished;
  model_.commitVerified(accepted, proposals);
  // The verify chunk's per-row argmaxes are not the single-row argmaxBuf_.
  sequence.pendingToken = pending;
  sequence.gpuArgmaxValid = false;
}

ResidentDecoder::ResidentDecoder(metal::MetalBackend &backend, const std::filesystem::path &directory, uint32_t context,
                                 bool aneEnabled)
    : pages_(NemoChonkModel::pageCount(context)),
      model_(backend, directory, NemoChonkModel::optionsForServing(context, aneEnabled)),
      liveStates_(std::make_shared<std::atomic<uint32_t>>(0)) {}

ResidentDecoder::~ResidentDecoder() = default;

uint64_t ResidentDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? NemoChonkModel::pageBytes() : 0;
}

metal::AllocationResult ResidentDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (extent || allocated_ || form != kv::PageForm::Full) throw std::logic_error("invalid target extent");
  allocated_ = true;
  return {};
}

void ResidentDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_) throw std::logic_error("invalid target extent");
  allocated_ = false;
}

void ResidentDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!allocated_ || weightMemory().released()) throw std::logic_error("copy of a released target page");
  for (const auto &copy : copies) model_.copyPage(copy.from, copy.to);
}

void ResidentDecoder::clearPages(std::span<const uint32_t> pages) {
  if (!allocated_ || weightMemory().released()) throw std::logic_error("clear of a released target page");
  for (const auto page : pages) model_.clearPage(page);
}

CommandLimits ResidentDecoder::commandLimits() const noexcept {
  return {.commandRows = kRows, .lanes = 1};
}

CommandWork ResidentDecoder::prefillWork(std::span<const PrefillLane> lanes, uint32_t, uint32_t) const {
  CommandWork work;
  const uint64_t topK = model_.config().idxTopK ? uint64_t{model_.config().idxTopK} : 2048ULL;
  for (const PrefillLane &lane : lanes) {
    // 32/40 layers are O(1) GDP and 8/40 DSA layers are capped at top_k keys per row,
    // so prefill time scales linearly with rows rather than quadratically with position.
    work.attentionPairs += uint64_t{lane.rows} * topK;
  }
  work.layerAttentionPairs = work.attentionPairs;
  return work;
}

uint32_t ResidentDecoder::prefillCommandBuffers() const noexcept {
  // ANE offload splits each prefill chunk into >100 short hostBeside command buffers;
  // GPU-only 512-row chunks run in ~1.1s, well within the display-stall budget.
  return (model_.aneMixer() || model_.aneFfn()) ? 8u : 2u;
}

uint32_t ResidentDecoder::prefillTailAlignment() const noexcept {
  return (model_.aneMixer() || model_.aneFfn()) ? 256u : 128u;
}

StateAdmission ResidentDecoder::begin(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  sequences_.emplace(request.id, std::make_unique<Sequence>(request));
  return resume(request);
}

void ResidentDecoder::suspend(uint64_t id) {
  if (active_ != id) throw std::logic_error("unknown resident sequence");
  active_.reset();
}

StateAdmission ResidentDecoder::resume(const ModelRequest &request) {
  if (active_) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  auto &sequence = *sequences_.at(request.id);
  sequence.prefill = static_cast<uint32_t>(request.prompt.size());
  sequence.limit = request.maxNewTokens;
  sequence.gpuArgmaxValid = false;
  sequence.pendingToken.reset();
  model_.reset();
  active_ = request.id;
  return {.lane = 0};
}

void ResidentDecoder::end(uint64_t id) {
  if (active_ == id) active_.reset();
  sequences_.erase(id);
}

std::unique_ptr<StateRestore> ResidentDecoder::beginRestore(uint64_t id, uint32_t boundary,
                                                            std::shared_ptr<const CompositeState> state, bool,
                                                            std::function<void()>) {
  const auto it = sequences_.find(id);
  const auto *nemo = dynamic_cast<const NemoCompositeState *>(state.get());
  if (it == sequences_.end() || active_ != id || !nemo)
    throw std::logic_error("invalid resident composite state restore");
  model_.restoreState(boundary, nemo->slot->bytes);
  return {};
}

std::shared_ptr<StateReservation> ResidentDecoder::reserveState(uint64_t id, uint32_t, metal::AllocationFailure &refusal) {
  const auto it = sequences_.find(id);
  if (it == sequences_.end() || active_ != id) throw std::logic_error("unknown resident sequence");
  if (liveStates_->load(std::memory_order_relaxed) >= kMaxCachedStates) {
    refusal = metal::AllocationFailure::EngineBudget;
    return {};
  }
  return std::make_shared<NemoStateReservation>(std::make_shared<NemoStateSlot>(model_.snapshotBytes(), liveStates_));
}

std::shared_ptr<const CompositeState> ResidentDecoder::snapshot(uint64_t id) {
  const auto it = sequences_.find(id);
  if (it == sequences_.end() || active_ != id) throw std::logic_error("unknown resident sequence");
  if (liveStates_->load(std::memory_order_relaxed) >= kMaxCachedStates) return {};
  auto slot = std::make_shared<NemoStateSlot>(model_.snapshotBytes(), liveStates_);
  model_.captureState(slot->bytes);
  return std::make_shared<NemoCompositeState>(std::move(slot));
}

std::optional<std::string> ResidentDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                        std::span<const uint32_t>) {
  if (active_ != id || !sequences_.at(id)->constrained || words.size() != NemoChonkModel::vocabulary / 32)
    return "invalid mask for one target row";
  sequences_.at(id)->mask.assign(words.begin(), words.end());
  return {};
}

std::unique_ptr<ModelBatchTicket> ResidentDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                          std::function<void()> completion) {
  if (items.size() != 1 || active_ != items.front().requestId || items.front().logicalPosition != model_.length())
    throw std::logic_error("unexpected target sequence position");
  const auto &item = items.front();
  auto &s = *sequences_.at(item.requestId);
  if (plan.kind == WorkKind::Prefill) {
    if (item.inputTokens.size() != item.tokenCount) throw std::logic_error("resident prefill token span mismatch");
    auto step = std::make_unique<Step>(item.requestId, model_, telemetry_, std::move(completion));
    auto &result = step->result;
    result.consumedPromptTokens = item.tokenCount;
    result.capturedStates.reserve(item.stateCaptures.size());
    const bool last = item.logicalPosition + item.tokenCount == s.prefill;
    const PrefillLane lane{model_.length(), item.tokenCount};
    step->timing.work = prefillWork({&lane, 1}, 0, 1);
    s.gpuArgmaxValid = last;

    std::vector<uint32_t> captureTokens;
    captureTokens.reserve(item.stateCaptures.size());
    std::vector<std::shared_ptr<NemoStateSlot>> captureSlots;
    captureSlots.reserve(item.stateCaptures.size());
    for (const auto &capture : item.stateCaptures) {
      const auto *reservation = dynamic_cast<const NemoStateReservation *>(capture.reservation.get());
      if (!reservation) throw std::logic_error("invalid resident state reservation");
      captureTokens.push_back(capture.tokens);
      captureSlots.push_back(reservation->slot);
    }
    const uint32_t allowMask = s.allowMask();
    // A mid-chunk capture boundary splits the chunk into a command of its
    // own, so each stage's completion copies the state committed there.
    for (const PrefillCaptureStage &stage :
         planPrefillCaptureStages(item.logicalPosition, item.tokenCount, captureTokens)) {
      const auto slice = item.inputTokens.subspan(stage.begin, stage.end - stage.begin);
      std::vector<uint32_t> tokens(slice.begin(), slice.end());
      std::vector<uint32_t> pages(item.pageTable.begin(), item.pageTable.end());
      std::shared_ptr<NemoStateSlot> slot =
          stage.capture == PrefillCaptureStage::none ? nullptr : captureSlots[stage.capture];
      const bool computeLogits = stage.last && last;
      step->stages.push_back(Step::Stage{
          .start =
              [this, tokens = std::move(tokens), computeLogits, pages = std::move(pages), allowMask](
                  metal::CommandCompletion stageCompletion) {
                return model_.submitChunk(tokens, computeLogits, pages, std::move(stageCompletion), allowMask);
              },
          .complete =
              [this, slot = std::move(slot)](ModelStepResult &r) {
                if (!slot) return;
                model_.captureState(slot->bytes);
                r.capturedStates.push_back(std::make_shared<NemoCompositeState>(slot));
              },
      });
    }
    if (last && !s.scoreTokens.empty()) {
      step->finish = [this, &s](ModelStepResult &r) {
        const auto logits = model_.logits();
        for (uint32_t token : s.scoreTokens) r.scoreLogits.push_back(logits[token]);
        r.finished = true;
      };
    } else if (last && s.constrained && s.mask.empty()) {
      result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
    step->startNextStage();
    return step;
  }

  if (!item.stateCaptures.empty()) throw std::logic_error("resident decode state captures are not supported");
  auto step = std::make_unique<Step>(item.requestId, model_, telemetry_);
  auto &result = step->result;
  if (s.constrained && s.mask.empty()) throw std::logic_error("target decode without a mask");
  std::optional<uint32_t> token;
  bool greedyToken = false;
  if (s.pendingToken) {
    // The previous verify cycle already decided this greedy token.
    token = s.pendingToken;
    s.pendingToken.reset();
    greedyToken = true;
  } else if (s.canUseGpuArgmax()) {
    bool nonfinite = false;
    const uint32_t best = model_.argmaxToken(&nonfinite);
    if (nonfinite) throw std::runtime_error("nonfinite target logits");
    if (best != UINT32_MAX) token = best;
    greedyToken = true;
  } else {
    token = s.sample(model_.logits());
  }
  s.mask.clear();
  if (!token) {
    result.failure = "no token satisfies the output constraint";
  } else if (*token == kEnd) {
    result.finished = true;
  } else {
    s.accept(*token, result);
    if (s.generated == s.limit) {
      result.outputTokensWithoutKv = 1;
    } else {
      // Built-in MTP: draft up to mtpMaxDepth tokens with the predictor and verify
      // them in one target chunk (rows = 1 + proposals), without exceeding the
      // token budget or the KV capacity the request's pages hold. Exact greedy
      // only; every other sampling mode takes the single-row path below.
      uint32_t proposals = 0;
      if (greedyToken && s.mtpEligible(model_)) {
        const uint32_t position = model_.length();
        const uint64_t pageCapacity = uint64_t{item.pageTable.size()} * kv::kPageTokens;
        const uint32_t capacity =
            static_cast<uint32_t>(std::min<uint64_t>(model_.options().maxSeqLen, pageCapacity));
        const uint32_t room = capacity > position + 1 ? capacity - position - 1 : 0;
        const uint32_t remaining = s.limit - s.generated;
        proposals = std::min({model_.mtpMaxDepth(), remaining, room});
      }
      s.gpuArgmaxValid = true;
      if (proposals) {
        step->pending = model_.submitMtpChunk(*token, proposals, item.pageTable, std::move(completion), s.allowMask());
        step->finish = [this, &s, proposals](ModelStepResult &r) { completeMtp(r, s, proposals); };
      } else {
        step->pending =
            model_.submitChunk(result.outputTokens, true, item.pageTable, std::move(completion), s.allowMask());
      }
      if (s.constrained) result.nextDecodeStage = DecodeStage::ApplyInitialMask;
    }
  }
  return step;
}

} // namespace splash::model
