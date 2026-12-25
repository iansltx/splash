// Staging of a resident prefill chunk around its state-capture boundaries.
// The plan only sees token offsets (no weights, no Metal), so the split and
// validation rules run off-model.
#include "TestChecks.hpp"
#include "model/ResidentDecoder.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <stdexcept>
#include <vector>

namespace {

using splash::model::planPrefillCaptureStages;
using splash::model::PrefillCaptureStage;
using splash::test::require;

std::vector<PrefillCaptureStage> plan(uint32_t position, uint32_t count, std::vector<uint32_t> captures) {
  return planPrefillCaptureStages(position, count, captures);
}

void rejects(const std::function<void()> &call, const char *what) {
  bool threw = false;
  try {
    call();
  } catch (const std::logic_error &) {
    threw = true;
  }
  require(threw, what);
}

void chunkWithoutCapturesIsOneStage() {
  const auto stages = plan(1024, 512, {});
  require(stages.size() == 1, "a chunk without captures must be one command");
  require(stages[0].begin == 0 && stages[0].end == 512, "the stage must cover the whole chunk");
  require(stages[0].last, "the single stage is the chunk's final stage");
  require(stages[0].capture == PrefillCaptureStage::none, "no capture is taken without a boundary");
}

void midChunkCapturesSplitTheChunk() {
  const auto stages = plan(1024, 512, {1088, 1152});
  require(stages.size() == 3, "two mid-chunk boundaries must split the chunk in three");
  require(stages[0].begin == 0 && stages[0].end == 64 && !stages[0].last && stages[0].capture == 0,
          "the first stage ends at the first boundary and captures it");
  require(stages[1].begin == 64 && stages[1].end == 128 && !stages[1].last && stages[1].capture == 1,
          "the second stage ends at the second boundary and captures it");
  require(stages[2].begin == 128 && stages[2].end == 512 && stages[2].last &&
              stages[2].capture == PrefillCaptureStage::none,
          "the final stage runs to the chunk end without a boundary capture");
}

void trailingCaptureRidesTheFinalStage() {
  const auto stages = plan(2048, 512, {2112, 2560});
  require(stages.size() == 2, "one mid boundary and the chunk end make two stages");
  require(stages[0].begin == 0 && stages[0].end == 64 && !stages[0].last && stages[0].capture == 0,
          "the mid boundary must split the chunk");
  require(stages[1].begin == 64 && stages[1].end == 512 && stages[1].last && stages[1].capture == 1,
          "a capture at the chunk end is taken by the final stage");
}

void endOnlyCaptureKeepsOneStage() {
  const auto stages = plan(0, 256, {256});
  require(stages.size() == 1, "a capture only at the chunk end needs no split");
  require(stages[0].begin == 0 && stages[0].end == 256 && stages[0].last && stages[0].capture == 0,
          "the final stage must carry the end capture");
}

void boundariesMustAscendInsideTheChunk() {
  rejects([] { plan(1024, 512, {1024}); }, "a capture at the chunk start must be rejected");
  rejects([] { plan(1024, 512, {1023}); }, "a capture before the chunk start must be rejected");
  rejects([] { plan(1024, 512, {1600}); }, "a capture past the chunk end must be rejected");
  rejects([] { plan(1024, 512, {1152, 1088}); }, "descending capture boundaries must be rejected");
  rejects([] { plan(1024, 512, {1088, 1088}); }, "duplicate capture boundaries must be rejected");
  rejects([] { plan(1024, 512, {1536, 1600}); }, "a capture after the chunk end must be rejected");
  rejects([] { plan(1024, 0, {}); }, "a zero-token chunk must be rejected");
}

void everyTokenOfTheChunkIsCoveredOnce() {
  const auto stages = plan(4096, 512, {4128, 4192, 4256, 4608});
  uint32_t covered = 0;
  for (size_t i = 0; i < stages.size(); ++i) {
    require(stages[i].begin == covered, "each stage must start where the previous one ended");
    require(stages[i].end > stages[i].begin, "each stage must run forward");
    require(stages[i].last == (i + 1 == stages.size()), "only the last stage is final");
    covered = stages[i].end;
  }
  require(covered == 512, "the stages must cover every token of the chunk exactly once");
  require(stages.size() == 4, "three mid boundaries make four stages");
  for (size_t i = 0; i + 1 < stages.size(); ++i)
    require(stages[i].capture == i, "each mid stage must capture its boundary's entry");
  require(stages.back().capture == 3, "the final stage must capture the boundary at the chunk end");
}

} // namespace

int main() try {
  chunkWithoutCapturesIsOneStage();
  midChunkCapturesSplitTheChunk();
  trailingCaptureRidesTheFinalStage();
  endOnlyCaptureKeepsOneStage();
  boundariesMustAscendInsideTheChunk();
  everyTokenOfTheChunkIsCoveredOnce();
  std::printf("resident-decoder-stages: PASS\n");
  return 0;
} catch (const std::exception &error) {
  std::fprintf(stderr, "resident-decoder-stages: FAIL: %s\n", error.what());
  return 1;
}
