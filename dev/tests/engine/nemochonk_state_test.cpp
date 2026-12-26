// State snapshot sizing for NemoChonk's recurrent GDP state (32 GDP layers of
// 40; the 8 DSA layers' KV pages live in the paged KV cache). Capture and
// restore themselves need a loaded GGUF, because the weights allocate the GDP
// state buffers; this checks the shape-determined snapshot size and layout.
#include "TestChecks.hpp"
#include "model/NemoChonk.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>

namespace {

using splash::model::NemoChonkConfig;
using splash::model::NemoChonkModel;
using splash::test::require;

// NemoChonk-Nano-95B-A7B's shapes.
constexpr NemoChonkConfig nemoConfig() {
  NemoChonkConfig c{};
  c.blocks = 40;
  c.hidden = 3072;
  c.vocab = 262144;
  c.ssmHeads = 24;
  c.ssmKeyDim = 128;
  c.ssmValDim = 64;
  c.ssmInner = 4608;
  c.ssmConvK = 4;
  c.householder = 3;
  c.attnHeads = 32;
  c.headDim = 256;
  c.idxHeads = 16;
  c.idxDim = 128;
  c.idxTopK = 2048;
  return c;
}

void snapshotSizeFollowsShapes() {
  const NemoChonkConfig c = nemoConfig();
  constexpr uint32_t kGdpLayers = 32;
  // conv state [ssmConvK-1, ssmHeads * (key + householder * (key + val))]
  // followed by ssm state [ssmHeads, ssmValDim, ssmKeyDim], both fp32.
  constexpr uint64_t kConvChannels = 24ULL * (128ULL + 3ULL * (128ULL + 64ULL));
  constexpr uint64_t kConvBytes = 3ULL * kConvChannels * sizeof(float);
  constexpr uint64_t kSsmBytes = 24ULL * 64ULL * 128ULL * sizeof(float);
  constexpr uint64_t kLayerBytes = kConvBytes + kSsmBytes;
  constexpr uint64_t kTotal = kGdpLayers * kLayerBytes;

  const uint64_t bytes = NemoChonkModel::stateSnapshotBytes(c, kGdpLayers);
  require(bytes != 0, "snapshotBytes must be non-zero");
  require(bytes == kTotal, "snapshot size must match the per-layer shape formula");
  require(bytes == NemoChonkModel::stateSnapshotBytes(c, kGdpLayers),
          "snapshot size must be deterministic across calls");
  require(NemoChonkModel::stateSnapshotBytes(c, kGdpLayers + 1) - bytes == kLayerBytes,
          "each extra GDP layer must add exactly one layer of conv + ssm state");
  require(NemoChonkModel::stateSnapshotBytes(c, 0) == 0, "zero GDP layers must snapshot zero bytes");
  require(NemoChonkModel::stateSnapshotBytes(NemoChonkConfig{}, kGdpLayers) == 0,
          "empty shapes must snapshot zero bytes");
  NemoChonkConfig noConv = c;
  noConv.ssmConvK = 0;
  require(NemoChonkModel::stateSnapshotBytes(noConv, 1) == kSsmBytes,
          "ssmConvK=0 must insert no conv history bytes");
  NemoChonkConfig noHouseholder = c;
  noHouseholder.householder = 0;
  constexpr uint64_t kPlainConvBytes = 3ULL * (24ULL * 128ULL) * sizeof(float);
  require(NemoChonkModel::stateSnapshotBytes(noHouseholder, 1) == kPlainConvBytes + kSsmBytes,
          "householder=0 must shrink the conv state to key-only channels");
}

} // namespace

int main() try {
  snapshotSizeFollowsShapes();
  std::printf("nemochonk-state: PASS\n");
  return 0;
} catch (const std::exception &error) {
  std::fprintf(stderr, "nemochonk-state: FAIL: %s\n", error.what());
  return 1;
}
