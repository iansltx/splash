// Production Nano routing, experts, reduction and idle restore on miniature planes.
#include "MoeFixture.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/ExpertStore.hpp"
#include "model/SsdReaders.hpp"
#include "model/GgufPreparation.hpp"
#include "model/NemoChonk.hpp"
#include "model/NemoWeights.hpp"
#include "ops/ResidentOps.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <thread>

using namespace splash;
using namespace splash::model;
using namespace moe_fixture;
using namespace gguf_reference;

namespace {
constexpr uint32_t E = 512, Top = 10;
constexpr float Eps = 1e-5f;

void require(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

void checkTransforms(metal::MetalBackend &gpu, const std::filesystem::path &directory) {
  const std::array<float, 3> logits{0, std::log(3.f), -std::log(3.f)};
  const auto read = NemoWeights::residual("moe_sc_read.weight", logits);
  const auto write = NemoWeights::residual("attn_write.weight", logits);
  const auto mix = NemoWeights::residual("ffn_retain.weight", logits);
  for (int i = 0; i < 3; ++i) {
    const float expected = std::array{0.5f, 0.75f, 0.25f}[i];
    require(std::abs(read[i] - expected) < 1e-6f && write[i] == 2 * read[i], "residual weights");
    for (int j = 0; j < 3; ++j)
      require(std::abs(mix[3 * i + j] - (i == j ? 0.9f + 0.1f * expected : 0)) < 1e-6f, "retain matrix");
  }
  std::vector<float> data(24 * 3 * 128);
  std::iota(data.begin(), data.end(), 0.0f);
  const auto path = directory / "rows";
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char *>(data.data()), data.size() * sizeof(float));
  WeightSource source(path);
  for (const auto &[suffix, width] : {std::pair{"k", 128u}, {"v", 64u}, {"beta", 1u}, {"k_conv", 128u}, {"v_conv", 64u}}) {
    gguf::TensorRows rows;
    rows.file = &source;
    rows.rows = 24 * 3 * width;
    rows.rowBytes = sizeof(float);
    rows.order = NemoWeights::rowOrder("blk.0.gdp_" + std::string(suffix) + ".weight");
    gguf::Image plan;
    plan.bytes = rows.rows * rows.rowBytes;
    plan.copies.push_back({0, rows});
    auto memory = zeros(gpu, plan.bytes, "reorder");
    writeGgufImage(gpu, memory, plan);
    const auto *actual = static_cast<float *>(memory.contents());
    for (uint32_t h = 0; h < 24; ++h)
      for (uint32_t r = 0; r < 3; ++r)
        for (uint32_t c = 0; c < width; ++c)
          require(actual[(r * 24 + h) * width + c] == data[(h * 3 + r) * width + c], "GDP row order");
  }
}

template <uint32_t K, uint32_t H, uint32_t Slots>
void exercise(metal::MetalBackend &gpu, const std::filesystem::path &directory, Fmt down, bool stream = false) {
  gguf::StreamedExperts pair;
  std::vector<std::unique_ptr<WeightSource>> sources;
  WeightImages images(gpu, {});
  const auto projection = [&](Fmt format, uint32_t input, uint32_t output) {
    const uint32_t count = Slots * output;
    const auto &f = kQuantFormats[format];
    auto native = makeNative(format, count, input, rng, [] { return f2h(1.0f / 128); });
    if (format == Q2K) {
      std::fill_n(native.data(), 84, 0);
      std::fill_n(native.data() + 84, 80, 255);
      for (int i = 0; i < 16; ++i) native[168 + i] = i | ((15 - i) << 4);
    }
    const auto path = directory / (sources.empty() ? "up" : "down");
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(native.data()), native.size());
    out.close();
    require(out.good(), "write fixture");
    auto &source = sources.emplace_back(std::make_unique<WeightSource>(path));
    const auto sizes = ggufPlaneBytes(f, count, input);
    gguf::TensorRows rows;
    rows.file = source.get();
    rows.type = f.ggml_type;
    rows.rows = count;
    rows.rowBytes = ggufRowBytes(f, input);
    gguf::Image plan;
    plan.bytes = sizes.plane0 + sizes.meta;
    plan.repacks.push_back({uint32_t(format), count, input, 0, 0, sizes.plane0, {rows}});
    pair.projections[sources.size()] = plan.repacks.front();
    auto image = images.loadBuffer(f.name, plan.bytes, [&gpu, plan](auto, const auto &buffer) {
      writeGgufImage(gpu, buffer, plan);
    });
    Tensor tensor;
    tensor.columns = input;
    const auto cpu = repack(format, native, count, input, &tensor.values);
    tensor.segment = ops::QuantizedSegment::planes(format, count, input, gpu.view(image, 0, sizes.plane0), {},
                                                  gpu.view(image, sizes.plane0, sizes.meta));
    require(!std::memcmp(cpu.w0.data(), tensor.segment.plane0.contents(), sizes.plane0), "repack codes");
    require(!std::memcmp(cpu.meta.data(), tensor.segment.meta.contents(), sizes.meta), "repack metadata");
    return tensor;
  };
  auto up = projection(MXFP4, K, H);
  auto dn = projection(down, H, K);
  const auto &u = up.segment, &d = dn.segment;
  auto chunks = ops::ExpertChunks::of({u.plane0, u.plane1Slot(), u.meta, u.plane0, u.plane1Slot(), u.meta,
                                       d.plane0, d.plane1Slot(), d.meta}, Slots, Slots, Slots, u, u, d);
  const auto alloc = [&](uint64_t bytes) { return zeros(gpu, bytes, "nano"); };
  const auto ones = [&](size_t n) {
    const std::vector<float> data(n, 1);
    return upload(gpu, data.data(), n * sizeof(float), "ones");
  };
  auto slots = alloc(E * 4), bias = alloc(E * 4), scales = ones(E * 3), norm = ones(K);
  // For full-sized matrices keep only the ten selected slots. The router still sees all 512 experts.
  auto *indices = static_cast<uint32_t *>(slots.contents());
  std::iota(indices, indices + Slots, 0u);
  indices[E - 1] = Slots - 1;
  if constexpr (Slots == Top) indices[Top - 1] = indices[0];
  static_cast<float *>(bias.contents())[511] = 2;
  std::unique_ptr<ExpertStore> store;
  ops::BlockMoeWeights cached;
  if (stream) {
    pair.ungated = true;
    StreamedBlocks blocks;
    blocks.blocks = {pair, pair};
    const auto shape = latentExpertShape(K, H, E, Top);
    const auto minimum = ExpertStore::minimumBytes(blocks, shape);
    require(minimum - ExpertStore::fixedBytes(blocks, shape) ==
            u.plane0.sizeBytes() + u.meta.sizeBytes() + d.plane0.sizeBytes() + d.meta.sizeBytes(),
            "unexpected gate allocation");
    store = std::make_unique<ExpertStore>(gpu, std::move(blocks), shape,
        ExpertStoreOptions{.memoryBytes = minimum, .floorBytes = minimum, .readers = std::make_shared<SsdReaders>(4)});
    store->bind(0, cached);
    chunks = cached.chunks;
  }
  unsigned misses = Top;
  for (uint32_t rows : {1u, 2u, 3u, 33u, 127u, 257u, 1u}) {
    const uint32_t routes = rows * Top, tile = rows > 32 ? 32 : 8;
    ops::MoeScratch s;
    s.selectedExperts = alloc(routes * 4);
    s.routingWeights = alloc(routes * 4);
    s.tileDescriptors = alloc(routes * sizeof(MoeTileDescriptor));
    s.tileCount = alloc(sizeof(MoeTileCount));
    s.groupedRoutes = alloc(routes * 4);
    s.routeRows = alloc(routes * 4);
    s.expertSlots = alloc(E * 4);
    s.groupedInput = alloc((routes + tile) * K * 2);
    s.expertIntermediate = alloc((routes + tile) * H * 2);
    s.expertOutput = alloc(routes * K * 2);
    auto latent = alloc(rows * K * 2), result = alloc(rows * K * 2);
    auto *x = static_cast<__bf16 *>(latent.contents());
    // Repeated rows make any difference from grouping or padding visible.
    const auto input = activations(K);
    for (uint32_t i = 0; i < rows * K; ++i) x[i] = input[i % K];
    for (uint32_t i = 0; i < rows * E; ++i)
      static_cast<float *>(s.groupedInput.contents())[i] = i % E < 9 ? 1 - float(i % E) / 10 : 0;
    // Slot 0 has a second logical id in the ten-slot fixture. Give it a two-row
    // tile in the same 32-row pass as the dense tiles, preserving the CPU result.
    const bool split = Slots == Top && rows == 33;
    if (split) {
      auto *logits = static_cast<float *>(s.groupedInput.contents());
      for (uint32_t r = 0; r < 2; ++r) std::swap(logits[r * E], logits[r * E + Top - 1]);
    }
    metal::CommandGraph graph;
    ops::resident::addBiasedRouteAndGroup(graph, s, bias, slots, {{rows, K, E, Top}, 3.16f},
                                         {rows, Top, tile, E, H / 64, K / 64, 0, 0, 0});
    if (store) store->addLatentLoad(graph, s, rows, 0);
    ops::resident::addLatentExperts(graph, latent, s, store ? cached.loadSlotTable : slots, scales, chunks,
                                    norm, result, rows, tile, routes,
                                    K, H, E, Top, u.formatId, d.formatId, Eps, true, stream);
    static_cast<void>(gpu.submitCommandAsync(graph.command()).wait());
    if (store) {
      const auto stats = store->stats();
      require(stats.resident == Top && stats.uses[0].read + stats.uses[1].read == misses,
              "wrong number of expert misses");
      require(!stats.uses[0].readAhead, "speculative reads for a block with no route history");
    }

    std::vector<float> ref(K), hidden(H);
    float denom = 0;
    const auto prob = [](uint32_t j) { return j ? 1.f / (1 + std::exp(float(j - 1) / 10 - 1)) : 0.5f; };
    for (uint32_t j = 0; j < Top; ++j) denom += prob(j);
    for (uint32_t j = 0; j < Top; ++j) {
      const auto expert = j ? j - 1 : E - 1;
      const float weight = prob(j) / denom * 3.16f;
      for (uint32_t i = j; i < routes; i += Top) {
        const uint32_t expected = split && expert == 0 && i < 2 * Top ? Top - 1 : expert;
        require(static_cast<uint32_t *>(s.selectedExperts.contents())[i] == expected, "wrong expert");
        require(std::abs(static_cast<float *>(s.routingWeights.contents())[i] - weight) < 1e-6f, "router weight");
      }
      for (uint32_t i = 0; i < H; ++i) {
        const double dot = std::inner_product(input.begin(), input.end(), up.row(indices[expert] * H + i), 0.);
        const auto v = 16 * std::tanh(std::max(dot, 0.) / 16);
        hidden[i] = bf16(v * v);
      }
      for (uint32_t i = 0; i < K; ++i)
        ref[i] += weight * bf16(std::inner_product(hidden.begin(), hidden.end(), dn.row(indices[expert] * K + i), 0.));
    }
    for (auto &v : ref) v = bf16(v);
    const auto inv = 1 / std::sqrt(std::inner_product(ref.begin(), ref.end(), ref.begin(), 0.) / K + Eps);
    double maxAbs = 0, maxRel = 0, squared = 0;
    for (uint32_t i = 0; i < rows * K; ++i) {
      const double want = bf16(ref[i % K] * inv);
      const double got = static_cast<__bf16 *>(result.contents())[i];
      require(std::isfinite(got), "nonfinite result");
      const double error = std::abs(got - want);
      maxAbs = std::max(maxAbs, error);
      maxRel = std::max(maxRel, error / std::max(0.01, std::abs(want)));
      squared += error * error;
    }
    std::cout << K << "x" << H << " " << fmtName(down) << " rows=" << rows << " abs=" << maxAbs << " rel=" << maxRel
              << " rms=" << std::sqrt(squared / (rows * K)) << std::endl;
    require(maxAbs <= 0.032 && std::sqrt(squared / (rows * K)) < 0.005, "bf16 MoE mismatch");
    if (rows == 127) {
      const auto before = gpu.memoryStats().allocatedBytes;
      if (store) {
        misses += Top;
        store->release();
        require(store->released() && store->restore(metal::admittedWithin), "streamed restore");
      }
      images.release();
      const auto after = gpu.memoryStats().allocatedBytes;
      require(after < before && !u.meta.contents() && !d.meta.contents(), "release");
      while (!images.restore(metal::admittedWithin))
        while (images.writing()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      require(gpu.memoryStats().allocatedBytes == before, "restore");
      std::cout << "released and restored " << before - after << " bytes" << std::endl;
    }
  }
}
}

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 3, "usage: nano-moe METALLIB EMPTY_DIRECTORY");
      require(std::filesystem::is_empty(argv[2]), "expected empty scratch directory");
      constexpr uint64_t store = 12ULL << 30;
      require(NemoChonkModel::optionsForServing(4096, false, store).maxChunkRows == 2048, "streamed GPU chunk");
      require(NemoChonkModel::optionsForServing(4096, true, store).maxChunkRows == 512, "ANE chunk");
      require(NemoChonkModel::optionsForServing(4096, false).maxChunkRows == 512, "resident GPU chunk");
      const auto streamed = NemoChonkModel::requiredBytes(4096, false, {.storeBytes = store});
      const auto resident = NemoChonkModel::requiredBytes(4096, false, {.down = store});
      require(streamed >= resident + 550593024, "streamed scratch must cover measured growth");
      metal::MetalBackend gpu(argv[1]);
      checkTransforms(gpu, argv[2]);
      for (auto down : {Q2K, MXFP4}) exercise<256, 256, E>(gpu, argv[2], down);
      for (auto down : {Q2K, MXFP4}) exercise<256, 256, E>(gpu, argv[2], down, true);
      for (auto down : {Q2K, MXFP4}) exercise<768, 4096, Top>(gpu, argv[2], down);
    } catch (const std::exception &e) {
      std::cerr << e.what() << std::endl;
      return 1;
    }
  }
}
