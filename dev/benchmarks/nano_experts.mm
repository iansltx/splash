// One resident Nano layer, from router logits and latent input through routed RMSNorm.
#include "tests/engine/MoeFixture.hpp"
#include "ops/ResidentOps.hpp"
#include "model/NemoWeights.hpp"
#include "ds4_gpu.h"

#include <chrono>
#include <iostream>
#include <numeric>

using namespace splash;
using namespace moe_fixture;
using namespace gguf_reference;

namespace {
constexpr uint32_t E = 512, Top = 10, K = 768, H = 4096;
constexpr uint32_t Up = kQuantFormats[MXFP4].ggml_type, Down = kQuantFormats[Q2K].ggml_type;
constexpr float Eps = 1e-5f, Scale = 3.16f;

void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(why);
}

void measure(metal::MetalBackend &gpu, const char *path, const char *block) {
  std::optional<model::OpenGguf> weights;
  if (path) {
    weights.emplace(std::vector<std::filesystem::path>{path});
    check(model::NemoWeights(weights->file()).balanced, "expected Nano Balanced");
  }
  const size_t down = size_t(E) * H * rowBytes(MXFP4, K);
  const size_t bias = down + size_t(E) * K * rowBytes(Q2K, H);
  const size_t norm = bias + E * sizeof(float), bytes = bias + 16384;
  std::unique_ptr<void, decltype(&free)> map(aligned_alloc(16384, bytes), free);
  check(map != nullptr, "model allocation");
  auto *data = static_cast<uint8_t *>(map.get());
  std::fill_n(reinterpret_cast<float *>(data + bias), E, 0.f);
  std::fill_n(reinterpret_cast<float *>(data + norm), K, 1.f);
  const auto projection = [&](Fmt fmt, uint32_t input, uint32_t output, size_t offset) {
    std::vector<uint8_t> native;
    if (weights) {
      // Only the two projections change. Keep the same controlled router and latent distributions.
      const auto &file = weights->file();
      const auto &t = file.require(std::string("blk.") + block + (fmt == MXFP4 ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight"));
      check(t.type == kQuantFormats[fmt].ggml_type && t.bytes == size_t(E) * output * rowBytes(fmt, input),
            "unexpected expert tensor");
      native.resize(t.bytes);
      file.source(t.file).readData(t.offset, native);
    } else {
      // Center 2-bit weights (mean code 1.5) and vary block scales.
      bool scale = false;
      native = makeNative(fmt, E * output, input, rng, [&] {
        if (fmt == MXFP4) return f2h(std::ldexp(1.f, -8 + int(rng() % 3)));
        scale = !scale;
        return f2h((scale ? 1.f : 1.5f) * (0.75f + (rng() % 512) / 1024.f) / 1024.f);
      });
    }
    std::memcpy(data + offset, native.data(), native.size());
    return planeSegment(gpu, fmt, repack(fmt, native, E * output, input, nullptr), E * output, input);
  };
  auto u = projection(MXFP4, K, H, 0), d = projection(Q2K, H, K, down);
  if (weights) weights->checkUnchanged();
  auto chunks = ops::ExpertChunks::of({u.plane0, u.plane1Slot(), u.meta, u.plane0, u.plane1Slot(), u.meta,
                                       d.plane0, d.plane1Slot(), d.meta}, E, E, E, u, u, d);
  check(ds4_gpu_set_model_map(data, bytes), "DS4 mapping");
  const auto alloc = [&](size_t n) { return zeros(gpu, n, "nano"); };
  auto slots = alloc(E * 4), scales = alloc(E * 3 * 4), b = alloc(E * 4), n = upload(gpu, data + norm, K * 4, "norm");
  std::iota(static_cast<uint32_t *>(slots.contents()), static_cast<uint32_t *>(slots.contents()) + E, 0u);
  std::fill_n(static_cast<float *>(scales.contents()), E * 3, 1.f);

  std::cout << "rows,distinct,reps,round,splash_us,ds4_us,relative_l2" << std::endl;
  for (int scenario : {1, 8, 32, 33, 63, 64, 128, 256, 257, 512, 2048, -128}) {
    @autoreleasepool {
      const uint32_t t = std::abs(scenario), routes = t * Top, tile = t > 32 ? 32 : 8;
      const uint32_t tiles = std::min(routes, routes / tile + E);
      ops::MoeScratch s;
      s.selectedExperts = alloc(routes * 4);
      s.routingWeights = alloc(routes * 4);
      s.tileDescriptors = alloc(tiles * sizeof(MoeTileDescriptor));
      s.tileCount = alloc(sizeof(MoeTileCount));
      s.groupedRoutes = alloc(routes * 4);
      s.routeRows = alloc(routes * 4);
      s.expertSlots = alloc(E * 4);
      s.expertIntermediate = alloc((routes + tile) * H * 2);
      s.expertOutput = alloc(routes * K * 2);
      auto x = alloc(t * K * 2), y = alloc(t * K * 2), grouped = alloc((routes + tile) * K * 2);
      std::vector<std::unique_ptr<ds4_gpu_tensor, decltype(&ds4_gpu_tensor_free)>> tensors;
      const auto tensor = [&](size_t count) {
        auto *p = ds4_gpu_tensor_alloc(count * 4);
        check(p != nullptr, "DS4 allocation");
        tensors.emplace_back(p, ds4_gpu_tensor_free);
        return p;
      };
      auto *dx = tensor(t * K), *dy = tensor(t * K), *ids = tensor(routes), *w = tensor(routes);
      auto *mid = tensor(routes * H), *part = tensor(routes * K), *acc = tensor(t * K), *lists = tensor(E * t), *counts = tensor(E);
      std::array<uint32_t, E> experts;
      std::iota(experts.begin(), experts.end(), 0u);
      // Amortize submission on short batches. One decode submission visits 280 distinct slots.
      const uint32_t reps = t == 1 ? 28 : t == 8 ? 4 : 1;
      std::vector<metal::MetalBuffer> logits;
      std::vector<ds4_gpu_tensor *> dl;
      std::vector<uint32_t> expected(routes);
      std::array<bool, E> used{};
      for (uint32_t r = 0; r < reps; ++r) {
        auto &scores = logits.emplace_back(alloc(t * E * 4));
        for (uint32_t i = 0; i < t; ++i) {
          if (t == 1) {
            if (!r) std::shuffle(experts.begin(), experts.end(), rng);
            else std::rotate(experts.begin(), experts.begin() + Top, experts.end());
          } else if (scenario > 0 || !i) {
            std::shuffle(experts.begin(), experts.end(), rng);
          }
          for (uint32_t j = 0; j < Top; ++j) {
            expected[i * Top + j] = experts[j];
            used[experts[j]] = true;
            static_cast<float *>(scores.contents())[i * E + experts[j]] = 2.f - .15f * j;
          }
        }
        dl.push_back(tensor(t * E));
        std::memcpy(ds4_gpu_tensor_contents(dl.back()), scores.contents(), t * E * 4);
      }
      auto *input = static_cast<float *>(ds4_gpu_tensor_contents(dx));
      auto *result = static_cast<float *>(ds4_gpu_tensor_contents(dy));
      for (uint32_t i = 0; i < t * K; ++i) {
        auto v = __bf16(std::uniform_real_distribution<float>(-1, 1)(rng));
        static_cast<__bf16 *>(x.contents())[i] = v;
        input[i] = v;
      }
      const auto splashRun = [&] {
        metal::CommandGraph graph;
        for (uint32_t r = 0; r < reps; ++r) {
          // The model regenerates logits each layer. Keep ours immutable across repetitions.
          s.groupedInput = logits[r];
          ops::resident::addBiasedRouteAndGroup(graph, s, b, slots, {{t, 3072, E, Top}, Scale},
                                               {t, Top, tile, E, H / 64, K / 64, 0, 0, 0});
          s.groupedInput = grouped;
          ops::resident::addLatentExperts(graph, x, s, slots, scales, chunks, n, y, t, tile, tiles, K, H, E, Top,
                                          u.formatId, d.formatId, Eps, true);
        }
        static_cast<void>(gpu.submitCommandAsync(graph.dispatches()).wait());
      };
      const auto ds4Run = [&] {
        check(ds4_gpu_begin_commands(), "DS4 begin");
        for (uint32_t r = 0; r < reps; ++r) {
          check(ds4_gpu_m5_moe_router_tensor(ids, w, dl[r], data, bytes, bias, t, E, Top, false, Scale), "router");
          if (t >= 64) {
            check(ds4_gpu_qwen4_moe_build_lists_tensor(lists, counts, ids, t, Top, E, t), "lists");
            check(ds4_gpu_m5_expert_mm_tensor(mid, dx, lists, counts, ids, nullptr, data, bytes, 0, Up,
                                               E, E, t, Top, K, H, true, 16), "up mm");
            check(ds4_gpu_m5_expert_mm_tensor(part, mid, lists, counts, ids, nullptr, data, bytes, down, Down,
                                               E, E, t, Top, H, K, false, 0), "down mm");
            check(ds4_gpu_qwen4_moe_reduce_tensor(acc, part, w, nullptr, nullptr, nullptr, nullptr,
                                                  t, Top, Top, K, 0), "reduce");
          } else {
            check(ds4_gpu_m5_moe_experts_up_sqrelu_tensor(mid, dx, ids, data, bytes, 0, Up, t, E, Top, K, H, 16), "up");
            check(ds4_gpu_m5_moe_experts_down_accum_tensor(acc, mid, ids, w, data, bytes, down, Down,
                                                           t, E, Top, H, K), "down");
          }
          check(ds4_gpu_m5_rmsnorm_tensor(dy, acc, data, bytes, norm, t, K, 0, Eps), "norm");
        }
        check(ds4_gpu_end_commands(), "DS4 end");
      };
      const auto time = [&](auto run) {
        const auto start = std::chrono::steady_clock::now();
        run();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps;
      };
      for (int i = -2; i < 11; ++i) {
        @autoreleasepool {
          double su, du;
          if (i % 2) {
            su = time(splashRun);
            du = time(ds4Run);
          } else {
            du = time(ds4Run);
            su = time(splashRun);
          }
          // Both runtimes reuse scratch. Validate the last layer of each submission.
          check(!std::memcmp(expected.data(), s.selectedExperts.contents(), routes * 4) &&
                !std::memcmp(expected.data(), ds4_gpu_tensor_contents(ids), routes * 4), "wrong routes");
          const auto *weights = static_cast<float *>(ds4_gpu_tensor_contents(w));
          for (uint32_t j = 0; j < routes; ++j)
            check(std::abs(static_cast<float *>(s.routingWeights.contents())[j] - weights[j]) < 1e-6f, "router weight");
          double error = 0, ref = 0;
          for (uint32_t j = 0; j < t * K; ++j) {
            const double a = static_cast<__bf16 *>(y.contents())[j], z = result[j];
            error += (a - z) * (a - z);
            ref += z * z;
          }
          const double l2 = std::sqrt(error / ref);
          check(l2 < .02, "output mismatch");
          if (i >= 0) std::cout << t << ',' << std::count(used.begin(), used.end(), true) << ',' << reps << ','
                                << i << ',' << su << ',' << du << ',' << l2 << std::endl;
        }
      }
    }
  }
  ds4_gpu_cleanup();
}
}

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      check(argc == 2 || argc == 4, "usage: nano-experts METALLIB [BALANCED_GGUF GGUF_BLOCK]");
      metal::MetalBackend gpu(argv[1]);
      check(ds4_gpu_init(), "DS4 init");
      measure(gpu, argc == 4 ? argv[2] : nullptr, argc == 4 ? argv[3] : nullptr);
    } catch (const std::exception &e) {
      std::cerr << e.what() << std::endl;
      return 1;
    }
  }
}
