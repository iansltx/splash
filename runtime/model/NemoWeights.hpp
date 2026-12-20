#pragma once

#include "Checked.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/NemoChonk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>

namespace splash::model {

// Canonical Nano names refer to the original source ranges, including on idle restore.
struct NemoWeights final {
  const GgufFile &source;
  bool balanced;
  NemoChonkConfig config{};
  NemoWeightBytes bytes;
  std::map<std::string, const GgufTensor *, std::less<>> tensors;

  const GgufTensor &require(const std::string &name) const { return *tensors.at(name); }
  const GgufTensor *find(const std::string &name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : it->second;
  }

  // DS4 [head, Householder, channel] -> GDP [Householder, head, channel].
  static gguf::RowOrder rowOrder(std::string_view name) {
    if (name.ends_with(".gdp_k.weight") || name.ends_with(".gdp_k_conv.weight")) return {0, 128, 3, 24};
    if (name.ends_with(".gdp_v.weight") || name.ends_with(".gdp_v_conv.weight")) return {0, 64, 3, 24};
    if (name.ends_with(".gdp_beta.weight")) return {0, 1, 3, 24};
    return {};
  }

  static std::array<float, 9> residual(const std::string &name, const std::array<float, 3> &logits) {
    const auto sigmoid = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    std::array<float, 9> values{};
    for (size_t i = 0; i < logits.size(); ++i) {
      if (!std::isfinite(logits[i])) throw GgufError("nonfinite residual: " + name);
      if (name.ends_with("_retain.weight")) values[i * 4] = 1.0f - 0.1f * sigmoid(-logits[i]);
      else values[i] = (name.ends_with("_write.weight") ? 2.0f : 1.0f) * sigmoid(logits[i]);
    }
    return values;
  }

  explicit NemoWeights(const GgufFile &file)
      : source(file), balanced(file.metadata().architecture() == "mistral5") {
    const auto &meta = file.metadata();
    const auto arch = meta.architecture();
    if (!balanced && arch != "nemochonk") throw GgufError("unexpected NemoChonk architecture: " + arch);
    if (file.rotation()) throw GgufError("unsupported Nano rotation");
    const auto integer = [&](std::string key, uint32_t expected) {
      key = arch + "." + key;
      if (meta.integerValue(key) != expected) throw GgufError("expected " + key + " = " + std::to_string(expected));
      return expected;
    };
    const auto scalar = [&](std::string key, float expected) {
      key = arch + "." + key;
      auto value = meta.floatValue(key);
      if (!value || static_cast<float>(*value) != expected) throw GgufError("invalid " + key);
      return expected;
    };
    constexpr std::string_view pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    integer("block_count", balanced ? 44 : 40);
    integer("context_length", NemoChonkModel::maximumContext);
    if (meta.stringValue("tokenizer.ggml.model") != "gpt2") throw GgufError("unexpected Nano tokenizer");
    config.blocks = 40;
    config.hidden = integer("embedding_length", 3072);
    config.vocab = NemoChonkModel::vocabulary;
    config.denseFfn = 12288;
    config.attnHeads = integer("attention.head_count", 16);
    config.headDim = integer("attention.key_length", 256);
    config.idxHeads = integer(balanced ? "dsa.head_count" : "attention.indexer.head_count", 4);
    config.idxDim = integer(balanced ? "dsa.head_dim" : "attention.indexer.key_length", 128);
    config.idxTopK = integer(balanced ? "dsa.top_k" : "attention.indexer.top_k", 2048);
    config.ssmHeads = integer(balanced ? "gdp.qk_head_count" : "ssm.group_count", 24);
    config.ssmKeyDim = integer(balanced ? "gdp.qk_head_dim" : "ssm.state_size", 128);
    config.ssmConvK = integer(balanced ? "gdp.conv_kernel" : "ssm.conv_kernel", 4);
    config.ssmInner = 1536;
    config.ssmValDim = 64;
    config.experts = integer("expert_count", 512);
    config.expertsPerToken = integer("expert_used_count", 10);
    config.moeLatent = integer(balanced ? "expert_latent_dim" : "moe_latent_size", 768);
    config.moeExpertFfn = 4096;
    config.rmsEps = scalar("attention.layer_norm_rms_epsilon", 1e-5f);
    config.routedScale = scalar(balanced ? "expert_weight_scale" : "expert_weights_scale", 3.16f);
    if (meta.integerValue("tokenizer.ggml.bos_token_id") != 1 || meta.integerValue("tokenizer.ggml.eos_token_id") != 2)
      throw GgufError("unexpected Nano BOS/EOS");
    if (balanced) {
      if (meta.stringValue("mistral5.variant") != "nano" ||
          meta.stringValue("mistral5.hybrid_layer_pattern") != pattern ||
          meta.stringValue("mistral5.router_bias_space") != "score" ||
          meta.stringValue("tokenizer.ggml.pre") != "tekken" ||
          meta.integerValue("tokenizer.ggml.tekken_special_count") != 1000)
        throw GgufError("expected Mistral 5 Nano, score bias and Tekken");
      integer("nextn_predict_layers", 1);
      integer("gdp.v_head_count", 24);
      integer("gdp.v_head_dim", 64);
      integer("gdp.num_householder", 3);
      integer("wide_residual.count", 3);
      integer("attention.head_count_kv", 1);
      integer("attention.value_length", 256);
      integer("feed_forward_length", 12288);
      integer("expert_feed_forward_length", 4096);
      integer("expert_shared_count", 1);
      scalar("gdp.decay_lower_bound", 0);
      scalar("wide_residual.max_forget", 0.1f);
      scalar("squared_relu_tanh_clamp_scale", 16);
    } else {
      integer("vocab_size", config.vocab);
      integer("ssm.inner_size", config.ssmInner);
      if (meta.contains("nemochonk.attention.layer_norm_epsilon")) scalar("attention.layer_norm_epsilon", 1e-6f);
      if (meta.integerValue("nemochonk.feed_forward_length") != 12288) {
        const auto lengths = file.numericArray("nemochonk.feed_forward_length");
        if (!lengths || lengths->size() != config.blocks)
          throw GgufError("invalid nemochonk.feed_forward_length");
        for (size_t i = 0; i < lengths->size(); ++i)
          if ((*lengths)[i] != (i < 2 || i >= 38 ? 12288 : 0))
            throw GgufError("invalid nemochonk.feed_forward_length");
      }
    }

    constexpr auto mxfp4 = kQuantFormats[GGUF_FMT_MXFP4].ggml_type;
    constexpr auto q2k = kQuantFormats[GGUF_FMT_Q2K].ggml_type;
    std::string dst, src;
    const auto bind = [&](std::string name, std::string ds4, std::vector<uint64_t> shape, uint32_t type = ggml::kF32) {
      const auto &t = file.require(src + (balanced && !ds4.empty() ? ds4 : name));
      if (t.type != type) throw GgufError("expected type " + ggmlTypeName(type) + " for " + t.name + ", got " + ggmlTypeName(t.type));
      shape.resize(std::max(shape.size(), t.dims.size()), 1);
      if (t.dims != shape) throw GgufError("invalid Nano shape: " + t.name);
      tensors.emplace(dst + name, &t);
      if (name == "ffn_up_exps.weight") bytes.up += t.bytes;
      else if (name == "ffn_down_exps.weight") bytes.down += t.bytes;
      else bytes.shared += t.bytes;
    };
    const auto q8 = [&](std::string name, std::string ds4, uint32_t in, uint32_t out) {
      bind(name + ".weight", ds4.empty() ? "" : ds4 + ".weight", {in, out}, ggml::kQ8_0);
    };
    const auto residual = [&](std::string stage) {
      bind(stage + "_norm.weight", "", {3072});
      bind("hc_" + stage + "_read.weight", stage + "_read.weight", {3});
      bind("hc_" + stage + "_write.weight", stage + "_write.weight", {3});
      bind("hc_" + stage + "_mix.weight", stage + "_retain.weight",
           balanced ? std::vector<uint64_t>{3} : std::vector<uint64_t>{3, 3});
    };

    q8("token_embd", "", 3072, config.vocab);
    q8("output", "", 3072, config.vocab);
    bind("output_norm.weight", "", {3072});
    bind("hc_head_read.weight", "output_wide_read.weight", {3});

    // DS4 gives a standalone dense FFN its own block. Each E shares its mixer's block.
    uint32_t block = 0, index = 0;
    for (size_t pos = 0; pos < pattern.size(); ++index) {
      const bool dsa = pattern[pos++] == '*';
      const char ffn = pos < pattern.size() ? pattern[pos] : 0;
      dst = "blk." + std::to_string(index) + ".";
      src = "blk." + std::to_string(block++) + ".";
      residual("attn");
      if (dsa) {
        q8("attn_q", "", 3072, 4096);
        q8("attn_k", "", 3072, 256);
        q8("attn_v", "", 3072, 256);
        q8("attn_output", "", 4096, 3072);
        q8("indexer.attn_q_b", "idx_wq_b", 3072, 512);
        q8("indexer.attn_k", "idx_wk", 3072, 128);
        bind("indexer.proj.weight", "idx_weights.weight", {3072, 4}, balanced ? ggml::kQ8_0 : ggml::kF32);
        for (std::string suffix : {".weight", ".bias"}) {
          bind("indexer.q_norm" + suffix, "idx_q_norm" + suffix, {3072});
          bind("indexer.k_norm" + suffix, "idx_k_norm" + suffix, {128});
        }
      } else {
        q8("attn_q", "gdp_q", 3072, 3072);
        q8("attn_k", "gdp_k", 3072, 9216);
        q8("attn_v", "gdp_v", 3072, 4608);
        q8("attn_gate", "gdp_gate", 3072, 1536);
        q8("attn_output", "gdp_out", 1536, 3072);
        q8("ssm_beta", "gdp_beta", 3072, 72);
        q8("ssm_alpha", "gdp_decay", 3072, 24);
        if (balanced) {
          bind("gdp_q_conv.weight", "", {4, 3072});
          bind("gdp_k_conv.weight", "", {4, 9216});
          bind("gdp_v_conv.weight", "", {4, 4608});
        } else bind("ssm_conv1d.weight", "", {4, 16896});
        bind("ssm_a.weight", "gdp_a_log.weight", {24});
        bind("ssm_dt.bias", "gdp_dt_bias.weight", {24});
        bind("ssm_norm.weight", "gdp_o_norm.weight", {1536});
      }
      if (ffn != '-' && ffn != 'E') continue;
      ++pos;
      if (balanced && ffn == '-') src = "blk." + std::to_string(block++) + ".";
      residual("ffn");
      if (ffn == '-') {
        q8("ffn_up", "", 3072, 12288);
        q8("ffn_down", "", 12288, 3072);
        continue;
      }
      bind("hc_moe_read.weight", "moe_sc_read.weight", {3});
      bind("ffn_pre_exp_norm.weight", "moe_sc_norm.weight", {3072});
      bind("ffn_routed_norm.weight", "moe_up_norm.weight", {768});
      bind("exp_probs_b.bias", "ffn_exp_probs_b", {512});
      bind("ffn_gate_inp.weight", "", {3072, 512});
      q8("ffn_latent_down", "moe_down_proj", 3072, 768);
      q8("ffn_latent_up", "moe_up_proj", 768, 3072);
      q8("ffn_up_shexp", "", 3072, 4096);
      q8("ffn_down_shexp", "", 4096, 3072);
      bind("ffn_up_exps.weight", "", {768, 4096, 512}, mxfp4);
      bind("ffn_down_exps.weight", "", {4096, 768, 512}, balanced ? q2k : mxfp4);
    }
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    for (const auto &t : file.tensors())
      ranges.emplace_back(t.offset, checkedAdd<GgufError>(t.offset, t.bytes, t.name));
    std::ranges::sort(ranges);
    for (size_t i = 1; i < ranges.size(); ++i)
      if (ranges[i].first < ranges[i - 1].second) throw GgufError("overlapping Nano tensors at " + std::to_string(ranges[i].first));

    const auto active = std::ranges::count_if(file.tensors(), [&](const auto &t) {
      return !balanced || !t.name.starts_with("mtp.");
    });
    if (index != config.blocks || tensors.size() != static_cast<size_t>(active))
      throw GgufError("unexpected Nano layers or tensors");
  }
};

} // namespace splash::model
