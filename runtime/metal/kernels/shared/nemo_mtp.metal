#include "metal/abi/NemoChonk.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>
using namespace metal;

// The MTP predictor's pair input: dst[r] = [rmsnorm(emb[r], norm_e) ; rmsnorm(hidden[r], norm_h)]
// (2 * width BF16 per row), the eh_proj input of the predictor block.
kernel void nemo_mtp_pair(device const bfloat *emb [[buffer(0)]],
                          device const bfloat *hidden [[buffer(1)]],
                          device const float *norm_e [[buffer(2)]],
                          device const float *norm_h [[buffer(3)]],
                          device bfloat *dst [[buffer(4)]],
                          constant NemoMtpPairParams &p [[buffer(5)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  if (group >= p.rows) return;
  device const bfloat *e = emb + ulong(group) * p.width;
  device const bfloat *h = hidden + ulong(group) * p.width;
  device bfloat *y = dst + ulong(group) * 2u * p.width;

  float sqe = 0.0f;
  float sqh = 0.0f;
  for (uint d = tid; d < p.width; d += 256) {
    const float ev = float(e[d]);
    const float hv = float(h[d]);
    sqe += ev * ev;
    sqh += hv * hv;
  }
  const float inv_e = rms_inverse_of_sums<8>(sqe, p.width, red, tid, lane, sg, p.eps);
  const float inv_h = rms_inverse_of_sums<8>(sqh, p.width, red, tid, lane, sg, p.eps);
  for (uint d = tid; d < p.width; d += 256) {
    y[d] = bfloat(float(e[d]) * inv_e * norm_e[d]);
    y[p.width + d] = bfloat(float(h[d]) * inv_h * norm_h[d]);
  }
}

// Reduces NemoArgmaxPartial groups (nemo_argmax_f32 output) to the winning token
// id, with the same tie rule as NemoChonkModel::argmaxToken. Lets a draft step
// chain its argmax token straight into the next step's embedding lookup on GPU.
kernel void nemo_argmax_reduce(device const NemoArgmaxPartial *partials [[buffer(0)]],
                               device uint *out [[buffer(1)]],
                               constant NemoArgmaxReduceParams &p [[buffer(2)]],
                               uint tid [[thread_index_in_threadgroup]]) {
  if (tid != 0u) return;
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint g = 0; g < p.groups; ++g) {
    const float v = partials[g].val;
    const uint i = partials[g].idx;
    if (isinf(v)) {
      best_v = INFINITY;
      best_i = 0xFFFFFFFFu;
      break;
    }
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  out[0] = best_i;
}
