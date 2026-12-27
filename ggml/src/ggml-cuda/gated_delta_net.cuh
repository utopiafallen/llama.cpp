#include "common-context.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the inputs that the kernel computes itself: q and k as rms_norm + scale of the raw rows, beta as the sigmoid of
// the logits, the gate as softplus(alpha + dt)*a. alpha has the strides of beta
struct ggml_cuda_gated_delta_net_prologue {
    const ggml_tensor * q;        // the raw rows, of the type of the q of the gdn
    const ggml_tensor * k;
    const ggml_tensor * v;        // the raw value rows, before the square-state pad (only with r_steps > 1)
    float               eps;      // of the rms_norm
    float               qk_scale; // of the scale after it
    const float *       beta;     // the logits, [h*r, n_tokens] when r_steps > 1
    int64_t             sb1, sb2, sb3;
    int64_t             beta_token_stride; // dim-1 stride of a 2d beta (only with r_steps > 1)
    const float *       alpha;
    int64_t             alpha_token_stride; // dim-1 stride of a 2d alpha (only with r_steps > 1)
    const float *       dt;       // [H]
    const float *       a;        // [H]
    int                 r_steps;  // householder steps per token (1 = per-step layout, no pads)
    int                 v_width;  // unpadded value width (S_v when r_steps <= 1)
};

// whether dst with these fused stores runs the kernel that takes the tokens one by one, the only one with a prologue
bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache);

// the gdn with the fused stores and the prologue (see ggml_cuda_try_fuse_gdn_prologue)
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                           ggml_cuda_gated_delta_net_fused_cache cache,
                                           ggml_cuda_gated_delta_net_prologue pro);
