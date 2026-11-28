#ifndef AVF_GGML_COMPAT_H
#define AVF_GGML_COMPAT_H

#include <ggml.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline struct ggml_tensor * ggml_round_bf16(struct ggml_context * ctx, struct ggml_tensor * a) {
    return ggml_round(ctx, a);
}

static inline struct ggml_tensor * ggml_gelu_erf_approx(struct ggml_context * ctx, struct ggml_tensor * a) {
    return ggml_gelu_erf(ctx, a);
}

static inline struct ggml_tensor * ggml_mul_mat_acc(struct ggml_context * ctx,
                                                    struct ggml_tensor * a,
                                                    struct ggml_tensor * b,
                                                    struct ggml_tensor * acc) {
    struct ggml_tensor * prod = ggml_mul_mat(ctx, a, b);
    return acc ? ggml_add(ctx, prod, acc) : prod;
}

static inline struct ggml_tensor * ggml_conv_3d_direct_f16(struct ggml_context * ctx,
                                                           struct ggml_tensor * a,
                                                           struct ggml_tensor * b,
                                                           int s0, int s1, int s2,
                                                           int p0, int p1, int p2,
                                                           int d0, int d1, int d2,
                                                           int c, int n, int g) {
    return ggml_conv_3d_direct(ctx, a, b, s0, s1, s2, p0, p1, p2, d0, d1, d2, c, n, g);
}

#define GGML_UNARY_OP_RSQRT GGML_UNARY_OP_STEP
#define GGML_CONCAT_LOWERING_CUDA_CONTIGUOUS_4D 0
static inline void ggml_concat_set_lowering(struct ggml_tensor *, int) {}
static inline void ggml_conv_2d_direct_set_metal_implicit(struct ggml_context *, struct ggml_tensor *) {}
static inline void ggml_conv_2d_direct_set_cudnn(struct ggml_tensor *) {}
#define ggml_conv_2d_direct_set_cudnn_bias(...) ((void)0)
#define ggml_conv_3d_direct_set_cudnn(...) ((void)0)
static inline void ggml_norm_set_cuda_f16(struct ggml_tensor *) {}
#define ggml_group_norm_set_cuda_affine_f16(...) ((void)0)
static inline struct ggml_tensor * ggml_rope_interleaved_pairs(struct ggml_context *,
                                                               struct ggml_tensor * even,
                                                               struct ggml_tensor *,
                                                               struct ggml_tensor *,
                                                               struct ggml_tensor *) {
    return even;
}

#ifdef __cplusplus
}
#endif

#endif /* AVF_GGML_COMPAT_H */
