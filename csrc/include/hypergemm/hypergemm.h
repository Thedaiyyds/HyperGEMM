#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>

#include "hypergemm/types.h"

namespace hypergemm {

// Cached device properties (thread-safe, per device).
DeviceProps get_device_props(int device = -1);

// Return last error detail string (thread-local).
const std::string& last_error_message();
void set_last_error(const std::string& msg);

// Workspace byte queries (pure C++, zero allocation).
size_t grouped_gemm_workspace_bytes(int64_t E, int64_t M_cap, int64_t N, int64_t K);
size_t moe_workspace_bytes(int64_t T, int64_t E_local, int64_t top_k, int64_t H, int64_t I,
                           bool need_fp32_scratch, bool prequant_input);

// TMA descriptor helpers (FP8 E4M3FN row-major in K).
Status make_tma_desc_2d_fp8(CUtensorMap* out, const void* ptr, int64_t rows, int64_t cols,
                            uint32_t box_rows, uint32_t box_cols, CUtensorMapSwizzle swizzle);
Status make_tma_desc_3d_fp8(CUtensorMap* out, const void* ptr, int64_t d2, int64_t d1, int64_t d0,
                            uint32_t box_d2, uint32_t box_d1, uint32_t box_d0,
                            CUtensorMapSwizzle swizzle);

// M1: Dense FP8 block-scale (1x128 / 128x128) NT GEMM: D = A @ B^T.
Status fp8_gemm_nt(const void* a, const void* b, const float* a_scale, int64_t as_stride_m,
                   int64_t as_stride_k, bool a_scale_mn_major, const float* b_scale,
                   BScaleLayout b_layout, void* out, DType out_dtype, int64_t M, int64_t N,
                   int64_t K, cudaStream_t stream, int variant_override = -1);

// M2/M3: Ragged contiguous & masked grouped FP8 NT GEMM.
Status fp8_grouped_gemm_nt_contiguous(const void* a, const void* b, const float* a_scale,
                                      int64_t as_stride_m, int64_t as_stride_k,
                                      bool a_scale_mn_major, const float* b_scale,
                                      BScaleLayout b_layout, const int32_t* m_offsets, int64_t E,
                                      int64_t M_cap, int64_t N, int64_t K, void* out,
                                      DType out_dtype, void* workspace, size_t workspace_bytes,
                                      TilePolicy policy, cudaStream_t stream);

Status fp8_grouped_gemm_nt_masked(const void* a, const void* b, const float* a_scale,
                                  int64_t as_stride_e, int64_t as_stride_m, int64_t as_stride_k,
                                  bool a_scale_mn_major, const float* b_scale,
                                  BScaleLayout b_layout, const int32_t* masked_m, int64_t E,
                                  int64_t max_M, int64_t N, int64_t K, void* out, DType out_dtype,
                                  cudaStream_t stream);

// M4: End-to-end Fused MoE.
struct FusedMoEParams {
  const void* hidden_states = nullptr;  // BF16 or E4M3FN [T, H]
  bool input_is_fp8 = false;
  const float* a1_scale = nullptr;      // non-null iff input_is_fp8
  int64_t a1s_stride_m = 0;
  int64_t a1s_stride_k = 0;
  bool a1s_mn_major = false;
  const void* w1 = nullptr;             // E4M3FN [E_local, 2I, H]
  const void* w2 = nullptr;             // E4M3FN [E_local, H, I]
  const float* w1_scale = nullptr;      // FP32
  const float* w2_scale = nullptr;      // FP32
  BScaleLayout w_scale_layout = BScaleLayout::NK;
  W1Order w1_order = W1Order::GateUp;
  const int32_t* topk_ids = nullptr;    // [T, top_k]
  const float* topk_weights = nullptr;  // [T, top_k]
  int64_t T = 0;
  int64_t E_local = 0;
  int64_t top_k = 0;
  int64_t H = 0;
  int64_t I = 0;
  int64_t local_expert_offset = 0;
  float a_scale_eps = 1e-12f;
  bool apply_router_weight_on_input = false;
  bool do_finalize = true;
  bool deterministic = true;
  ReductionMode reduction_mode = ReductionMode::Auto;
  TilePolicy tile_policy = TilePolicy::Auto;
  void* out = nullptr;                  // BF16 [T, H] if do_finalize else [M_cap, H]
  int32_t* out_token_map = nullptr;     // [M_cap] if !do_finalize
  int32_t* out_m_offsets = nullptr;     // [E_local+1] if !do_finalize
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
};

Status fused_moe_fp8(const FusedMoEParams& p, cudaStream_t stream);

#ifdef HYPERGEMM_BUILD_TESTS
// Test-only deterministic legacy QMMA.16832.F32 reference kernel (FP32 output).
Status fp8_gemm_nt_legacy_ref(const void* a, const void* b, const float* a_scale,
                              int64_t as_stride_m, int64_t as_stride_k, const float* b_scale,
                              BScaleLayout b_layout, float* out, int64_t M, int64_t N, int64_t K,
                              cudaStream_t stream);
#endif

}  // namespace hypergemm
