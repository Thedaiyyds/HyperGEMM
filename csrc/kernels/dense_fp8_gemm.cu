#include "hypergemm/hypergemm.h"
#include "kernels/mainloop_fp8_sm120.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cuda_bf16.h>
#include <type_traits>

namespace hypergemm {
namespace {

using namespace kernels;

template <typename Cfg, typename OutT>
__global__ void __launch_bounds__(Cfg::THREADS, 1)
dense_fp8_gemm_kernel(const __grid_constant__ CUtensorMap desc_a,
                      const __grid_constant__ CUtensorMap desc_b,
                      const float* __restrict__ SA, int64_t as_sm, int64_t as_sk,
                      const float* __restrict__ SB, int64_t bs_sn, int64_t bs_sk,
                      OutT* __restrict__ D, int64_t M, int64_t N, int64_t K, int group_m) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem_a = smem_raw + Cfg::kOffsetA;
  uint8_t* smem_b = smem_raw + Cfg::kOffsetB;
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(smem_raw + Cfg::kOffsetBars);
  uint64_t* empty_bar = full_bar + Cfg::STAGES;

  const int warp_idx = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (warp_idx == 0 && ptx::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < Cfg::STAGES; ++s) {
      ptx::mbarrier_init(&full_bar[s], 1);
      ptx::mbarrier_init(&empty_bar[s], Cfg::NUM_MATH_WARPS);
    }
    ptx::fence_barrier_init();
  }
  __syncthreads();

  if (warp_idx >= Cfg::NUM_MATH_WARPS) {
    // Producer warpgroup (4 warps, 40 regs/thread)
    ptx::wg_reg_dealloc<40>();
    if (warp_idx == Cfg::NUM_MATH_WARPS && ptx::elect_one_sync()) {
      const int num_m_tiles = static_cast<int>((M + Cfg::BM - 1) / Cfg::BM);
      const int num_n_tiles = static_cast<int>((N + Cfg::BN - 1) / Cfg::BN);
      const int total_tiles = num_m_tiles * num_n_tiles;
      const int k_tiles = static_cast<int>(K / Cfg::BK);
      StageState prod{0, 1};  // empty_bar initial phase is 0 -> parity 1 succeeds immediately
      for (int tidx = static_cast<int>(blockIdx.x); tidx < total_tiles;
           tidx += static_cast<int>(gridDim.x)) {
        int mt, nt;
        swz::swizzle_mn(tidx, num_m_tiles, num_n_tiles, group_m, mt, nt);
        int32_t m0 = mt * Cfg::BM;
        int32_t n0 = nt * Cfg::BN;
        for (int kt = 0; kt < k_tiles; ++kt) {
          int st = prod.stage;
          ptx::mbarrier_wait_parity(&empty_bar[st], prod.phase);
          int32_t k0 = kt * Cfg::BK;
          ptx::mbarrier_arrive_expect_tx(&full_bar[st], Cfg::kStageBytes);
          ptx::tma_load_2d(smem_a + st * Cfg::kStageABytes, &desc_a, k0, m0, &full_bar[st],
                           ptx::kCacheNormal);
          ptx::tma_load_2d(smem_b + st * Cfg::kStageBBytes, &desc_b, k0, n0, &full_bar[st],
                           ptx::kCacheNormal);
          prod.advance<Cfg::STAGES>();
        }
      }
    }
  } else {
    // Consumer math warpgroups (8 warps, 232 regs/thread)
    ptx::wg_reg_alloc<232>();
    const int num_m_tiles = static_cast<int>((M + Cfg::BM - 1) / Cfg::BM);
    const int num_n_tiles = static_cast<int>((N + Cfg::BN - 1) / Cfg::BN);
    const int total_tiles = num_m_tiles * num_n_tiles;
    const int warp_m = warp_idx / Cfg::N_WARPS;
    const int warp_n = warp_idx % Cfg::N_WARPS;
    const uint32_t smem_a_base = ptx::smem_u32(smem_a);
    const uint32_t smem_b_base = ptx::smem_u32(smem_b);
    StageState cons{0, 0};

    float fin[Cfg::MA][Cfg::NA][4];
    for (int tidx = static_cast<int>(blockIdx.x); tidx < total_tiles;
         tidx += static_cast<int>(gridDim.x)) {
      int mt, nt;
      swz::swizzle_mn(tidx, num_m_tiles, num_n_tiles, group_m, mt, nt);
      int64_t row_base = static_cast<int64_t>(mt) * Cfg::BM;
      int64_t n_base = static_cast<int64_t>(nt) * Cfg::BN;
      int64_t nb = n_base / 128;

      consume_k_loop<Cfg>(fin, smem_a_base, smem_b_base, full_bar, empty_bar, cons, SA, as_sm,
                          as_sk, row_base, M, SB + nb * bs_sn, bs_sk, static_cast<int>(K), warp_m,
                          warp_n, lane);
      store_epilogue_direct<Cfg, OutT>(fin, D, row_base, M, n_base, N, warp_m, warp_n, lane);
    }
  }
}

template <typename Cfg, typename OutT>
Status launch_dense(const void* a, const void* b, const float* a_scale, int64_t as_sm,
                    int64_t as_sk, const float* b_scale, int64_t bs_sn, int64_t bs_sk, void* out,
                    int64_t M, int64_t N, int64_t K, const DeviceProps& props,
                    cudaStream_t stream) {
  CUtensorMap desc_a, desc_b;
  Status s = make_tma_desc_2d_fp8(&desc_a, a, M, K, Cfg::BM, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  s = make_tma_desc_2d_fp8(&desc_b, b, N, K, Cfg::BN, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;

  if constexpr (Cfg::kSmemBytes > 49152) {
    static std::array<std::atomic<bool>, 64> attr_set{};
    bool cacheable = (props.device_id >= 0 && props.device_id < 64);
    if (!cacheable || !attr_set[props.device_id].load(std::memory_order_acquire)) {
      cudaError_t ce = cudaFuncSetAttribute(dense_fp8_gemm_kernel<Cfg, OutT>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(Cfg::kSmemBytes));
      if (ce != cudaSuccess) {
        set_last_error(cudaGetErrorString(ce));
        return Status::CudaError;
      }
      if (cacheable) attr_set[props.device_id].store(true, std::memory_order_release);
    }
  }

  int num_m = static_cast<int>((M + Cfg::BM - 1) / Cfg::BM);
  int num_n = static_cast<int>((N + Cfg::BN - 1) / Cfg::BN);
  int total = num_m * num_n;
  int grid = std::min(props.sm_count, total);
  int group_m = swz::choose_group_m(num_m, num_n, Cfg::BM, Cfg::BN, static_cast<int>(K),
                                    props.sm_count, props.l2_bytes);

  dense_fp8_gemm_kernel<Cfg, OutT><<<grid, Cfg::THREADS, Cfg::kSmemBytes, stream>>>(
      desc_a, desc_b, a_scale, as_sm, as_sk, b_scale, bs_sn, bs_sk, static_cast<OutT*>(out), M, N,
      K, group_m);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

using CfgV0 = Fp8TileConfig<128, 128, 128, 3, 4, 2>;  // 98.4 KiB
using CfgV1 = Fp8TileConfig<128, 128, 64, 6, 4, 2>;   // 98.4 KiB (2 stages per K=128)
using CfgV2 = Fp8TileConfig<128, 64, 128, 4, 4, 2>;   // 98.4 KiB
using CfgV3 = Fp8TileConfig<64, 128, 128, 4, 4, 2>;   // 98.4 KiB
using CfgV4 = Fp8TileConfig<32, 128, 128, 4, 2, 4>;   // 82.0 KiB
using CfgV5 = Fp8TileConfig<16, 128, 128, 5, 1, 8>;   // 92.2 KiB

int select_dense_variant(int64_t M, int64_t N, int64_t /*K*/, int sm_count) {
  if (M <= 16) return 5;
  if (M <= 32) return 4;
  if (M <= 64) return 3;
  // If 128x128 doesn't saturate all SMs, consider 64x128 or 128x64
  int64_t tiles_128 = ((M + 127) / 128) * ((N + 127) / 128);
  if (tiles_128 < sm_count && M < N) return 3;
  if (tiles_128 < sm_count && N <= M) return 2;
  return 0;  // V0 128x128x128 s=3 default (refined after M1 ablation)
}

template <typename OutT>
Status dispatch_dense_typed(int variant, const void* a, const void* b, const float* a_scale,
                            int64_t as_sm, int64_t as_sk, const float* b_scale, int64_t bs_sn,
                            int64_t bs_sk, void* out, int64_t M, int64_t N, int64_t K,
                            const DeviceProps& props, cudaStream_t stream) {
  switch (variant) {
    case 0: return launch_dense<CfgV0, OutT>(a, b, a_scale, as_sm, as_sk, b_scale, bs_sn, bs_sk, out, M, N, K, props, stream);
    case 1: return launch_dense<CfgV1, OutT>(a, b, a_scale, as_sm, as_sk, b_scale, bs_sn, bs_sk, out, M, N, K, props, stream);
    case 2: return launch_dense<CfgV2, OutT>(a, b, a_scale, as_sm, as_sk, b_scale, bs_sn, bs_sk, out, M, N, K, props, stream);
    case 3: return launch_dense<CfgV3, OutT>(a, b, a_scale, as_sm, as_sk, b_scale, bs_sn, bs_sk, out, M, N, K, props, stream);
    case 4: return launch_dense<CfgV4, OutT>(a, b, a_scale, as_sm, as_sk, b_scale, bs_sn, bs_sk, out, M, N, K, props, stream);
    case 5: return launch_dense<CfgV5, OutT>(a, b, a_scale, as_sm, as_sk, b_scale, bs_sn, bs_sk, out, M, N, K, props, stream);
    default:
      set_last_error("Invalid dense variant_override (expected -1 or 0..5)");
      return Status::InvalidArgument;
  }
}

}  // namespace

Status fp8_gemm_nt(const void* a, const void* b, const float* a_scale, int64_t as_stride_m,
                   int64_t as_stride_k, bool /*a_scale_mn_major*/, const float* b_scale,
                   BScaleLayout b_layout, void* out, DType out_dtype, int64_t M, int64_t N,
                   int64_t K, cudaStream_t stream, int variant_override) {
  if (M < 0 || N <= 0 || K <= 0 || (N % 128) != 0 || (K % 128) != 0) {
    set_last_error("fp8_gemm_nt: require M>=0, N>0, K>0, N%128==0, K%128==0");
    return Status::InvalidAlignment;
  }
  if (out_dtype != DType::BF16 && out_dtype != DType::FP32) {
    set_last_error("fp8_gemm_nt: unsupported out_dtype");
    return Status::InvalidArgument;
  }
  if (variant_override < -1) {
    set_last_error("Invalid dense variant_override (expected -1 or 0..5)");
    return Status::InvalidArgument;
  }
  if (M == 0) return Status::Ok;
  auto props = get_device_props(-1);
  if (props.cc_major != 12) {
    set_last_error("fp8_gemm_nt: requires SM12x (CC 12.x)");
    return Status::UnsupportedArch;
  }
  int64_t bs_sn = (b_layout == BScaleLayout::NK) ? (K / 128) : 1;
  int64_t bs_sk = (b_layout == BScaleLayout::NK) ? 1 : (N / 128);
  int variant = (variant_override >= 0) ? variant_override
                                        : select_dense_variant(M, N, K, props.sm_count);
  if (out_dtype == DType::BF16) {
    return dispatch_dense_typed<__nv_bfloat16>(variant, a, b, a_scale, as_stride_m, as_stride_k,
                                               b_scale, bs_sn, bs_sk, out, M, N, K, props, stream);
  }
  return dispatch_dense_typed<float>(variant, a, b, a_scale, as_stride_m, as_stride_k, b_scale,
                                     bs_sn, bs_sk, out, M, N, K, props, stream);
}

}  // namespace hypergemm
