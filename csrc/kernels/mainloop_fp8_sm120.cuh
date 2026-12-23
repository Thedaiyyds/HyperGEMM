#pragma once
#include <cuda_bf16.h>
#include <cstdint>

#include "hypergemm/types.h"
#include "kernels/ptx_sm120.cuh"
#include "kernels/swizzle_sm120.cuh"

namespace hypergemm::kernels {

// Shared SM120 warp-specialized mainloop & consumer traits for exact FP32-scale Block FP8 (1x128/128x128).
// CTA layout: 384 threads = 8 math warps (0..7, 232 regs) + 4 producer warps (8..11, 40 regs).
// Total regs/SM: 256*232 + 128*40 = 64,512 <= 65,536.
template <int BM_, int BN_, int BK_, int STAGES_, int M_WARPS_, int N_WARPS_>
struct Fp8TileConfig {
  static constexpr int BM = BM_;
  static constexpr int BN = BN_;
  static constexpr int BK = BK_;
  static constexpr int STAGES = STAGES_;
  static constexpr int M_WARPS = M_WARPS_;
  static constexpr int N_WARPS = N_WARPS_;
  static constexpr int NUM_MATH_WARPS = 8;
  static constexpr int NUM_PROD_WARPS = 4;
  static constexpr int THREADS = (NUM_MATH_WARPS + NUM_PROD_WARPS) * 32;  // 384

  static_assert(M_WARPS * N_WARPS == NUM_MATH_WARPS, "Must use 8 math warps");
  static_assert(BM % (M_WARPS * 16) == 0, "BM must divide M_WARPS*16");
  static_assert(BN % (N_WARPS * 16) == 0, "BN must divide N_WARPS*16 (for ldmatrix.x4 on B)");
  static_assert(BK == 128 || BK == 64, "BK must be 64 or 128");
  static_assert(BN <= 128 && (128 % BN == 0), "BN must stay inside one 128-col B-scale block");

  static constexpr int WARP_M = BM / M_WARPS;
  static constexpr int WARP_N = BN / N_WARPS;
  static constexpr int MA = WARP_M / 16;      // MMA m16 atoms per warp
  static constexpr int NA = WARP_N / 8;       // MMA n8 atoms per warp
  static constexpr int K_STEPS = BK / 32;     // MMA k32 steps per SMEM stage
  static constexpr int STAGES_PER_SF = 128 / BK;  // 1 for BK=128, 2 for BK=64

  static constexpr uint32_t kStageABytes = BM * BK;
  static constexpr uint32_t kStageBBytes = BN * BK;
  static constexpr uint32_t kStageBytes = kStageABytes + kStageBBytes;
  // Dynamic SMEM layout (1024-B aligned base guaranteed by CUDA):
  //   [sA: STAGES * BM * BK] [sB: STAGES * BN * BK] [full_bar: STAGES * 8B] [empty_bar: STAGES * 8B]
  static constexpr size_t kOffsetA = 0;
  static constexpr size_t kOffsetB = STAGES * kStageABytes;
  static constexpr size_t kOffsetBars = (kOffsetB + STAGES * kStageBBytes + 127) & ~size_t(127);
  static constexpr size_t kSmemBytes = kOffsetBars + STAGES * 2 * sizeof(uint64_t);
  // Reserve 1024 B for driver/compiler static SMEM overhead (__align__(1024)).
  static_assert(kSmemBytes <= 100352, "SMEM exceeds SM120 dynamic limit (101376 - 1024)");

  static constexpr CUtensorMapSwizzle kTmaSwizzle =
      (BK == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
};

struct StageState {
  int stage = 0;
  uint32_t phase = 0;

  template <int STAGES>
  __device__ __forceinline__ void advance() {
    if (++stage == STAGES) {
      stage = 0;
      phase ^= 1u;
    }
  }
};

// Consumer helper: execute one full K-loop [0, K) for tile starting at (row_base, n_base)
// into FP32 `fin[MA][NA][4]` using QMMA.SF(0x7F) + exact FP32 promotion every K=128.
// Caller advances `cons` stage/phase monotonically across all persistent tiles.
template <typename Cfg, uint32_t kStageAStride = Cfg::kStageABytes,
          uint32_t kStageBStride = Cfg::kStageBBytes>
__device__ __forceinline__ void consume_k_loop(
    float (&fin)[Cfg::MA][Cfg::NA][4], uint32_t smem_a_base, uint32_t smem_b_base,
    uint64_t* full_bar, uint64_t* empty_bar, StageState& cons,
    const float* __restrict__ SA, int64_t as_sm, int64_t as_sk, int64_t row_base, int64_t row_end,
    const float* __restrict__ SB_nb, int64_t bs_sk, int K, int warp_m, int warp_n, int lane) {
  constexpr int MA = Cfg::MA;
  constexpr int NA = Cfg::NA;
  constexpr int BK = Cfg::BK;
  constexpr int KS = Cfg::K_STEPS;
  constexpr int STAGES = Cfg::STAGES;

  const int gid = lane >> 2;
  const int ld_mat = lane >> 3;
  const int ld_row = lane & 7;
  const int a_r_local = ld_row + ((ld_mat & 1) ? 8 : 0);
  const int a_c_local = (ld_mat & 2) ? 16 : 0;
  const int b_r_local = ld_row + ((ld_mat & 2) ? 8 : 0);
  const int b_c_local = (ld_mat & 1) ? 16 : 0;
  const int wm_off = warp_m * Cfg::WARP_M;
  const int wn_off = warp_n * Cfg::WARP_N;

  // Precompute swizzled base offsets for ks=0 only (6 regs for 128x128 vs 24 regs!).
  // Since k0 = ks * 32 = (ks << 5) is XOR-invariant with row swizzle bits, ks offset is base ^ (ks << 5).
  uint32_t a_off0[MA];
  uint32_t b_off0[NA / 2];
#pragma unroll
  for (int m = 0; m < MA; ++m) {
    a_off0[m] = swz::fp8_offset<BK>(wm_off + m * 16 + a_r_local, a_c_local);
  }
#pragma unroll
  for (int np = 0; np < NA / 2; ++np) {
    b_off0[np] = swz::fp8_offset<BK>(wn_off + np * 16 + b_r_local, b_c_local);
  }

  // Zero final accumulators
#pragma unroll
  for (int m = 0; m < MA; ++m)
#pragma unroll
    for (int n = 0; n < NA; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) fin[m][n][i] = 0.f;

  // Precompute per-thread A-scale base pointers (2 rows per MA atom: gid, gid+8)
  const float* sa_ptr0[MA];
  const float* sa_ptr1[MA];
  const int64_t last_r = (row_end > row_base) ? (row_end - 1) : row_base;
#pragma unroll
  for (int m = 0; m < MA; ++m) {
    int64_t r0 = row_base + wm_off + m * 16 + gid;
    int64_t r1 = r0 + 8;
    sa_ptr0[m] = SA + ((r0 <= last_r) ? r0 : last_r) * as_sm;
    sa_ptr1[m] = SA + ((r1 <= last_r) ? r1 : last_r) * as_sm;
  }

  float tmp[MA][NA][4];
  const int kb_cnt = K / 128;

  // Cross-stage register double buffers (persisted across K=128 blocks to overlap ldmatrix(0) with FP32 promotion)
  uint32_t ra[2][MA][4];
  uint32_t rb[2][NA][2];

  auto prefetch_stage_k0 = [&](int st, uint32_t ph) __attribute__((always_inline)) {
    ptx::mbarrier_wait_parity(&full_bar[st], ph);
    uint32_t sa_base = smem_a_base + static_cast<uint32_t>(st) * kStageAStride;
    uint32_t sb_base = smem_b_base + static_cast<uint32_t>(st) * kStageBStride;
#pragma unroll
    for (int m = 0; m < MA; ++m)
      ptx::ldmatrix_x4(ra[0][m][0], ra[0][m][1], ra[0][m][2], ra[0][m][3], sa_base + a_off0[m]);
#pragma unroll
    for (int np = 0; np < NA / 2; ++np)
      ptx::ldmatrix_x4(rb[0][np * 2][0], rb[0][np * 2][1], rb[0][np * 2 + 1][0],
                       rb[0][np * 2 + 1][1], sb_base + b_off0[np]);
  };

  // Prefetch kb=0 FP32 scales and stage 0 ks=0 in parallel
  float sb_cur = __ldg(SB_nb);
  float s0_cur[MA], s1_cur[MA];
#pragma unroll
  for (int m = 0; m < MA; ++m) {
    s0_cur[m] = __ldg(sa_ptr0[m]);
    s1_cur[m] = __ldg(sa_ptr1[m]);
  }
  prefetch_stage_k0(cons.stage, cons.phase);

  for (int kb = 0; kb < kb_cnt; ++kb) {
    // Combine current K=128 scales and issue prefetch for kb+1 (hides 16 KiB KM stride latency across 4*MA*NA MMAs)
    float s0[MA], s1[MA];
#pragma unroll
    for (int m = 0; m < MA; ++m) {
      s0[m] = s0_cur[m] * sb_cur;
      s1[m] = s1_cur[m] * sb_cur;
    }
    if (kb + 1 < kb_cnt) {
      SB_nb += bs_sk;
      sb_cur = __ldg(SB_nb);
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        sa_ptr0[m] += as_sk;
        sa_ptr1[m] += as_sk;
        s0_cur[m] = __ldg(sa_ptr0[m]);
        s1_cur[m] = __ldg(sa_ptr1[m]);
      }
    }

#pragma unroll
    for (int sub = 0; sub < Cfg::STAGES_PER_SF; ++sub) {
      int st = cons.stage;
      uint32_t sa_base = smem_a_base + static_cast<uint32_t>(st) * kStageAStride;
      uint32_t sb_base = smem_b_base + static_cast<uint32_t>(st) * kStageBStride;

#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;
        if (ks + 1 < KS) {
          uint32_t kxor = static_cast<uint32_t>((ks + 1) << 5);
#pragma unroll
          for (int m = 0; m < MA; ++m)
            ptx::ldmatrix_x4(ra[nxt][m][0], ra[nxt][m][1], ra[nxt][m][2], ra[nxt][m][3],
                             sa_base + (a_off0[m] ^ kxor));
#pragma unroll
          for (int np = 0; np < NA / 2; ++np)
            ptx::ldmatrix_x4(rb[nxt][np * 2][0], rb[nxt][np * 2][1], rb[nxt][np * 2 + 1][0],
                             rb[nxt][np * 2 + 1][1], sb_base + (b_off0[np] ^ kxor));
        } else {
          // Last ldmatrix.sync.aligned on stage `st` completed -> fence generic->async proxy & release.
          ptx::fence_view_async_shared();
          __syncwarp();
          if (lane == 0) ptx::mbarrier_arrive(&empty_bar[st]);
        }

        const bool is_first_k = (sub == 0 && ks == 0);
#pragma unroll
        for (int m = 0; m < MA; ++m) {
#pragma unroll
          for (int n = 0; n < NA; ++n) {
            if (is_first_k) {
              ptx::mma_e4m3_sf_unity_zero_c(tmp[m][n], ra[cur][m], rb[cur][n][0], rb[cur][n][1]);
            } else {
              ptx::mma_e4m3_sf_unity(tmp[m][n], ra[cur][m], rb[cur][n][0], rb[cur][n][1],
                                     tmp[m][n]);
            }
          }
        }
      }
      cons.template advance<STAGES>();
      if (sub + 1 < Cfg::STAGES_PER_SF) {
        prefetch_stage_k0(cons.stage, cons.phase);
      }
    }

    // Overlap next K=128 block's mbarrier_wait + ldmatrix(0) with FP32 promotion FFMAs
    if (kb + 1 < kb_cnt) {
      prefetch_stage_k0(cons.stage, cons.phase);
    }

    // Exact FP32 block-scale promotion once per K=128 block
#pragma unroll
    for (int m = 0; m < MA; ++m) {
      float sc0 = s0[m];
      float sc1 = s1[m];
#pragma unroll
      for (int n = 0; n < NA; ++n) {
        fin[m][n][0] = fmaf(tmp[m][n][0], sc0, fin[m][n][0]);
        fin[m][n][1] = fmaf(tmp[m][n][1], sc0, fin[m][n][1]);
        fin[m][n][2] = fmaf(tmp[m][n][2], sc1, fin[m][n][2]);
        fin[m][n][3] = fmaf(tmp[m][n][3], sc1, fin[m][n][3]);
      }
    }
  }
}

// Direct register-to-global epilogue (predicated strictly on r < row_end).
template <typename Cfg, typename OutT>
__device__ __forceinline__ void store_epilogue_direct(const float (&fin)[Cfg::MA][Cfg::NA][4],
                                                      OutT* __restrict__ D, int64_t row_base,
                                                      int64_t row_end, int64_t n_base, int64_t N,
                                                      int warp_m, int warp_n, int lane) {
  const int gid = lane >> 2;
  const int tid = lane & 3;
  const int wm_off = warp_m * Cfg::WARP_M;
  const int wn_off = warp_n * Cfg::WARP_N;
#pragma unroll
  for (int m = 0; m < Cfg::MA; ++m) {
    int64_t r0 = row_base + wm_off + m * 16 + gid;
    int64_t r1 = r0 + 8;
    bool v0 = (r0 < row_end);
    bool v1 = (r1 < row_end);
#pragma unroll
    for (int n = 0; n < Cfg::NA; ++n) {
      int64_t c0 = n_base + wn_off + n * 8 + tid * 2;
      if constexpr (std::is_same_v<OutT, __nv_bfloat16>) {
        if (v0) {
          *reinterpret_cast<__nv_bfloat162*>(D + r0 * N + c0) =
              __floats2bfloat162_rn(fin[m][n][0], fin[m][n][1]);
        }
        if (v1) {
          *reinterpret_cast<__nv_bfloat162*>(D + r1 * N + c0) =
              __floats2bfloat162_rn(fin[m][n][2], fin[m][n][3]);
        }
      } else {
        if (v0) {
          *reinterpret_cast<float2*>(D + r0 * N + c0) = make_float2(fin[m][n][0], fin[m][n][1]);
        }
        if (v1) {
          *reinterpret_cast<float2*>(D + r1 * N + c0) = make_float2(fin[m][n][2], fin[m][n][3]);
        }
      }
    }
  }
}

}  // namespace hypergemm::kernels
