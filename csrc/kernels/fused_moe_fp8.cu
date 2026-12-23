#include "hypergemm/hypergemm.h"
#include "kernels/mainloop_fp8_sm120.cuh"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace hypergemm {
namespace {

using namespace kernels;

inline size_t align_up(size_t x, size_t a = 256) { return (x + a - 1) / a * a; }

template <typename KernelT, int Tag>
Status ensure_optin_smem_moe(KernelT kernel, size_t smem_bytes, int dev) {
  if (smem_bytes <= 49152) return Status::Ok;
  static std::array<std::atomic<bool>, 64> set_flag{};
  bool cacheable = (dev >= 0 && dev < 64);
  if (!cacheable || !set_flag[dev].load(std::memory_order_acquire)) {
    cudaError_t ce = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          static_cast<int>(smem_bytes));
    if (ce != cudaSuccess) {
      set_last_error(cudaGetErrorString(ce));
      return Status::CudaError;
    }
    if (cacheable) set_flag[dev].store(true, std::memory_order_release);
  }
  return Status::Ok;
}

// Safe 1x128 FP8 scaling helpers: avoid 0.0f * (448.0f / 0.0f) = NaN when a_scale_eps == 0
// on all-zero blocks, and avoid +inf reciprocal overflow when 0 < denom < 2e-36f (subnormals).
__device__ __forceinline__ float safe_fp8_inv_scale(float denom) {
  return (denom >= 2.0e-36f) ? (448.0f / denom) : 0.0f;
}

__device__ __forceinline__ float safe_fp8_scale_elem(float v, float denom, float inv_s) {
  float s = (inv_s > 0.0f) ? (v * inv_s) : ((denom > 0.0f) ? ((v / denom) * 448.0f) : 0.0f);
  return fminf(fmaxf(s, -448.0f), 448.0f);
}

// ============================================================================
// Stage 0: 1x128 dynamic FP8 quant + GPU-side routing & optional zeroing
// ============================================================================

// One warp (32 lanes) per (t, hb) 128-element block (4 BF16 elems/lane).
__global__ void quant_1x128_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                        uint8_t* __restrict__ q_out, float* __restrict__ sf_out,
                                        const float* __restrict__ topk_w, int64_t T, int64_t H,
                                        float eps, bool apply_w_on_input) {
  const int64_t hb_cnt = H / 128;
  const int64_t total_blocks = T * hb_cnt;
  const int64_t warp_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp_global >= total_blocks) return;

  const int64_t t = warp_global / hb_cnt;
  const int64_t hb = warp_global % hb_cnt;
  const int64_t c0 = hb * 128 + lane * 4;

  const __nv_bfloat16* xp = x + t * H + c0;
  __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(xp);
  __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(xp + 2);
  float2 f0 = __bfloat1622float2(b0);
  float2 f1 = __bfloat1622float2(b1);

  if (apply_w_on_input) {
    float rw = __ldg(&topk_w[t]);
    f0.x *= rw;
    f0.y *= rw;
    f1.x *= rw;
    f1.y *= rw;
  }

  float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }

  const float denom = fmaxf(amax, eps * 448.0f);
  const float inv_s = safe_fp8_inv_scale(denom);
  if (lane == 0) {
    sf_out[t * hb_cnt + hb] = denom / 448.0f;
  }

  f0.x = safe_fp8_scale_elem(f0.x, denom, inv_s);
  f0.y = safe_fp8_scale_elem(f0.y, denom, inv_s);
  f1.x = safe_fp8_scale_elem(f1.x, denom, inv_s);
  f1.y = safe_fp8_scale_elem(f1.y, denom, inv_s);

  uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
  uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
  uint32_t packed = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  *reinterpret_cast<uint32_t*>(q_out + t * H + c0) = packed;
}

// Fast single-CTA route kernel for small decode/chunked batches (M_cap <= 1024, E_local <= 1024).
__global__ void route_small_kernel(const int32_t* __restrict__ topk_ids,
                                   const float* __restrict__ topk_weights, int32_t M_cap,
                                   int32_t E_local, int32_t local_offset,
                                   int32_t* __restrict__ m_offsets, int32_t* __restrict__ token_map,
                                   float* __restrict__ token_weights,
                                   int32_t* __restrict__ inverse_map) {
  __shared__ int32_t s_cnt[1024];
  __shared__ int32_t s_cur[1024];
  const int tid = threadIdx.x;
  for (int e = tid; e < E_local; e += blockDim.x) {
    s_cnt[e] = 0;
  }
  __syncthreads();

  for (int s = tid; s < M_cap; s += blockDim.x) {
    int64_t e = static_cast<int64_t>(__ldg(&topk_ids[s])) - local_offset;
    if (e >= 0 && e < E_local) {
      atomicAdd(&s_cnt[e], 1);
    } else if (inverse_map) {
      inverse_map[s] = -1;
    }
  }
  __syncthreads();

  if (tid == 0) {
    int pref = 0;
    for (int e = 0; e < E_local; ++e) {
      m_offsets[e] = pref;
      s_cur[e] = pref;
      pref += s_cnt[e];
    }
    m_offsets[E_local] = pref;
  }
  __syncthreads();

  for (int s = tid; s < M_cap; s += blockDim.x) {
    int64_t e = static_cast<int64_t>(__ldg(&topk_ids[s])) - local_offset;
    if (e >= 0 && e < E_local) {
      int p = atomicAdd(&s_cur[e], 1);
      token_map[p] = s;
      if (token_weights) token_weights[p] = __ldg(&topk_weights[s]);
      if (inverse_map) inverse_map[s] = p;
    }
  }
}

// General multi-CTA route kernels (arbitrary M_cap, E_local).
__global__ void route_zero_cursors_kernel(int32_t* __restrict__ cursors, int32_t E_local) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e <= E_local) cursors[e] = 0;
}

__global__ void route_hist_kernel(const int32_t* __restrict__ topk_ids, int64_t M_cap,
                                  int32_t E_local, int32_t local_offset,
                                  int32_t* __restrict__ cursors,
                                  int32_t* __restrict__ inverse_map) {
  int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= M_cap) return;
  int64_t e = static_cast<int64_t>(__ldg(&topk_ids[s])) - local_offset;
  if (e >= 0 && e < E_local) {
    atomicAdd(&cursors[e], 1);
  } else if (inverse_map) {
    inverse_map[s] = -1;
  }
}

__global__ void route_prefix_kernel(int32_t* __restrict__ cursors, int32_t* __restrict__ m_offsets,
                                    int32_t E_local) {
  if (threadIdx.x == 0) {
    int pref = 0;
    for (int e = 0; e < E_local; ++e) {
      int c = cursors[e];
      m_offsets[e] = pref;
      cursors[e] = pref;
      pref += c;
    }
    m_offsets[E_local] = pref;
  }
}

__global__ void route_scatter_kernel(const int32_t* __restrict__ topk_ids,
                                     const float* __restrict__ topk_weights, int64_t M_cap,
                                     int32_t E_local, int32_t local_offset,
                                     int32_t* __restrict__ cursors,
                                     int32_t* __restrict__ token_map,
                                     float* __restrict__ token_weights,
                                     int32_t* __restrict__ inverse_map) {
  int64_t s = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s >= M_cap) return;
  int64_t e = static_cast<int64_t>(__ldg(&topk_ids[s])) - local_offset;
  if (e >= 0 && e < E_local) {
    int p = atomicAdd(&cursors[e], 1);
    token_map[p] = static_cast<int32_t>(s);
    if (token_weights) token_weights[p] = __ldg(&topk_weights[s]);
    if (inverse_map) inverse_map[s] = p;
  }
}

// Fused single-launch quant + route for small batches (M_cap <= 1024, E_local <= 1024).
// blockIdx.x == 0 executes route_small; blockIdx.x >= 1 executes quant_1x128_bf16 in parallel.
__global__ void quant_and_route_small_kernel(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ q_out, float* __restrict__ sf_out,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights, int64_t T,
    int64_t H, float eps, bool apply_w_on_input, int32_t M_cap, int32_t E_local,
    int32_t local_offset, int32_t* __restrict__ m_offsets, int32_t* __restrict__ token_map,
    float* __restrict__ token_weights, int32_t* __restrict__ inverse_map) {
  __shared__ int32_t s_cnt[1024];
  __shared__ int32_t s_cur[1024];
  const int tid = threadIdx.x;
  if (blockIdx.x == 0) {
    for (int e = tid; e < E_local; e += blockDim.x) s_cnt[e] = 0;
    __syncthreads();
    for (int s = tid; s < M_cap; s += blockDim.x) {
      int64_t e = static_cast<int64_t>(__ldg(&topk_ids[s])) - local_offset;
      if (e >= 0 && e < E_local) {
        atomicAdd(&s_cnt[e], 1);
      } else if (inverse_map) {
        inverse_map[s] = -1;
      }
    }
    __syncthreads();
    if (tid == 0) {
      int pref = 0;
      for (int e = 0; e < E_local; ++e) {
        m_offsets[e] = pref;
        s_cur[e] = pref;
        pref += s_cnt[e];
      }
      m_offsets[E_local] = pref;
    }
    __syncthreads();
    for (int s = tid; s < M_cap; s += blockDim.x) {
      int64_t e = static_cast<int64_t>(__ldg(&topk_ids[s])) - local_offset;
      if (e >= 0 && e < E_local) {
        int p = atomicAdd(&s_cur[e], 1);
        token_map[p] = s;
        if (token_weights) token_weights[p] = __ldg(&topk_weights[s]);
        if (inverse_map) inverse_map[s] = p;
      }
    }
    return;
  }

  const int64_t hb_cnt = H / 128;
  const int64_t total_blocks = T * hb_cnt;
  const int64_t warp_global = (static_cast<int64_t>(blockIdx.x - 1) * blockDim.x + tid) >> 5;
  const int lane = tid & 31;
  if (warp_global >= total_blocks) return;

  const int64_t t = warp_global / hb_cnt;
  const int64_t hb = warp_global % hb_cnt;
  const int64_t c0 = hb * 128 + lane * 4;
  const __nv_bfloat16* xp = x + t * H + c0;
  float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp));
  float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xp + 2));
  if (apply_w_on_input) {
    float rw = __ldg(&topk_weights[t]);
    f0.x *= rw; f0.y *= rw; f1.x *= rw; f1.y *= rw;
  }
  float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
  }
  const float denom = fmaxf(amax, eps * 448.0f);
  const float inv_s = safe_fp8_inv_scale(denom);
  if (lane == 0) sf_out[t * hb_cnt + hb] = denom / 448.0f;
  f0.x = safe_fp8_scale_elem(f0.x, denom, inv_s);
  f0.y = safe_fp8_scale_elem(f0.y, denom, inv_s);
  f1.x = safe_fp8_scale_elem(f1.x, denom, inv_s);
  f1.y = safe_fp8_scale_elem(f1.y, denom, inv_s);
  uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f0, __NV_SATFINITE, __NV_E4M3));
  uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(f1, __NV_SATFINITE, __NV_E4M3));
  *reinterpret_cast<uint32_t*>(q_out + t * H + c0) =
      static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
}

// ============================================================================
// Stage 1: Fused FC1 (gate + up) + SwiGLU + 1x128 FP8 quant (FC1-A & FC1-B)
// ============================================================================

__device__ __forceinline__ uint2 pack_fp8x8(uint16_t v, int base_lane) {
  uint32_t v0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v), base_lane + 0);
  uint32_t v1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v), base_lane + 1);
  uint32_t v2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v), base_lane + 2);
  uint32_t v3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v), base_lane + 3);
  return make_uint2(v0 | (v1 << 16), v2 | (v3 << 16));
}

template <int NA>
__device__ __forceinline__ void store_q1_row_coalesced(uint8_t* __restrict__ q1_row_wn,
                                                       bool valid, const uint16_t (&p)[NA],
                                                       int lane, int tid) {
  const int base = lane & ~3;
  if constexpr (NA == 8) {
    // 64 contiguous FP8 bytes across 4 lanes -> 1 STG.128 per lane (zero sector amplification).
    uint2 w[8];
#pragma unroll
    for (int n = 0; n < 8; ++n) w[n] = pack_fp8x8(p[n], base);
    if (valid) {
      uint4 q;
      if (tid == 0) { q = make_uint4(w[0].x, w[0].y, w[1].x, w[1].y); }
      else if (tid == 1) { q = make_uint4(w[2].x, w[2].y, w[3].x, w[3].y); }
      else if (tid == 2) { q = make_uint4(w[4].x, w[4].y, w[5].x, w[5].y); }
      else { q = make_uint4(w[6].x, w[6].y, w[7].x, w[7].y); }
      *reinterpret_cast<uint4*>(q1_row_wn + tid * 16) = q;
    }
  } else if constexpr (NA == 4) {
    // 32 contiguous FP8 bytes across 4 lanes -> 1 STG.64 per lane (1 exact 32-B L2 sector).
    uint2 w0 = pack_fp8x8(p[0], base);
    uint2 w1 = pack_fp8x8(p[1], base);
    uint2 w2 = pack_fp8x8(p[2], base);
    uint2 w3 = pack_fp8x8(p[3], base);
    if (valid) {
      uint2 q = (tid == 0) ? w0 : (tid == 1) ? w1 : (tid == 2) ? w2 : w3;
      *reinterpret_cast<uint2*>(q1_row_wn + tid * 8) = q;
    }
  } else {
    if (valid) {
#pragma unroll
      for (int n = 0; n < NA; ++n) {
        *reinterpret_cast<uint16_t*>(q1_row_wn + n * 8 + tid * 2) = p[n];
      }
    }
  }
}

template <int BM_, int BN_OUT_, int BK_, int STAGES_, int M_WARPS_, int N_WARPS_>
struct Fc1TileConfig {
  static constexpr int BM = BM_;
  static constexpr int BN_OUT = BN_OUT_;  // 128 -> one 1x128 quant block stays inside CTA
  static constexpr int BK = BK_;          // 64 (s=4) or 128 (s=2)
  static constexpr int STAGES = STAGES_;
  static constexpr int M_WARPS = M_WARPS_;
  static constexpr int N_WARPS = N_WARPS_;
  static constexpr int NUM_MATH_WARPS = 8;
  static constexpr int THREADS = 384;

  static_assert(M_WARPS * N_WARPS == 8, "Must use 8 math warps");
  static_assert(BN_OUT == 128, "FC1-A requires BN_OUT == 128");
  static_assert(BK == 64 || BK == 128, "BK must be 64 or 128");

  static constexpr int WARP_M = BM / M_WARPS;
  static constexpr int WARP_N = BN_OUT / N_WARPS;
  static constexpr int MA = WARP_M / 16;
  static constexpr int NA = WARP_N / 8;
  static constexpr int K_STEPS = BK / 32;
  static constexpr int STAGES_PER_SF = 128 / BK;

  static constexpr uint32_t kStageABytes = BM * BK;
  static constexpr uint32_t kStageBBytes = BN_OUT * BK;
  static constexpr uint32_t kStageBytes = kStageABytes + 2 * kStageBBytes;

  static constexpr size_t kOffsetA = 0;
  static constexpr size_t kOffsetBg = (STAGES * kStageABytes + 1023) & ~size_t(1023);
  static constexpr size_t kOffsetBu = (kOffsetBg + STAGES * kStageBBytes + 1023) & ~size_t(1023);
  static constexpr size_t kOffsetBars = (kOffsetBu + STAGES * kStageBBytes + 127) & ~size_t(127);
  // Ping-pong s_amax[2][BM][N_WARPS] for single-barrier register-reduce quant
  static constexpr size_t kOffsetAmax = (kOffsetBars + STAGES * 2 * sizeof(uint64_t) + 127) & ~size_t(127);
  static constexpr size_t kAmaxBufElems = BM * N_WARPS;
  // Producer-only token row cache s_tok[BM] (avoids producer 40-reg pressure)
  static constexpr size_t kOffsetTok = (kOffsetAmax + 2 * kAmaxBufElems * sizeof(float) + 15) & ~size_t(15);
  static constexpr size_t kSmemBytes = kOffsetTok + BM * sizeof(int32_t);
  static_assert(kSmemBytes <= 100352, "FC1 SMEM exceeds SM120 dynamic limit (101376 - 1024)");

  static constexpr CUtensorMapSwizzle kTmaSwizzle =
      (BK == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
};

template <typename Cfg>
__global__ void __launch_bounds__(Cfg::THREADS, 1)
fc1_swiglu_quant_kernel(const __grid_constant__ CUtensorMap desc_w1,
                        const uint8_t* __restrict__ a1_q_ptr,
                        const float* __restrict__ SA, int64_t as_sm, int64_t as_sk,
                        const float* __restrict__ SW1, int64_t bs_se, int64_t bs_sn, int64_t bs_sk,
                        const int32_t* __restrict__ m_offsets,
                        const int32_t* __restrict__ token_map,
                        const float* __restrict__ token_weights, int E, int M_cap, int top_k,
                        int64_t H, int64_t I, bool up_gate_order, bool scale_rw_in_fc1, float eps,
                        uint8_t* __restrict__ q1, float* __restrict__ sf1, int sm_count,
                        int l2_bytes) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem_a = smem_raw + Cfg::kOffsetA;
  uint8_t* smem_bg = smem_raw + Cfg::kOffsetBg;
  uint8_t* smem_bu = smem_raw + Cfg::kOffsetBu;
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(smem_raw + Cfg::kOffsetBars);
  uint64_t* empty_bar = full_bar + Cfg::STAGES;
  float* s_amax = reinterpret_cast<float*>(smem_raw + Cfg::kOffsetAmax);
  int32_t* s_tok = reinterpret_cast<int32_t*>(smem_raw + Cfg::kOffsetTok);

  const int warp_idx = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (warp_idx == 0 && ptx::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < Cfg::STAGES; ++s) {
      ptx::mbarrier_init(&full_bar[s], 1u + 128u);
      ptx::mbarrier_init(&empty_bar[s], Cfg::NUM_MATH_WARPS * 32u);
    }
    ptx::fence_barrier_init();
  }
  __syncthreads();

  auto advance_to_tile = [&](int tidx, int num_n_tiles, int& cur_e, int& prefix, int& r_s, int& r_e,
                             int& e_mt, int& group_m, int& mt, int& nt) -> bool {
    while (cur_e < E) {
      if (e_mt < 0) {
        r_s = __ldg(&m_offsets[cur_e]);
        r_e = __ldg(&m_offsets[cur_e + 1]);
        if (r_s < 0) r_s = 0;
        if (r_e > M_cap) r_e = M_cap;
        int m_cnt = r_e - r_s;
        e_mt = (m_cnt > 0) ? ((m_cnt + Cfg::BM - 1) / Cfg::BM) : 0;
        group_m = 0;
      }
      int e_tiles = e_mt * num_n_tiles;
      if (tidx < prefix + e_tiles) {
        if (group_m == 0) {
          // Each FC1 output N-tile loads 2 * 128 * H bytes (gate + up).
          group_m = swz::choose_group_m(e_mt, num_n_tiles, Cfg::BM, 256, static_cast<int>(H),
                                        sm_count, l2_bytes);
        }
        swz::swizzle_mn(tidx - prefix, e_mt, num_n_tiles, group_m, mt, nt);
        return true;
      }
      prefix += e_tiles;
      ++cur_e;
      e_mt = -1;
    }
    return false;
  };

  if (warp_idx >= Cfg::NUM_MATH_WARPS) {
    ptx::wg_reg_dealloc<40>();
    // 128-thread cooperative cp.async.cg gather for A + warp-8 leader 3D TMA for Bg/Bu.
    constexpr int kThrPerRow = Cfg::BK / 16;         // 8 for BK=128, 4 for BK=64
    constexpr int kRowsPerIter = 128 / kThrPerRow;   // 16 for BK=128, 32 for BK=64
    constexpr int kIters = (Cfg::BM + kRowsPerIter - 1) / kRowsPerIter;
    const int ptid = threadIdx.x - 256;
    const int pr = ptid / kThrPerRow;
    const int pc = (ptid % kThrPerRow) * 16;
    const uint32_t sa_base = ptx::smem_u32(smem_a);
    const uint32_t sa_off0 = swz::fp8_offset<Cfg::BK>(pr, pc);
    const bool is_tma = (warp_idx == Cfg::NUM_MATH_WARPS) && ptx::elect_one_sync();
    const int num_n_tiles = static_cast<int>(I / 128);
    const int k_tiles = static_cast<int>(H / Cfg::BK);
    StageState prod{0, 1};
    int cur_e = 0, prefix = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 0;
    for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
      int mt, nt;
      if (!advance_to_tile(tidx, num_n_tiles, cur_e, prefix, r_s, r_e, e_mt, group_m, mt, nt))
        break;
      int32_t m0 = r_s + mt * Cfg::BM;
      ptx::named_barrier_sync(2, 128);
      if (ptid < Cfg::BM) {
        int32_t p = m0 + ptid;
        int32_t ti = 0;
        if (p < r_e) {
          int32_t s = __ldg(&token_map[p]);
          ti = (top_k == 1) ? s : (s / top_k);
        }
        s_tok[ptid] = ti;
      }
      ptx::named_barrier_sync(2, 128);
      int32_t n_out = nt * 128;
      int32_t n_g = up_gate_order ? (n_out + static_cast<int32_t>(I)) : n_out;
      int32_t n_u = up_gate_order ? n_out : (n_out + static_cast<int32_t>(I));
      for (int kt = 0; kt < k_tiles; ++kt) {
        int st = prod.stage;
        ptx::mbarrier_wait_parity(&empty_bar[st], prod.phase);
        int32_t k0 = kt * Cfg::BK;
        if (is_tma) {
          ptx::mbarrier_arrive_expect_tx(&full_bar[st], 2 * Cfg::kStageBBytes);
          ptx::tma_load_3d(smem_bg + st * Cfg::kStageBBytes, &desc_w1, k0, n_g, cur_e,
                           &full_bar[st], ptx::kCacheNormal);
          ptx::tma_load_3d(smem_bu + st * Cfg::kStageBBytes, &desc_w1, k0, n_u, cur_e,
                           &full_bar[st], ptx::kCacheNormal);
        }
        uint32_t sa_st = sa_base + static_cast<uint32_t>(st) * Cfg::kStageABytes + sa_off0;
        const uint8_t* a_k = a1_q_ptr + k0 + pc;
#pragma unroll
        for (int it = 0; it < kIters; ++it) {
          int r = pr + it * kRowsPerIter;
          if (r < Cfg::BM) {
            ptx::cp_async_cg_16(sa_st + static_cast<uint32_t>(it) * 2048u,
                                a_k + static_cast<int64_t>(s_tok[r]) * H);
          }
        }
        ptx::cp_async_mbarrier_arrive(&full_bar[st]);
        prod.advance<Cfg::STAGES>();
      }
    }
  } else {
    ptx::wg_reg_alloc<232>();
    constexpr int MA = Cfg::MA;
    constexpr int NA = Cfg::NA;
    constexpr int BK = Cfg::BK;
    constexpr int KS = Cfg::K_STEPS;
    constexpr int STAGES = Cfg::STAGES;

    const int num_n_tiles = static_cast<int>(I / 128);
    const int kb_cnt = static_cast<int>(H / 128);
    const int ib_cnt = num_n_tiles;
    const int warp_m = warp_idx / Cfg::N_WARPS;
    const int warp_n = warp_idx % Cfg::N_WARPS;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;
    const int a_r_local = ld_row + ((ld_mat & 1) ? 8 : 0);
    const int a_c_local = (ld_mat & 2) ? 16 : 0;
    const int b_r_local = ld_row + ((ld_mat & 2) ? 8 : 0);
    const int b_c_local = (ld_mat & 1) ? 16 : 0;
    const int wm_off = warp_m * Cfg::WARP_M;
    const int wn_off = warp_n * Cfg::WARP_N;

    uint32_t a_off0[MA];
    uint32_t b_off0[NA / 2];
#pragma unroll
    for (int m = 0; m < MA; ++m) a_off0[m] = swz::fp8_offset<BK>(wm_off + m * 16 + a_r_local, a_c_local);
#pragma unroll
    for (int np = 0; np < NA / 2; ++np) b_off0[np] = swz::fp8_offset<BK>(wn_off + np * 16 + b_r_local, b_c_local);

    const uint32_t smem_a_base = ptx::smem_u32(smem_a);
    const uint32_t smem_bg_base = ptx::smem_u32(smem_bg);
    const uint32_t smem_bu_base = ptx::smem_u32(smem_bu);
    StageState cons{0, 0};

    float fin_g[MA][NA][4];
    float fin_u[MA][NA][4];
    float tmp_g[MA][NA][4];
    float tmp_u[MA][NA][4];
    uint32_t ra[2][MA][4];
    uint32_t rb[2][NA][2];

    auto prefetch_stage_k0 = [&](int st, uint32_t ph) __attribute__((always_inline)) {
      ptx::mbarrier_wait_parity(&full_bar[st], ph);
      uint32_t sa_b = smem_a_base + static_cast<uint32_t>(st) * Cfg::kStageABytes;
      uint32_t sbg_b = smem_bg_base + static_cast<uint32_t>(st) * Cfg::kStageBBytes;
#pragma unroll
      for (int m = 0; m < MA; ++m)
        ptx::ldmatrix_x4(ra[0][m][0], ra[0][m][1], ra[0][m][2], ra[0][m][3], sa_b + a_off0[m]);
#pragma unroll
      for (int np = 0; np < NA / 2; ++np)
        ptx::ldmatrix_x4(rb[0][np * 2][0], rb[0][np * 2][1], rb[0][np * 2 + 1][0],
                         rb[0][np * 2 + 1][1], sbg_b + b_off0[np]);
    };

    int cur_e = 0, prefix = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 0;
    int tile_seq = 0;
    for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x), ++tile_seq) {
      int mt, nt;
      if (!advance_to_tile(tidx, num_n_tiles, cur_e, prefix, r_s, r_e, e_mt, group_m, mt, nt))
        break;
      int64_t row_base = static_cast<int64_t>(r_s) + static_cast<int64_t>(mt) * Cfg::BM;
      int64_t row_end = static_cast<int64_t>(r_e);
      int64_t nb_g = up_gate_order ? (nt + ib_cnt) : nt;
      int64_t nb_u = up_gate_order ? nt : (nt + ib_cnt);
      const float* sbg_ptr = SW1 + cur_e * bs_se + nb_g * bs_sn;
      const float* sbu_ptr = SW1 + cur_e * bs_se + nb_u * bs_sn;

#pragma unroll
      for (int m = 0; m < MA; ++m)
#pragma unroll
        for (int n = 0; n < NA; ++n)
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            fin_g[m][n][i] = 0.f;
            fin_u[m][n][i] = 0.f;
          }

      const float* sa_ptr0[MA];
      const float* sa_ptr1[MA];
      float rw0[MA], rw1[MA];
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        int64_t r0 = row_base + wm_off + m * 16 + gid;
        int64_t r1 = r0 + 8;
        int64_t t0 = 0, t1 = 0;
        rw0[m] = 1.0f;
        rw1[m] = 1.0f;
        if (r0 < row_end) {
          int32_t s = __ldg(&token_map[r0]);
          t0 = (top_k == 1) ? s : (s / top_k);
          if (scale_rw_in_fc1) rw0[m] = __ldg(&token_weights[r0]);
        }
        if (r1 < row_end) {
          int32_t s = __ldg(&token_map[r1]);
          t1 = (top_k == 1) ? s : (s / top_k);
          if (scale_rw_in_fc1) rw1[m] = __ldg(&token_weights[r1]);
        }
        sa_ptr0[m] = SA + t0 * as_sm;
        sa_ptr1[m] = SA + t1 * as_sm;
      }

      float sbg_cur = __ldg(sbg_ptr);
      float sbu_cur = __ldg(sbu_ptr);
      float sa0_cur[MA], sa1_cur[MA];
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        sa0_cur[m] = __ldg(sa_ptr0[m]) * rw0[m];
        sa1_cur[m] = __ldg(sa_ptr1[m]) * rw1[m];
      }
      prefetch_stage_k0(cons.stage, cons.phase);

      for (int kb = 0; kb < kb_cnt; ++kb) {
        float sg0[MA], sg1[MA], su0[MA], su1[MA];
#pragma unroll
        for (int m = 0; m < MA; ++m) {
          sg0[m] = sa0_cur[m] * sbg_cur;
          sg1[m] = sa1_cur[m] * sbg_cur;
          su0[m] = sa0_cur[m] * sbu_cur;
          su1[m] = sa1_cur[m] * sbu_cur;
        }
        if (kb + 1 < kb_cnt) {
          sbg_ptr += bs_sk;
          sbu_ptr += bs_sk;
          sbg_cur = __ldg(sbg_ptr);
          sbu_cur = __ldg(sbu_ptr);
#pragma unroll
          for (int m = 0; m < MA; ++m) {
            sa_ptr0[m] += as_sk;
            sa_ptr1[m] += as_sk;
            sa0_cur[m] = __ldg(sa_ptr0[m]) * rw0[m];
            sa1_cur[m] = __ldg(sa_ptr1[m]) * rw1[m];
          }
        }

#pragma unroll
        for (int sub = 0; sub < Cfg::STAGES_PER_SF; ++sub) {
          int st = cons.stage;
          uint32_t sa_b = smem_a_base + static_cast<uint32_t>(st) * Cfg::kStageABytes;
          uint32_t sbg_b = smem_bg_base + static_cast<uint32_t>(st) * Cfg::kStageBBytes;
          uint32_t sbu_b = smem_bu_base + static_cast<uint32_t>(st) * Cfg::kStageBBytes;

#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            int cur = ks & 1;
            int nxt = cur ^ 1;
            uint32_t kxor = static_cast<uint32_t>(ks << 5);
            // Prefetch Bu(ks) into rb[1] while executing gate QMMA(ra[cur], rb[0])
#pragma unroll
            for (int np = 0; np < NA / 2; ++np)
              ptx::ldmatrix_x4(rb[1][np * 2][0], rb[1][np * 2][1], rb[1][np * 2 + 1][0],
                               rb[1][np * 2 + 1][1], sbu_b + (b_off0[np] ^ kxor));

            const bool is_first_k = (sub == 0 && ks == 0);
#pragma unroll
            for (int m = 0; m < MA; ++m)
#pragma unroll
              for (int n = 0; n < NA; ++n) {
                if (is_first_k)
                  ptx::mma_e4m3_sf_unity_zero_c(tmp_g[m][n], ra[cur][m], rb[0][n][0], rb[0][n][1]);
                else
                  ptx::mma_e4m3_sf_unity(tmp_g[m][n], ra[cur][m], rb[0][n][0], rb[0][n][1], tmp_g[m][n]);
              }

            if (ks + 1 < KS) {
              uint32_t nxor = static_cast<uint32_t>((ks + 1) << 5);
#pragma unroll
              for (int m = 0; m < MA; ++m)
                ptx::ldmatrix_x4(ra[nxt][m][0], ra[nxt][m][1], ra[nxt][m][2], ra[nxt][m][3],
                                 sa_b + (a_off0[m] ^ nxor));
#pragma unroll
              for (int np = 0; np < NA / 2; ++np)
                ptx::ldmatrix_x4(rb[0][np * 2][0], rb[0][np * 2][1], rb[0][np * 2 + 1][0],
                                 rb[0][np * 2 + 1][1], sbg_b + (b_off0[np] ^ nxor));
            } else {
              ptx::fence_view_async_shared();
              ptx::mbarrier_arrive(&empty_bar[st]);
            }

            // Execute up QMMA(ra[cur], rb[1]) overlapped with next ks ldmatrix
#pragma unroll
            for (int m = 0; m < MA; ++m)
#pragma unroll
              for (int n = 0; n < NA; ++n) {
                if (is_first_k)
                  ptx::mma_e4m3_sf_unity_zero_c(tmp_u[m][n], ra[cur][m], rb[1][n][0], rb[1][n][1]);
                else
                  ptx::mma_e4m3_sf_unity(tmp_u[m][n], ra[cur][m], rb[1][n][0], rb[1][n][1], tmp_u[m][n]);
              }
          }
          cons.template advance<STAGES>();
          if (sub + 1 < Cfg::STAGES_PER_SF) {
            prefetch_stage_k0(cons.stage, cons.phase);
          }
        }

        if (kb + 1 < kb_cnt) {
          prefetch_stage_k0(cons.stage, cons.phase);
        }

#pragma unroll
        for (int m = 0; m < MA; ++m) {
#pragma unroll
          for (int n = 0; n < NA; ++n) {
            fin_g[m][n][0] = fmaf(tmp_g[m][n][0], sg0[m], fin_g[m][n][0]);
            fin_g[m][n][1] = fmaf(tmp_g[m][n][1], sg0[m], fin_g[m][n][1]);
            fin_g[m][n][2] = fmaf(tmp_g[m][n][2], sg1[m], fin_g[m][n][2]);
            fin_g[m][n][3] = fmaf(tmp_g[m][n][3], sg1[m], fin_g[m][n][3]);
            fin_u[m][n][0] = fmaf(tmp_u[m][n][0], su0[m], fin_u[m][n][0]);
            fin_u[m][n][1] = fmaf(tmp_u[m][n][1], su0[m], fin_u[m][n][1]);
            fin_u[m][n][2] = fmaf(tmp_u[m][n][2], su1[m], fin_u[m][n][2]);
            fin_u[m][n][3] = fmaf(tmp_u[m][n][3], su1[m], fin_u[m][n][3]);
          }
        }
      }

      // Single-pass register-reduce SwiGLU + 1x128 FP8 quant epilogue (1 barrier, ping-pong s_amax)
      float* amax_buf = s_amax + (tile_seq & 1) * Cfg::kAmaxBufElems;
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        float am0 = 0.f, am1 = 0.f;
#pragma unroll
        for (int n = 0; n < NA; ++n) {
          float h0 = (fin_g[m][n][0] / (1.0f + expf(-fin_g[m][n][0]))) * fin_u[m][n][0];
          float h1 = (fin_g[m][n][1] / (1.0f + expf(-fin_g[m][n][1]))) * fin_u[m][n][1];
          float h2 = (fin_g[m][n][2] / (1.0f + expf(-fin_g[m][n][2]))) * fin_u[m][n][2];
          float h3 = (fin_g[m][n][3] / (1.0f + expf(-fin_g[m][n][3]))) * fin_u[m][n][3];
          fin_g[m][n][0] = h0;
          fin_g[m][n][1] = h1;
          fin_g[m][n][2] = h2;
          fin_g[m][n][3] = h3;
          am0 = fmaxf(am0, fmaxf(fabsf(h0), fabsf(h1)));
          am1 = fmaxf(am1, fmaxf(fabsf(h2), fabsf(h3)));
        }
        // Reduce across tid in 0..3 (lanes sharing the same row gid)
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        if (tid == 0) {
          int lr0 = wm_off + m * 16 + gid;
          amax_buf[lr0 * Cfg::N_WARPS + warp_n] = am0;
          amax_buf[(lr0 + 8) * Cfg::N_WARPS + warp_n] = am1;
        }
      }
      ptx::named_barrier_sync(1, 256);

      int64_t n_base = static_cast<int64_t>(nt) * 128;
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        int lr0 = wm_off + m * 16 + gid;
        int lr1 = lr0 + 8;
        float mx0 = 0.f, mx1 = 0.f;
#pragma unroll
        for (int wn = 0; wn < Cfg::N_WARPS; ++wn) {
          mx0 = fmaxf(mx0, amax_buf[lr0 * Cfg::N_WARPS + wn]);
          mx1 = fmaxf(mx1, amax_buf[lr1 * Cfg::N_WARPS + wn]);
        }
        float d0 = fmaxf(mx0, eps * 448.0f);
        float d1 = fmaxf(mx1, eps * 448.0f);
        float inv0 = safe_fp8_inv_scale(d0);
        float inv1 = safe_fp8_inv_scale(d1);
        int64_t r0 = row_base + lr0;
        int64_t r1 = row_base + lr1;
        bool v0 = (r0 < row_end);
        bool v1 = (r1 < row_end);
        if (warp_n == 0 && tid == 0) {
          if (v0) sf1[r0 * ib_cnt + nt] = d0 / 448.0f;
          if (v1) sf1[r1 * ib_cnt + nt] = d1 / 448.0f;
        }
        uint16_t p0[NA], p1[NA];
#pragma unroll
        for (int n = 0; n < NA; ++n) {
          float q0 = safe_fp8_scale_elem(fin_g[m][n][0], d0, inv0);
          float q1v = safe_fp8_scale_elem(fin_g[m][n][1], d0, inv0);
          float q2 = safe_fp8_scale_elem(fin_g[m][n][2], d1, inv1);
          float q3 = safe_fp8_scale_elem(fin_g[m][n][3], d1, inv1);
          p0[n] = static_cast<uint16_t>(
              __nv_cvt_float2_to_fp8x2(make_float2(q0, q1v), __NV_SATFINITE, __NV_E4M3));
          p1[n] = static_cast<uint16_t>(
              __nv_cvt_float2_to_fp8x2(make_float2(q2, q3), __NV_SATFINITE, __NV_E4M3));
        }
        store_q1_row_coalesced<NA>(q1 + r0 * I + n_base + wn_off, v0, p0, lane, tid);
        store_q1_row_coalesced<NA>(q1 + r1 * I + n_base + wn_off, v1, p1, lane, tid);
      }
    }
  }
}

// FC1-B: BM=128, BN_HALF=64, BK=128, STAGES=3 (2 consecutive 64-col halves per 128-col quant block).
// Matches M1/M2 128x128x128 s=3 geometry (128 FLOP/B, 1 barrier/K=128, 2x less B traffic than BM=64).
// SMEM: sA(48K) + sBg(24K) + sBu(24K) + bars(128B) + s_amax[128][2](1K) + s_tok[128](512B) = 99,968 B <= 100,352 B.
__global__ void __launch_bounds__(384, 1)
fc1_b_swiglu_quant_kernel(const __grid_constant__ CUtensorMap desc_w1,
                          const uint8_t* __restrict__ a1_q_ptr,
                          const float* __restrict__ SA, int64_t as_sm, int64_t as_sk,
                          const float* __restrict__ SW1, int64_t bs_se, int64_t bs_sn, int64_t bs_sk,
                          const int32_t* __restrict__ m_offsets,
                          const int32_t* __restrict__ token_map,
                          const float* __restrict__ token_weights, int E, int M_cap, int top_k,
                          int64_t H, int64_t I, bool up_gate_order, bool scale_rw_in_fc1, float eps,
                          uint8_t* __restrict__ q1, float* __restrict__ sf1, int sm_count,
                          int l2_bytes) {
  constexpr int BM = 128;
  constexpr int BN_H = 64;
  constexpr int BK = 128;
  constexpr int STAGES = 3;
  constexpr int MA = 2;  // 4 M-warps * 32 = 128
  constexpr int NA = 4;  // 2 N-warps * 32 = 64
  constexpr int KS = 4;  // 128 / 32
  constexpr uint32_t kStageABytes = BM * BK;     // 16384
  constexpr uint32_t kStageBBytes = BN_H * BK;   // 8192
  constexpr size_t kOffsetA = 0;
  constexpr size_t kOffsetBg = STAGES * kStageABytes;           // 49152
  constexpr size_t kOffsetBu = kOffsetBg + STAGES * kStageBBytes;  // 73728
  constexpr size_t kOffsetBars = kOffsetBu + STAGES * kStageBBytes;  // 98304
  constexpr size_t kOffsetAmax = kOffsetBars + 128;             // 98432
  constexpr size_t kOffsetTok = kOffsetAmax + BM * 2 * sizeof(float);  // 99456
  static_assert(kOffsetTok + BM * sizeof(int32_t) <= 100352, "FC1-B SMEM overflow");

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem_a = smem_raw + kOffsetA;
  uint8_t* smem_bg = smem_raw + kOffsetBg;
  uint8_t* smem_bu = smem_raw + kOffsetBu;
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(smem_raw + kOffsetBars);
  uint64_t* empty_bar = full_bar + STAGES;
  float* s_amax = reinterpret_cast<float*>(smem_raw + kOffsetAmax);
  int32_t* s_tok = reinterpret_cast<int32_t*>(smem_raw + kOffsetTok);

  const int warp_idx = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (warp_idx == 0 && ptx::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
      ptx::mbarrier_init(&full_bar[s], 1u + 128u);
      ptx::mbarrier_init(&empty_bar[s], 256u);
    }
    ptx::fence_barrier_init();
  }
  __syncthreads();

  auto advance_to_tile = [&](int tidx, int num_n_tiles, int& cur_e, int& prefix, int& r_s, int& r_e,
                             int& e_mt, int& group_m, int& mt, int& nt) -> bool {
    while (cur_e < E) {
      if (e_mt < 0) {
        r_s = __ldg(&m_offsets[cur_e]);
        r_e = __ldg(&m_offsets[cur_e + 1]);
        if (r_s < 0) r_s = 0;
        if (r_e > M_cap) r_e = M_cap;
        int m_cnt = r_e - r_s;
        e_mt = (m_cnt > 0) ? ((m_cnt + BM - 1) / BM) : 0;
        group_m = 0;
      }
      int e_tiles = e_mt * num_n_tiles;
      if (tidx < prefix + e_tiles) {
        if (group_m == 0) {
          group_m = swz::choose_group_m(e_mt, num_n_tiles, BM, 256, static_cast<int>(H), sm_count,
                                        l2_bytes);
        }
        swz::swizzle_mn(tidx - prefix, e_mt, num_n_tiles, group_m, mt, nt);
        return true;
      }
      prefix += e_tiles;
      ++cur_e;
      e_mt = -1;
    }
    return false;
  };

  const int num_n_tiles = static_cast<int>(I / 128);
  const int k_tiles = static_cast<int>(H / BK);

  if (warp_idx >= 8) {
    ptx::wg_reg_dealloc<40>();
    const int ptid = threadIdx.x - 256;
    const int pr = ptid >> 3;        // 0..15
    const int pc = (ptid & 7) << 4;  // 0, 16, ..., 112
    const uint32_t sa_base = ptx::smem_u32(smem_a);
    const uint32_t sa_off0 = swz::fp8_offset<BK>(pr, pc);
    const bool is_tma = (warp_idx == 8) && ptx::elect_one_sync();
    StageState prod{0, 1};
    int cur_e = 0, prefix = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 0;
    for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
      int mt, nt;
      if (!advance_to_tile(tidx, num_n_tiles, cur_e, prefix, r_s, r_e, e_mt, group_m, mt, nt))
        break;
      int32_t m0 = r_s + mt * BM;
      ptx::named_barrier_sync(2, 128);
      {
        int32_t p = m0 + ptid;
        int32_t ti = 0;
        if (p < r_e) {
          int32_t s = __ldg(&token_map[p]);
          ti = (top_k == 1) ? s : (s / top_k);
        }
        s_tok[ptid] = ti;
      }
      ptx::named_barrier_sync(2, 128);
#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        int32_t n_out = nt * 128 + half * BN_H;
        int32_t n_g = up_gate_order ? (n_out + static_cast<int32_t>(I)) : n_out;
        int32_t n_u = up_gate_order ? n_out : (n_out + static_cast<int32_t>(I));
        for (int kt = 0; kt < k_tiles; ++kt) {
          int st = prod.stage;
          ptx::mbarrier_wait_parity(&empty_bar[st], prod.phase);
          int32_t k0 = kt * BK;
          if (is_tma) {
            ptx::mbarrier_arrive_expect_tx(&full_bar[st], 2 * kStageBBytes);
            ptx::tma_load_3d(smem_bg + st * kStageBBytes, &desc_w1, k0, n_g, cur_e,
                             &full_bar[st], ptx::kCacheNormal);
            ptx::tma_load_3d(smem_bu + st * kStageBBytes, &desc_w1, k0, n_u, cur_e,
                             &full_bar[st], ptx::kCacheNormal);
          }
          uint32_t sa_st = sa_base + static_cast<uint32_t>(st) * kStageABytes + sa_off0;
          const uint8_t* a_k = a1_q_ptr + k0 + pc;
#pragma unroll 1
          for (int it = 0; it < 8; ++it) {
            ptx::cp_async_cg_16(sa_st + static_cast<uint32_t>(it) * 2048u,
                                a_k + static_cast<int64_t>(s_tok[pr + it * 16]) * H);
          }
          ptx::cp_async_mbarrier_arrive(&full_bar[st]);
          prod.advance<STAGES>();
        }
      }
    }
  } else {
    ptx::wg_reg_alloc<232>();
    const int warp_m = warp_idx >> 1;
    const int warp_n = warp_idx & 1;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int ld_mat = lane >> 3;
    const int ld_row = lane & 7;
    const int a_r_local = ld_row + ((ld_mat & 1) ? 8 : 0);
    const int a_c_local = (ld_mat & 2) ? 16 : 0;
    const int b_r_local = ld_row + ((ld_mat & 2) ? 8 : 0);
    const int b_c_local = (ld_mat & 1) ? 16 : 0;
    const int wm_off = warp_m * 32;
    const int wn_off = warp_n * 32;

    uint32_t a_off0[MA], b_off0[NA / 2];
#pragma unroll
    for (int m = 0; m < MA; ++m) a_off0[m] = swz::fp8_offset<BK>(wm_off + m * 16 + a_r_local, a_c_local);
#pragma unroll
    for (int np = 0; np < NA / 2; ++np) b_off0[np] = swz::fp8_offset<BK>(wn_off + np * 16 + b_r_local, b_c_local);

    const uint32_t smem_a_base = ptx::smem_u32(smem_a);
    const uint32_t smem_bg_base = ptx::smem_u32(smem_bg);
    const uint32_t smem_bu_base = ptx::smem_u32(smem_bu);
    StageState cons{0, 0};

    float h0_saved[MA][NA][4];
    float fin_g[MA][NA][4];
    float fin_u[MA][NA][4];
    float tmp_g[MA][NA][4];
    float tmp_u[MA][NA][4];
    uint32_t ra[2][MA][4];
    uint32_t rb[2][NA][2];

    auto prefetch_k0 = [&](int st, uint32_t ph) __attribute__((always_inline)) {
      ptx::mbarrier_wait_parity(&full_bar[st], ph);
      uint32_t sa_b = smem_a_base + static_cast<uint32_t>(st) * kStageABytes;
      uint32_t sbg_b = smem_bg_base + static_cast<uint32_t>(st) * kStageBBytes;
#pragma unroll
      for (int m = 0; m < MA; ++m)
        ptx::ldmatrix_x4(ra[0][m][0], ra[0][m][1], ra[0][m][2], ra[0][m][3], sa_b + a_off0[m]);
#pragma unroll
      for (int np = 0; np < NA / 2; ++np)
        ptx::ldmatrix_x4(rb[0][np * 2][0], rb[0][np * 2][1], rb[0][np * 2 + 1][0],
                         rb[0][np * 2 + 1][1], sbg_b + b_off0[np]);
    };

    const int kb_cnt = k_tiles;
    const int ib_cnt = num_n_tiles;
    int cur_e = 0, prefix = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 0;
    for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
      int mt, nt;
      if (!advance_to_tile(tidx, num_n_tiles, cur_e, prefix, r_s, r_e, e_mt, group_m, mt, nt))
        break;
      int64_t row_base = static_cast<int64_t>(r_s) + static_cast<int64_t>(mt) * BM;
      int64_t row_end = static_cast<int64_t>(r_e);
      int32_t tok0[MA], tok1[MA];
      float rw0[MA], rw1[MA];
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        int32_t r0 = static_cast<int32_t>(row_base) + wm_off + m * 16 + gid;
        int32_t r1 = r0 + 8;
        int32_t t0 = 0, t1 = 0;
        rw0[m] = 1.0f; rw1[m] = 1.0f;
        if (r0 < r_e) {
          int32_t s = __ldg(&token_map[r0]);
          t0 = (top_k == 1) ? s : (s / top_k);
          if (scale_rw_in_fc1) rw0[m] = __ldg(&token_weights[r0]);
        }
        if (r1 < r_e) {
          int32_t s = __ldg(&token_map[r1]);
          t1 = (top_k == 1) ? s : (s / top_k);
          if (scale_rw_in_fc1) rw1[m] = __ldg(&token_weights[r1]);
        }
        tok0[m] = t0;
        tok1[m] = t1;
      }

      float am0[MA], am1[MA];
#pragma unroll
      for (int m = 0; m < MA; ++m) { am0[m] = 0.f; am1[m] = 0.f; }

#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        const int64_t nb_g = up_gate_order ? (nt + ib_cnt) : nt;
        const int64_t nb_u = up_gate_order ? nt : (nt + ib_cnt);
        const float* sbg_ptr = SW1 + cur_e * bs_se + nb_g * bs_sn;
        const float* sbu_ptr = SW1 + cur_e * bs_se + nb_u * bs_sn;
        const float* sa_ptr0[MA] = {SA + static_cast<int64_t>(tok0[0]) * as_sm,
                                    SA + static_cast<int64_t>(tok0[1]) * as_sm};
        const float* sa_ptr1[MA] = {SA + static_cast<int64_t>(tok1[0]) * as_sm,
                                    SA + static_cast<int64_t>(tok1[1]) * as_sm};
#pragma unroll
        for (int m = 0; m < MA; ++m)
#pragma unroll
          for (int n = 0; n < NA; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) { fin_g[m][n][i] = 0.f; fin_u[m][n][i] = 0.f; }

        float sbg_cur = __ldg(sbg_ptr);
        float sbu_cur = __ldg(sbu_ptr);
        float sa0_cur[MA], sa1_cur[MA];
#pragma unroll
        for (int m = 0; m < MA; ++m) {
          sa0_cur[m] = __ldg(sa_ptr0[m]) * rw0[m];
          sa1_cur[m] = __ldg(sa_ptr1[m]) * rw1[m];
        }
        prefetch_k0(cons.stage, cons.phase);

        for (int kb = 0; kb < kb_cnt; ++kb) {
          float sg0[MA], sg1[MA], su0[MA], su1[MA];
#pragma unroll
          for (int m = 0; m < MA; ++m) {
            sg0[m] = sa0_cur[m] * sbg_cur; sg1[m] = sa1_cur[m] * sbg_cur;
            su0[m] = sa0_cur[m] * sbu_cur; su1[m] = sa1_cur[m] * sbu_cur;
          }
          if (kb + 1 < kb_cnt) {
            sbg_ptr += bs_sk; sbu_ptr += bs_sk;
            sbg_cur = __ldg(sbg_ptr); sbu_cur = __ldg(sbu_ptr);
#pragma unroll
            for (int m = 0; m < MA; ++m) {
              sa_ptr0[m] += as_sk; sa_ptr1[m] += as_sk;
              sa0_cur[m] = __ldg(sa_ptr0[m]) * rw0[m];
              sa1_cur[m] = __ldg(sa_ptr1[m]) * rw1[m];
            }
          }

          int st = cons.stage;
          uint32_t sa_b = smem_a_base + static_cast<uint32_t>(st) * kStageABytes;
          uint32_t sbg_b = smem_bg_base + static_cast<uint32_t>(st) * kStageBBytes;
          uint32_t sbu_b = smem_bu_base + static_cast<uint32_t>(st) * kStageBBytes;

#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            int cur = ks & 1;
            int nxt = cur ^ 1;
            uint32_t kxor = static_cast<uint32_t>(ks << 5);
#pragma unroll
            for (int np = 0; np < NA / 2; ++np)
              ptx::ldmatrix_x4(rb[1][np * 2][0], rb[1][np * 2][1], rb[1][np * 2 + 1][0],
                               rb[1][np * 2 + 1][1], sbu_b + (b_off0[np] ^ kxor));
#pragma unroll
            for (int m = 0; m < MA; ++m)
#pragma unroll
              for (int n = 0; n < NA; ++n) {
                if (ks == 0)
                  ptx::mma_e4m3_sf_unity_zero_c(tmp_g[m][n], ra[cur][m], rb[0][n][0], rb[0][n][1]);
                else
                  ptx::mma_e4m3_sf_unity(tmp_g[m][n], ra[cur][m], rb[0][n][0], rb[0][n][1], tmp_g[m][n]);
              }
            if (ks + 1 < KS) {
              uint32_t nxor = static_cast<uint32_t>((ks + 1) << 5);
#pragma unroll
              for (int m = 0; m < MA; ++m)
                ptx::ldmatrix_x4(ra[nxt][m][0], ra[nxt][m][1], ra[nxt][m][2], ra[nxt][m][3],
                                 sa_b + (a_off0[m] ^ nxor));
#pragma unroll
              for (int np = 0; np < NA / 2; ++np)
                ptx::ldmatrix_x4(rb[0][np * 2][0], rb[0][np * 2][1], rb[0][np * 2 + 1][0],
                                 rb[0][np * 2 + 1][1], sbg_b + (b_off0[np] ^ nxor));
            } else {
              ptx::fence_view_async_shared();
              ptx::mbarrier_arrive(&empty_bar[st]);
            }
#pragma unroll
            for (int m = 0; m < MA; ++m)
#pragma unroll
              for (int n = 0; n < NA; ++n) {
                if (ks == 0)
                  ptx::mma_e4m3_sf_unity_zero_c(tmp_u[m][n], ra[cur][m], rb[1][n][0], rb[1][n][1]);
                else
                  ptx::mma_e4m3_sf_unity(tmp_u[m][n], ra[cur][m], rb[1][n][0], rb[1][n][1], tmp_u[m][n]);
              }
          }
          cons.advance<STAGES>();
          if (kb + 1 < kb_cnt) prefetch_k0(cons.stage, cons.phase);

#pragma unroll
          for (int m = 0; m < MA; ++m)
#pragma unroll
            for (int n = 0; n < NA; ++n) {
              fin_g[m][n][0] = fmaf(tmp_g[m][n][0], sg0[m], fin_g[m][n][0]);
              fin_g[m][n][1] = fmaf(tmp_g[m][n][1], sg0[m], fin_g[m][n][1]);
              fin_g[m][n][2] = fmaf(tmp_g[m][n][2], sg1[m], fin_g[m][n][2]);
              fin_g[m][n][3] = fmaf(tmp_g[m][n][3], sg1[m], fin_g[m][n][3]);
              fin_u[m][n][0] = fmaf(tmp_u[m][n][0], su0[m], fin_u[m][n][0]);
              fin_u[m][n][1] = fmaf(tmp_u[m][n][1], su0[m], fin_u[m][n][1]);
              fin_u[m][n][2] = fmaf(tmp_u[m][n][2], su1[m], fin_u[m][n][2]);
              fin_u[m][n][3] = fmaf(tmp_u[m][n][3], su1[m], fin_u[m][n][3]);
            }
        }

        // SwiGLU activation + running amax over this 64-col half
#pragma unroll
        for (int m = 0; m < MA; ++m) {
#pragma unroll
          for (int n = 0; n < NA; ++n) {
            float v0 = (fin_g[m][n][0] / (1.0f + expf(-fin_g[m][n][0]))) * fin_u[m][n][0];
            float v1 = (fin_g[m][n][1] / (1.0f + expf(-fin_g[m][n][1]))) * fin_u[m][n][1];
            float v2 = (fin_g[m][n][2] / (1.0f + expf(-fin_g[m][n][2]))) * fin_u[m][n][2];
            float v3 = (fin_g[m][n][3] / (1.0f + expf(-fin_g[m][n][3]))) * fin_u[m][n][3];
            if (half == 0) {
              h0_saved[m][n][0] = v0; h0_saved[m][n][1] = v1;
              h0_saved[m][n][2] = v2; h0_saved[m][n][3] = v3;
            } else {
              fin_g[m][n][0] = v0; fin_g[m][n][1] = v1;
              fin_g[m][n][2] = v2; fin_g[m][n][3] = v3;
            }
            am0[m] = fmaxf(am0[m], fmaxf(fabsf(v0), fabsf(v1)));
            am1[m] = fmaxf(am1[m], fmaxf(fabsf(v2), fabsf(v3)));
          }
        }
      }

      // Reduce 1x128 amax across 4 lanes and 2 N-warps (single s_amax buffer + 2 math barriers)
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        am0[m] = fmaxf(am0[m], __shfl_xor_sync(0xffffffffu, am0[m], 1));
        am0[m] = fmaxf(am0[m], __shfl_xor_sync(0xffffffffu, am0[m], 2));
        am1[m] = fmaxf(am1[m], __shfl_xor_sync(0xffffffffu, am1[m], 1));
        am1[m] = fmaxf(am1[m], __shfl_xor_sync(0xffffffffu, am1[m], 2));
        if (tid == 0) {
          int lr0 = wm_off + m * 16 + gid;
          s_amax[lr0 * 2 + warp_n] = am0[m];
          s_amax[(lr0 + 8) * 2 + warp_n] = am1[m];
        }
      }
      ptx::named_barrier_sync(1, 256);

      float d0_arr[MA], d1_arr[MA], inv0[MA], inv1[MA];
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        int lr0 = wm_off + m * 16 + gid;
        int lr1 = lr0 + 8;
        float mx0 = fmaxf(s_amax[lr0 * 2], s_amax[lr0 * 2 + 1]);
        float mx1 = fmaxf(s_amax[lr1 * 2], s_amax[lr1 * 2 + 1]);
        float d0 = fmaxf(mx0, eps * 448.0f);
        float d1 = fmaxf(mx1, eps * 448.0f);
        d0_arr[m] = d0;
        d1_arr[m] = d1;
        inv0[m] = safe_fp8_inv_scale(d0);
        inv1[m] = safe_fp8_inv_scale(d1);
        if (warp_n == 0 && tid == 0) {
          int64_t r0 = row_base + lr0;
          int64_t r1 = row_base + lr1;
          if (r0 < row_end) sf1[r0 * ib_cnt + nt] = d0 / 448.0f;
          if (r1 < row_end) sf1[r1 * ib_cnt + nt] = d1 / 448.0f;
        }
      }
      ptx::named_barrier_sync(1, 256);

      int64_t n_base = static_cast<int64_t>(nt) * 128;
#pragma unroll
      for (int m = 0; m < MA; ++m) {
        int64_t r0 = row_base + wm_off + m * 16 + gid;
        int64_t r1 = r0 + 8;
        bool v0 = (r0 < row_end);
        bool v1 = (r1 < row_end);
        uint16_t p0[NA], p1[NA];
#pragma unroll
        for (int n = 0; n < NA; ++n) {
          p0[n] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
              make_float2(safe_fp8_scale_elem(h0_saved[m][n][0], d0_arr[m], inv0[m]),
                          safe_fp8_scale_elem(h0_saved[m][n][1], d0_arr[m], inv0[m])),
              __NV_SATFINITE, __NV_E4M3));
          p1[n] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
              make_float2(safe_fp8_scale_elem(h0_saved[m][n][2], d1_arr[m], inv1[m]),
                          safe_fp8_scale_elem(h0_saved[m][n][3], d1_arr[m], inv1[m])),
              __NV_SATFINITE, __NV_E4M3));
        }
        store_q1_row_coalesced<NA>(q1 + r0 * I + n_base + wn_off, v0, p0, lane, tid);
        store_q1_row_coalesced<NA>(q1 + r1 * I + n_base + wn_off, v1, p1, lane, tid);
#pragma unroll
        for (int n = 0; n < NA; ++n) {
          p0[n] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
              make_float2(safe_fp8_scale_elem(fin_g[m][n][0], d0_arr[m], inv0[m]),
                          safe_fp8_scale_elem(fin_g[m][n][1], d0_arr[m], inv0[m])),
              __NV_SATFINITE, __NV_E4M3));
          p1[n] = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
              make_float2(safe_fp8_scale_elem(fin_g[m][n][2], d1_arr[m], inv1[m]),
                          safe_fp8_scale_elem(fin_g[m][n][3], d1_arr[m], inv1[m])),
              __NV_SATFINITE, __NV_E4M3));
        }
        store_q1_row_coalesced<NA>(q1 + r0 * I + n_base + 64 + wn_off, v0, p0, lane, tid);
        store_q1_row_coalesced<NA>(q1 + r1 * I + n_base + 64 + wn_off, v1, p1, lane, tid);
      }
    }
  }
}

using Fc1Cfg64 = Fc1TileConfig<64, 128, 64, 4, 4, 2>;
using Fc1Cfg32 = Fc1TileConfig<32, 128, 64, 4, 2, 4>;
using Fc1Cfg16 = Fc1TileConfig<16, 128, 64, 5, 1, 8>;

// ============================================================================
// Stage 2: FC2 + Finalize (fp32_det / fp32_atomic / bf16_atomic / unfinalized)
// ============================================================================

enum class Fc2Mode : int32_t {
  WriteBf16 = 0,   // used for fp32_det & do_finalize=False
  Fp32Atomic = 1,  // atomicAdd into FP32 scratch [T, H]
  Bf16Atomic = 2,  // red.add.noftz.bf16x2 into BF16 out [T, H]
};

template <typename Cfg, Fc2Mode Mode>
__global__ void __launch_bounds__(Cfg::THREADS, 1)
fc2_grouped_finalize_kernel(const __grid_constant__ CUtensorMap desc_q1,
                            const __grid_constant__ CUtensorMap desc_w2,
                            const float* __restrict__ SF1, int64_t ib_cnt,
                            const float* __restrict__ SW2, int64_t bs_se, int64_t bs_sn,
                            int64_t bs_sk, const int32_t* __restrict__ m_offsets,
                            const int32_t* __restrict__ token_map,
                            const float* __restrict__ token_weights, int E, int M_cap, int top_k,
                            int64_t H, int64_t I, bool apply_w_on_input,
                            __nv_bfloat16* __restrict__ bf16_dst, float* __restrict__ fp32_dst,
                            int sm_count, int l2_bytes) {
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

  auto advance_to_tile = [&](int tidx, int num_n_tiles, int& cur_e, int& prefix, int& r_s, int& r_e,
                             int& e_mt, int& group_m, int& mt, int& nt) -> bool {
    while (cur_e < E) {
      if (e_mt < 0) {
        r_s = __ldg(&m_offsets[cur_e]);
        r_e = __ldg(&m_offsets[cur_e + 1]);
        if (r_s < 0) r_s = 0;
        if (r_e > M_cap) r_e = M_cap;
        int m_cnt = r_e - r_s;
        e_mt = (m_cnt > 0) ? ((m_cnt + Cfg::BM - 1) / Cfg::BM) : 0;
        group_m = 0;
      }
      int e_tiles = e_mt * num_n_tiles;
      if (tidx < prefix + e_tiles) {
        if (group_m == 0) {
          group_m = swz::choose_group_m(e_mt, num_n_tiles, Cfg::BM, Cfg::BN, static_cast<int>(I),
                                        sm_count, l2_bytes);
        }
        swz::swizzle_mn(tidx - prefix, e_mt, num_n_tiles, group_m, mt, nt);
        return true;
      }
      prefix += e_tiles;
      ++cur_e;
      e_mt = -1;
    }
    return false;
  };

  if (warp_idx >= Cfg::NUM_MATH_WARPS) {
    ptx::wg_reg_dealloc<40>();
    if (warp_idx == Cfg::NUM_MATH_WARPS && ptx::elect_one_sync()) {
      const int num_n_tiles = static_cast<int>(H / Cfg::BN);
      const int k_tiles = static_cast<int>(I / Cfg::BK);
      StageState prod{0, 1};
      int cur_e = 0, prefix = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 0;
      for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
        int mt, nt;
        if (!advance_to_tile(tidx, num_n_tiles, cur_e, prefix, r_s, r_e, e_mt, group_m, mt, nt))
          break;
        int32_t m0 = r_s + mt * Cfg::BM;
        int32_t n0 = nt * Cfg::BN;
        for (int kt = 0; kt < k_tiles; ++kt) {
          int st = prod.stage;
          ptx::mbarrier_wait_parity(&empty_bar[st], prod.phase);
          int32_t k0 = kt * Cfg::BK;
          ptx::mbarrier_arrive_expect_tx(&full_bar[st], Cfg::kStageBytes);
          ptx::tma_load_2d(smem_a + st * Cfg::kStageABytes, &desc_q1, k0, m0, &full_bar[st],
                           ptx::kCacheNormal);
          ptx::tma_load_3d(smem_b + st * Cfg::kStageBBytes, &desc_w2, k0, n0, cur_e, &full_bar[st],
                           ptx::kCacheNormal);
          prod.advance<Cfg::STAGES>();
        }
      }
    }
  } else {
    ptx::wg_reg_alloc<232>();
    const int num_n_tiles = static_cast<int>(H / Cfg::BN);
    const int warp_m = warp_idx / Cfg::N_WARPS;
    const int warp_n = warp_idx % Cfg::N_WARPS;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const uint32_t smem_a_base = ptx::smem_u32(smem_a);
    const uint32_t smem_b_base = ptx::smem_u32(smem_b);
    StageState cons{0, 0};
    float fin[Cfg::MA][Cfg::NA][4];

    int cur_e = 0, prefix = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 0;
    for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
      int mt, nt;
      if (!advance_to_tile(tidx, num_n_tiles, cur_e, prefix, r_s, r_e, e_mt, group_m, mt, nt))
        break;
      int64_t row_base = static_cast<int64_t>(r_s) + static_cast<int64_t>(mt) * Cfg::BM;
      int64_t row_end = static_cast<int64_t>(r_e);
      int64_t n_base = static_cast<int64_t>(nt) * Cfg::BN;
      int64_t nb = n_base / 128;

      consume_k_loop<Cfg>(fin, smem_a_base, smem_b_base, full_bar, empty_bar, cons, SF1, ib_cnt, 1,
                          row_base, row_end, SW2 + cur_e * bs_se + nb * bs_sn, bs_sk,
                          static_cast<int>(I), warp_m, warp_n, lane);

      if constexpr (Mode == Fc2Mode::WriteBf16) {
        store_epilogue_direct<Cfg, __nv_bfloat16>(fin, bf16_dst, row_base, row_end, n_base, H,
                                                  warp_m, warp_n, lane);
      } else {
        const int wm_off = warp_m * Cfg::WARP_M;
        const int wn_off = warp_n * Cfg::WARP_N;
#pragma unroll
        for (int m = 0; m < Cfg::MA; ++m) {
          int64_t r0 = row_base + wm_off + m * 16 + gid;
          int64_t r1 = r0 + 8;
          if (r0 < row_end) {
            int32_t s0 = __ldg(&token_map[r0]);
            int64_t t0 = (top_k == 1) ? s0 : (s0 / top_k);
            float w0 = apply_w_on_input ? 1.0f : __ldg(&token_weights[r0]);
#pragma unroll
            for (int n = 0; n < Cfg::NA; ++n) {
              int64_t c0 = n_base + wn_off + n * 8 + tid * 2;
              if constexpr (Mode == Fc2Mode::Fp32Atomic) {
                atomicAdd(fp32_dst + t0 * H + c0, fin[m][n][0] * w0);
                atomicAdd(fp32_dst + t0 * H + c0 + 1, fin[m][n][1] * w0);
              } else {
                __nv_bfloat162 v2 = __floats2bfloat162_rn(fin[m][n][0] * w0, fin[m][n][1] * w0);
                ptx::red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(bf16_dst + t0 * H + c0), v2);
              }
            }
          }
          if (r1 < row_end) {
            int32_t s1 = __ldg(&token_map[r1]);
            int64_t t1 = (top_k == 1) ? s1 : (s1 / top_k);
            float w1 = apply_w_on_input ? 1.0f : __ldg(&token_weights[r1]);
#pragma unroll
            for (int n = 0; n < Cfg::NA; ++n) {
              int64_t c0 = n_base + wn_off + n * 8 + tid * 2;
              if constexpr (Mode == Fc2Mode::Fp32Atomic) {
                atomicAdd(fp32_dst + t1 * H + c0, fin[m][n][2] * w1);
                atomicAdd(fp32_dst + t1 * H + c0 + 1, fin[m][n][3] * w1);
              } else {
                __nv_bfloat162 v2 = __floats2bfloat162_rn(fin[m][n][2] * w1, fin[m][n][3] * w1);
                ptx::red_add_bf16x2(reinterpret_cast<__nv_bfloat162*>(bf16_dst + t1 * H + c0), v2);
              }
            }
          }
        }
      }
    }
  }
}

// Deterministic FP32 top-k reduction (vectorized 8 BF16/thread via uint4 when 16B-aligned;
// writes exact 0.0 for tokens with 0 local experts).
__global__ void det_reduce_fp32_kernel(const __nv_bfloat16* __restrict__ fc2_out,
                                       const int32_t* __restrict__ inverse_map,
                                       const float* __restrict__ topk_weights,
                                       __nv_bfloat16* __restrict__ out, int64_t T, int64_t H,
                                       int32_t top_k, bool apply_w_on_input) {
  int64_t t = blockIdx.x;
  if (t >= T) return;
  const bool aligned16 = (((reinterpret_cast<uintptr_t>(out) |
                            reinterpret_cast<uintptr_t>(fc2_out)) & 15u) == 0u);
  if (aligned16) {
    int64_t h8 = H / 8;
    for (int64_t c8 = threadIdx.x; c8 < h8; c8 += blockDim.x) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int j = 0; j < top_k; ++j) {
        int32_t p = __ldg(&inverse_map[t * top_k + j]);
        if (p >= 0) {
          float w = apply_w_on_input ? 1.0f : __ldg(&topk_weights[t * top_k + j]);
          uint4 raw = reinterpret_cast<const uint4*>(fc2_out + static_cast<int64_t>(p) * H)[c8];
          __nv_bfloat162 b[4];
          memcpy(b, &raw, 16);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            float2 fv = __bfloat1622float2(b[q]);
            acc[q * 2 + 0] = fmaf(fv.x, w, acc[q * 2 + 0]);
            acc[q * 2 + 1] = fmaf(fv.y, w, acc[q * 2 + 1]);
          }
        }
      }
      __nv_bfloat162 bo[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) bo[q] = __floats2bfloat162_rn(acc[q * 2 + 0], acc[q * 2 + 1]);
      uint4 out_raw;
      memcpy(&out_raw, bo, 16);
      reinterpret_cast<uint4*>(out + t * H)[c8] = out_raw;
    }
    return;
  }
  int64_t h2 = H / 2;
  for (int64_t c2 = threadIdx.x; c2 < h2; c2 += blockDim.x) {
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = 0; j < top_k; ++j) {
      int32_t p = __ldg(&inverse_map[t * top_k + j]);
      if (p >= 0) {
        float w = apply_w_on_input ? 1.0f : __ldg(&topk_weights[t * top_k + j]);
        float2 fv = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162*>(fc2_out + static_cast<int64_t>(p) * H)[c2]);
        acc0 = fmaf(fv.x, w, acc0);
        acc1 = fmaf(fv.y, w, acc1);
      }
    }
    reinterpret_cast<__nv_bfloat162*>(out + t * H)[c2] = __floats2bfloat162_rn(acc0, acc1);
  }
}

// Cast FP32 scratch [T, H] -> BF16 out [T, H] (for fp32_atomic mode).
__global__ void cast_fp32_to_bf16_kernel(const float* __restrict__ src,
                                         __nv_bfloat16* __restrict__ dst, int64_t n_pairs) {
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_pairs) return;
  float2 v = reinterpret_cast<const float2*>(src)[i];
  reinterpret_cast<__nv_bfloat162*>(dst)[i] = __floats2bfloat162_rn(v.x, v.y);
}

using Fc2Cfg128 = Fp8TileConfig<128, 128, 128, 3, 4, 2>;
using Fc2Cfg64 = Fp8TileConfig<64, 128, 128, 4, 4, 2>;
using Fc2Cfg32 = Fp8TileConfig<32, 128, 128, 4, 2, 4>;
using Fc2Cfg16 = Fp8TileConfig<16, 128, 128, 5, 1, 8>;

template <typename Cfg, int Tag>
Status launch_fc1(const void* a1_q, const void* w1, const float* sa, int64_t as_sm, int64_t as_sk,
                  const float* sw1, int64_t bs_se, int64_t bs_sn, int64_t bs_sk,
                  const int32_t* m_offsets, const int32_t* token_map, const float* token_weights,
                  int64_t E, int64_t M_cap, int64_t top_k, int64_t H, int64_t I, bool up_gate,
                  bool scale_rw_in_fc1, float eps, uint8_t* q1, float* sf1,
                  const DeviceProps& props, cudaStream_t stream) {
  CUtensorMap desc_w1{};
  Status s = make_tma_desc_3d_fp8(&desc_w1, w1, E, 2 * I, H, 1, Cfg::BN_OUT, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  s = ensure_optin_smem_moe<decltype(&fc1_swiglu_quant_kernel<Cfg>), Tag>(
      fc1_swiglu_quant_kernel<Cfg>, Cfg::kSmemBytes, props.device_id);
  if (s != Status::Ok) return s;
  fc1_swiglu_quant_kernel<Cfg><<<props.sm_count, Cfg::THREADS, Cfg::kSmemBytes, stream>>>(
      desc_w1, static_cast<const uint8_t*>(a1_q), sa, as_sm, as_sk, sw1, bs_se, bs_sn, bs_sk,
      m_offsets, token_map, token_weights, static_cast<int>(E), static_cast<int>(M_cap),
      static_cast<int>(top_k), H, I, up_gate, scale_rw_in_fc1, eps, q1, sf1, props.sm_count,
      props.l2_bytes);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

Status launch_fc1_b(const void* a1_q, const void* w1, const float* sa, int64_t as_sm, int64_t as_sk,
                    const float* sw1, int64_t bs_se, int64_t bs_sn, int64_t bs_sk,
                    const int32_t* m_offsets, const int32_t* token_map, const float* token_weights,
                    int64_t E, int64_t M_cap, int64_t top_k, int64_t H, int64_t I, bool up_gate,
                    bool scale_rw_in_fc1, float eps, uint8_t* q1, float* sf1,
                    const DeviceProps& props, cudaStream_t stream) {
  constexpr size_t kSmem = 99968;
  CUtensorMap desc_w1{};
  Status s = make_tma_desc_3d_fp8(&desc_w1, w1, E, 2 * I, H, 1, 64, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  if (s != Status::Ok) return s;
  s = ensure_optin_smem_moe<decltype(&fc1_b_swiglu_quant_kernel), 105>(
      fc1_b_swiglu_quant_kernel, kSmem, props.device_id);
  if (s != Status::Ok) return s;
  fc1_b_swiglu_quant_kernel<<<props.sm_count, 384, kSmem, stream>>>(
      desc_w1, static_cast<const uint8_t*>(a1_q), sa, as_sm, as_sk, sw1, bs_se, bs_sn, bs_sk,
      m_offsets, token_map, token_weights, static_cast<int>(E), static_cast<int>(M_cap),
      static_cast<int>(top_k), H, I, up_gate, scale_rw_in_fc1, eps, q1, sf1, props.sm_count,
      props.l2_bytes);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

template <typename Cfg, Fc2Mode Mode, int Tag>
Status launch_fc2(const uint8_t* q1, const void* w2, const float* sf1, int64_t ib_cnt,
                  const float* sw2, int64_t bs_se, int64_t bs_sn, int64_t bs_sk,
                  const int32_t* m_offsets, const int32_t* token_map, const float* token_weights,
                  int64_t E, int64_t M_cap, int64_t top_k, int64_t H, int64_t I, bool apply_w,
                  __nv_bfloat16* bf16_dst, float* fp32_dst, const DeviceProps& props,
                  cudaStream_t stream) {
  CUtensorMap desc_q1, desc_w2;
  Status s = make_tma_desc_2d_fp8(&desc_q1, q1, M_cap, I, Cfg::BM, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  s = make_tma_desc_3d_fp8(&desc_w2, w2, E, H, I, 1, Cfg::BN, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  s = ensure_optin_smem_moe<decltype(&fc2_grouped_finalize_kernel<Cfg, Mode>), Tag>(
      fc2_grouped_finalize_kernel<Cfg, Mode>, Cfg::kSmemBytes, props.device_id);
  if (s != Status::Ok) return s;
  fc2_grouped_finalize_kernel<Cfg, Mode><<<props.sm_count, Cfg::THREADS, Cfg::kSmemBytes, stream>>>(
      desc_q1, desc_w2, sf1, ib_cnt, sw2, bs_se, bs_sn, bs_sk, m_offsets, token_map, token_weights,
      static_cast<int>(E), static_cast<int>(M_cap), static_cast<int>(top_k), H, I, apply_w,
      bf16_dst, fp32_dst, props.sm_count, props.l2_bytes);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

template <Fc2Mode Mode, int BaseTag>
Status dispatch_fc2_bm(int bm, const uint8_t* q1, const void* w2, const float* sf1, int64_t ib_cnt,
                       const float* sw2, int64_t bs_se, int64_t bs_sn, int64_t bs_sk,
                       const int32_t* m_offsets, const int32_t* token_map,
                       const float* token_weights, int64_t E, int64_t M_cap, int64_t top_k,
                       int64_t H, int64_t I, bool apply_w, __nv_bfloat16* bf16_dst, float* fp32_dst,
                       const DeviceProps& props, cudaStream_t stream) {
  if (bm == 128)
    return launch_fc2<Fc2Cfg128, Mode, BaseTag + 0>(q1, w2, sf1, ib_cnt, sw2, bs_se, bs_sn, bs_sk,
                                                    m_offsets, token_map, token_weights, E, M_cap,
                                                    top_k, H, I, apply_w, bf16_dst, fp32_dst, props,
                                                    stream);
  if (bm == 64)
    return launch_fc2<Fc2Cfg64, Mode, BaseTag + 1>(q1, w2, sf1, ib_cnt, sw2, bs_se, bs_sn, bs_sk,
                                                   m_offsets, token_map, token_weights, E, M_cap,
                                                   top_k, H, I, apply_w, bf16_dst, fp32_dst, props,
                                                   stream);
  if (bm == 32)
    return launch_fc2<Fc2Cfg32, Mode, BaseTag + 2>(q1, w2, sf1, ib_cnt, sw2, bs_se, bs_sn, bs_sk,
                                                   m_offsets, token_map, token_weights, E, M_cap,
                                                   top_k, H, I, apply_w, bf16_dst, fp32_dst, props,
                                                   stream);
  return launch_fc2<Fc2Cfg16, Mode, BaseTag + 3>(q1, w2, sf1, ib_cnt, sw2, bs_se, bs_sn, bs_sk,
                                                 m_offsets, token_map, token_weights, E, M_cap,
                                                 top_k, H, I, apply_w, bf16_dst, fp32_dst, props,
                                                 stream);
}

int pick_bm_moe(int64_t avg_m, TilePolicy pol) {
  switch (pol) {
    case TilePolicy::Static128: return 128;
    case TilePolicy::Static64: return 64;
    case TilePolicy::Static32: return 32;
    case TilePolicy::Static16: return 16;
    default:
      if (avg_m <= 16) return 16;
      if (avg_m <= 32) return 32;
      if (avg_m <= 64) return 64;
      return 128;
  }
}

}  // namespace

Status fused_moe_fp8(const FusedMoEParams& p, cudaStream_t stream) {
  auto check_ce = [](cudaError_t ce) -> Status {
    if (ce != cudaSuccess) {
      set_last_error(cudaGetErrorString(ce));
      return Status::CudaError;
    }
    return Status::Ok;
  };
  constexpr int64_t kI32Max = std::numeric_limits<int32_t>::max();
  if (p.T < 0 || p.E_local < 0 || p.top_k <= 0 || p.H <= 0 || p.I <= 0 || (p.H % 128) != 0 ||
      (p.I % 128) != 0) {
    set_last_error("fused_moe_fp8: require T>=0, E_local>=0, top_k>0, H%128==0, I%128==0");
    return Status::InvalidAlignment;
  }
  if (p.local_expert_offset < 0 || p.local_expert_offset > kI32Max || p.E_local >= kI32Max ||
      p.top_k > kI32Max || p.H > kI32Max || p.I > kI32Max / 2 ||
      (p.T > 0 && (p.top_k > kI32Max / p.T ||
                   p.H > std::numeric_limits<int64_t>::max() / p.T))) {
    set_last_error("fused_moe_fp8: dimension or local_expert_offset exceeds int32/int64 bounds");
    return Status::InvalidArgument;
  }
  if (!std::isfinite(p.a_scale_eps) || p.a_scale_eps < 0.0f) {
    set_last_error("fused_moe_fp8: a_scale_eps must be finite and >= 0");
    return Status::InvalidArgument;
  }
  if (p.apply_router_weight_on_input && p.top_k != 1) {
    set_last_error("fused_moe_fp8: apply_router_weight_on_input=True requires top_k == 1");
    return Status::InvalidArgument;
  }
  if (p.tile_policy == TilePolicy::RampRt || p.tile_policy == TilePolicy::TwoBucket ||
      p.tile_policy == TilePolicy::HeteroL2) {
    set_last_error("fused_moe_fp8: dynamic tile_policy not enabled per Gate G3 parsimony ruling (use auto/static_*)");
    return Status::UnsupportedPolicy;
  }

  // Resolve effective reduction mode
  ReductionMode rmode = p.reduction_mode;
  if (p.deterministic) {
    if (rmode == ReductionMode::Auto) rmode = ReductionMode::Fp32Det;
    if (rmode != ReductionMode::Fp32Det) {
      set_last_error("fused_moe_fp8: deterministic=True only supports reduction_mode='auto' or 'fp32_det'");
      return Status::InvalidArgument;
    }
  } else {
    if (rmode == ReductionMode::Auto) rmode = ReductionMode::Fp32Atomic;
    if (rmode != ReductionMode::Fp32Det && rmode != ReductionMode::Fp32Atomic &&
        rmode != ReductionMode::Bf16Atomic) {
      set_last_error("fused_moe_fp8: unsupported reduction_mode");
      return Status::InvalidArgument;
    }
  }

  if (p.T == 0) {
    if (!p.do_finalize) {
      if (!p.out_m_offsets) {
        set_last_error("fused_moe_fp8: out_m_offsets must be non-null when do_finalize=False");
        return Status::InvalidArgument;
      }
      return check_ce(cudaMemsetAsync(
          p.out_m_offsets, 0, static_cast<size_t>(p.E_local + 1) * sizeof(int32_t), stream));
    }
    return Status::Ok;
  }
  if (p.E_local == 0) {
    if (p.do_finalize) {
      if (!p.out) {
        set_last_error("fused_moe_fp8: out must be non-null");
        return Status::InvalidArgument;
      }
      return check_ce(cudaMemsetAsync(
          p.out, 0, static_cast<size_t>(p.T * p.H) * sizeof(__nv_bfloat16), stream));
    }
    if (!p.out_m_offsets) {
      set_last_error("fused_moe_fp8: out_m_offsets must be non-null when do_finalize=False");
      return Status::InvalidArgument;
    }
    return check_ce(cudaMemsetAsync(p.out_m_offsets, 0, sizeof(int32_t), stream));
  }

  if (!p.hidden_states || !p.w1 || !p.w2 || !p.w1_scale || !p.w2_scale || !p.topk_ids ||
      !p.topk_weights || !p.out || (p.input_is_fp8 && !p.a1_scale) ||
      (!p.do_finalize && (!p.out_token_map || !p.out_m_offsets))) {
    set_last_error("fused_moe_fp8: required pointer argument is null");
    return Status::InvalidArgument;
  }
  const uintptr_t x_align = p.input_is_fp8 ? 15u : 3u;
  if ((reinterpret_cast<uintptr_t>(p.hidden_states) & x_align) != 0u) {
    set_last_error("fused_moe_fp8: hidden_states must be 16B-aligned (FP8) or 4B-aligned (BF16)");
    return Status::InvalidAlignment;
  }

  const bool need_fp32_scratch = (p.do_finalize && rmode == ReductionMode::Fp32Atomic);
  const size_t need_ws =
      moe_workspace_bytes(p.T, p.E_local, p.top_k, p.H, p.I, need_fp32_scratch, p.input_is_fp8);
  if (!p.workspace || p.workspace_bytes < need_ws) {
    set_last_error("fused_moe_fp8: insufficient workspace");
    return Status::InsufficientWorkspace;
  }
  if ((reinterpret_cast<uintptr_t>(p.workspace) & 15u) != 0u) {
    set_last_error("fused_moe_fp8: workspace base pointer must be 16-byte aligned");
    return Status::InvalidAlignment;
  }

  auto props = get_device_props(-1);
  if (props.cc_major != 12) {
    set_last_error("fused_moe_fp8: requires SM12x (CC 12.x)");
    return Status::UnsupportedArch;
  }

  const int64_t M_cap = p.T * p.top_k;
  const int64_t M_pad4 = (M_cap + 3) / 4 * 4;
  const int64_t hb_cnt = p.H / 128;
  const int64_t ib_cnt = p.I / 128;

  // Partition workspace matching moe_workspace_bytes() order
  auto* base = static_cast<uint8_t*>(p.workspace);
  size_t off = 0;
  auto alloc = [&](size_t bytes) -> void* {
    void* ptr = base + off;
    off += align_up(bytes);
    return ptr;
  };

  const void* a1_q = p.hidden_states;
  const float* a1_sf = p.a1_scale;
  int64_t a1s_sm = p.a1s_stride_m;
  int64_t a1s_sk = p.a1s_stride_k;
  uint8_t* aq_buf = nullptr;
  float* sf_buf = nullptr;
  if (!p.input_is_fp8) {
    aq_buf = static_cast<uint8_t*>(alloc(static_cast<size_t>(p.T * p.H)));
    sf_buf = static_cast<float*>(alloc(static_cast<size_t>(p.T * hb_cnt) * sizeof(float)));
    a1_q = aq_buf;
    a1_sf = sf_buf;
    a1s_sm = hb_cnt;
    a1s_sk = 1;
  }

  auto* ws_m_offsets = static_cast<int32_t*>(alloc(static_cast<size_t>(p.E_local + 1) * sizeof(int32_t)));
  auto* cursors = static_cast<int32_t*>(alloc(static_cast<size_t>(p.E_local + 1) * sizeof(int32_t)));
  auto* ws_token_map = static_cast<int32_t*>(alloc(static_cast<size_t>(M_cap) * sizeof(int32_t)));
  auto* token_weights = static_cast<float*>(alloc(static_cast<size_t>(M_cap) * sizeof(float)));
  auto* inverse_map = static_cast<int32_t*>(alloc(static_cast<size_t>(M_cap) * sizeof(int32_t)));
  auto* q1 = static_cast<uint8_t*>(alloc(static_cast<size_t>(M_cap * p.I)));
  auto* sf1 = static_cast<float*>(alloc(static_cast<size_t>(M_pad4 * ib_cnt) * sizeof(float)));
  auto* ws_fc2_out = static_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(M_cap * p.H) * sizeof(__nv_bfloat16)));
  float* fp32_acc = need_fp32_scratch
                        ? static_cast<float*>(alloc(static_cast<size_t>(p.T * p.H) * sizeof(float)))
                        : nullptr;

  int32_t* m_offsets = (!p.do_finalize && p.out_m_offsets) ? p.out_m_offsets : ws_m_offsets;
  int32_t* token_map = (!p.do_finalize && p.out_token_map) ? p.out_token_map : ws_token_map;
  int32_t* inv_ptr = (p.do_finalize && rmode == ReductionMode::Fp32Det) ? inverse_map : nullptr;

  // Stage 0: Quantization + Routing (fused single launch for small BF16 batches)
  if (!p.input_is_fp8 && M_cap <= 1024 && p.E_local <= 1024) {
    int64_t total_warps = p.T * hb_cnt;
    int q_grid = static_cast<int>((total_warps + 7) / 8);
    quant_and_route_small_kernel<<<1 + q_grid, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(p.hidden_states), aq_buf, sf_buf, p.topk_ids,
        p.topk_weights, p.T, p.H, p.a_scale_eps, p.apply_router_weight_on_input,
        static_cast<int32_t>(M_cap), static_cast<int32_t>(p.E_local),
        static_cast<int32_t>(p.local_expert_offset), m_offsets, token_map, token_weights, inv_ptr);
  } else {
    if (!p.input_is_fp8) {
      int64_t total_warps = p.T * hb_cnt;
      int grid = static_cast<int>((total_warps + 7) / 8);
      quant_1x128_bf16_kernel<<<grid, 256, 0, stream>>>(
          static_cast<const __nv_bfloat16*>(p.hidden_states), aq_buf, sf_buf, p.topk_weights, p.T,
          p.H, p.a_scale_eps, p.apply_router_weight_on_input);
    }
    if (M_cap <= 1024 && p.E_local <= 1024) {
      route_small_kernel<<<1, 256, 0, stream>>>(
          p.topk_ids, p.topk_weights, static_cast<int32_t>(M_cap), static_cast<int32_t>(p.E_local),
          static_cast<int32_t>(p.local_expert_offset), m_offsets, token_map, token_weights, inv_ptr);
    } else {
      int g_e = static_cast<int>((p.E_local + 1 + 255) / 256);
      int g_m = static_cast<int>((M_cap + 255) / 256);
      route_zero_cursors_kernel<<<g_e, 256, 0, stream>>>(cursors, static_cast<int32_t>(p.E_local));
      route_hist_kernel<<<g_m, 256, 0, stream>>>(p.topk_ids, M_cap, static_cast<int32_t>(p.E_local),
                                                 static_cast<int32_t>(p.local_expert_offset), cursors,
                                                 inv_ptr);
      route_prefix_kernel<<<1, 32, 0, stream>>>(cursors, m_offsets, static_cast<int32_t>(p.E_local));
      route_scatter_kernel<<<g_m, 256, 0, stream>>>(
          p.topk_ids, p.topk_weights, M_cap, static_cast<int32_t>(p.E_local),
          static_cast<int32_t>(p.local_expert_offset), cursors, token_map, token_weights, inv_ptr);
    }
  }

  // Check Stage 0 launches and zero atomic reduction destination if needed
  Status st0 = check_ce(cudaGetLastError());
  if (st0 != Status::Ok) return st0;
  if (p.do_finalize && rmode == ReductionMode::Fp32Atomic) {
    st0 = check_ce(cudaMemsetAsync(fp32_acc, 0, static_cast<size_t>(p.T * p.H) * sizeof(float), stream));
    if (st0 != Status::Ok) return st0;
  } else if (p.do_finalize && rmode == ReductionMode::Bf16Atomic) {
    st0 = check_ce(cudaMemsetAsync(p.out, 0, static_cast<size_t>(p.T * p.H) * sizeof(__nv_bfloat16), stream));
    if (st0 != Status::Ok) return st0;
  }

  // Stage 1: FC1 + SwiGLU + 1x128 FP8 quant
  const int64_t w1_nb = 2 * ib_cnt;
  const int64_t w1s_se = w1_nb * hb_cnt;
  const int64_t w1s_sn = (p.w_scale_layout == BScaleLayout::NK) ? hb_cnt : 1;
  const int64_t w1s_sk = (p.w_scale_layout == BScaleLayout::NK) ? 1 : w1_nb;
  const bool up_gate = (p.w1_order == W1Order::UpGate);
  const bool scale_rw_in_fc1 = (p.input_is_fp8 && p.apply_router_weight_on_input);
  const int bm = pick_bm_moe(M_cap / p.E_local, p.tile_policy);
  // FC1-B (128x64x128 s=3) halves W1 reads vs BM=64 but reloads a1_q twice per 128-col output block;
  // under Auto, when a1_q exceeds 75% of L2, use FC1-A (64x128x64 s=4) to avoid L2 thrashing.
  // Explicit Static128 still honors FC1-B so callers/ablations can force BM=128.
  const bool a1_fits_l2 = (p.T * p.H <= static_cast<int64_t>(props.l2_bytes) * 3 / 4);
  Status st = Status::Ok;
  if (bm >= 128 && (p.tile_policy != TilePolicy::Auto || a1_fits_l2)) {
    st = launch_fc1_b(a1_q, p.w1, a1_sf, a1s_sm, a1s_sk, p.w1_scale, w1s_se, w1s_sn, w1s_sk,
                      m_offsets, token_map, token_weights, p.E_local, M_cap, p.top_k, p.H, p.I,
                      up_gate, scale_rw_in_fc1, p.a_scale_eps, q1, sf1, props, stream);
  } else if (bm >= 64) {
    st = launch_fc1<Fc1Cfg64, 101>(a1_q, p.w1, a1_sf, a1s_sm, a1s_sk, p.w1_scale, w1s_se, w1s_sn,
                                   w1s_sk, m_offsets, token_map, token_weights, p.E_local, M_cap,
                                   p.top_k, p.H, p.I, up_gate, scale_rw_in_fc1, p.a_scale_eps, q1,
                                   sf1, props, stream);
  } else if (bm == 32) {
    st = launch_fc1<Fc1Cfg32, 102>(a1_q, p.w1, a1_sf, a1s_sm, a1s_sk, p.w1_scale, w1s_se, w1s_sn,
                                   w1s_sk, m_offsets, token_map, token_weights, p.E_local, M_cap,
                                   p.top_k, p.H, p.I, up_gate, scale_rw_in_fc1, p.a_scale_eps, q1,
                                   sf1, props, stream);
  } else {
    st = launch_fc1<Fc1Cfg16, 103>(a1_q, p.w1, a1_sf, a1s_sm, a1s_sk, p.w1_scale, w1s_se, w1s_sn,
                                   w1s_sk, m_offsets, token_map, token_weights, p.E_local, M_cap,
                                   p.top_k, p.H, p.I, up_gate, scale_rw_in_fc1, p.a_scale_eps, q1,
                                   sf1, props, stream);
  }
  if (st != Status::Ok) return st;

  // Stage 2: FC2 + finalize
  const int64_t w2s_se = hb_cnt * ib_cnt;
  const int64_t w2s_sn = (p.w_scale_layout == BScaleLayout::NK) ? ib_cnt : 1;
  const int64_t w2s_sk = (p.w_scale_layout == BScaleLayout::NK) ? 1 : hb_cnt;

  if (!p.do_finalize) {
    return dispatch_fc2_bm<Fc2Mode::WriteBf16, 200>(
        bm, q1, p.w2, sf1, ib_cnt, p.w2_scale, w2s_se, w2s_sn, w2s_sk, m_offsets, token_map,
        token_weights, p.E_local, M_cap, p.top_k, p.H, p.I, p.apply_router_weight_on_input,
        static_cast<__nv_bfloat16*>(p.out), nullptr, props, stream);
  }

  if (rmode == ReductionMode::Fp32Det) {
    st = dispatch_fc2_bm<Fc2Mode::WriteBf16, 200>(
        bm, q1, p.w2, sf1, ib_cnt, p.w2_scale, w2s_se, w2s_sn, w2s_sk, m_offsets, token_map,
        token_weights, p.E_local, M_cap, p.top_k, p.H, p.I, p.apply_router_weight_on_input,
        ws_fc2_out, nullptr, props, stream);
    if (st != Status::Ok) return st;
    int r_thr = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(32, p.H / 2)));
    det_reduce_fp32_kernel<<<static_cast<int>(p.T), r_thr, 0, stream>>>(
        ws_fc2_out, inverse_map, p.topk_weights, static_cast<__nv_bfloat16*>(p.out), p.T, p.H,
        static_cast<int32_t>(p.top_k), p.apply_router_weight_on_input);
  } else if (rmode == ReductionMode::Fp32Atomic) {
    st = dispatch_fc2_bm<Fc2Mode::Fp32Atomic, 210>(
        bm, q1, p.w2, sf1, ib_cnt, p.w2_scale, w2s_se, w2s_sn, w2s_sk, m_offsets, token_map,
        token_weights, p.E_local, M_cap, p.top_k, p.H, p.I, p.apply_router_weight_on_input, nullptr,
        fp32_acc, props, stream);
    if (st != Status::Ok) return st;
    int64_t n_pairs = (p.T * p.H) / 2;
    int g_c = static_cast<int>((n_pairs + 255) / 256);
    cast_fp32_to_bf16_kernel<<<g_c, 256, 0, stream>>>(
        fp32_acc, static_cast<__nv_bfloat16*>(p.out), n_pairs);
  } else {
    st = dispatch_fc2_bm<Fc2Mode::Bf16Atomic, 220>(
        bm, q1, p.w2, sf1, ib_cnt, p.w2_scale, w2s_se, w2s_sn, w2s_sk, m_offsets, token_map,
        token_weights, p.E_local, M_cap, p.top_k, p.H, p.I, p.apply_router_weight_on_input,
        static_cast<__nv_bfloat16*>(p.out), nullptr, props, stream);
    if (st != Status::Ok) return st;
  }

  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

}  // namespace hypergemm
