#include "hypergemm/hypergemm.h"
#include "kernels/mainloop_fp8_sm120.cuh"
#ifdef HYPERGEMM_ENABLE_ALL_SCHEDULERS
#include "kernels/scheduler_sm120.cuh"
#endif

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
grouped_contiguous_static_kernel(const __grid_constant__ CUtensorMap desc_a,
                                 const __grid_constant__ CUtensorMap desc_b,
                                 const float* __restrict__ SA, int64_t as_sm, int64_t as_sk,
                                 const float* __restrict__ SB, int64_t bs_se, int64_t bs_sn,
                                 int64_t bs_sk, const int32_t* __restrict__ m_offsets, int E,
                                 int M_cap, int64_t N, int64_t K, OutT* __restrict__ D,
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

  const int num_n_tiles = static_cast<int>(N / Cfg::BN);
  const int k_tiles = static_cast<int>(K / Cfg::BK);

  // Monotonic per-CTA scan over immutable m_offsets (zero CPU sync, CUDA Graph safe).
  auto advance_to_tile = [&](int tidx, int& cur_e, int& prefix, int& r_s, int& r_e, int& e_mt,
                             int& group_m, int& mt, int& nt) -> bool {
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
          group_m = swz::choose_group_m(e_mt, num_n_tiles, Cfg::BM, Cfg::BN, static_cast<int>(K),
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
      StageState prod{0, 1};
      int cur_e = 0, prefix = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 1;
      for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
        int mt, nt;
        if (!advance_to_tile(tidx, cur_e, prefix, r_s, r_e, e_mt, group_m, mt, nt)) break;
        int32_t m0 = r_s + mt * Cfg::BM;
        int32_t n0 = nt * Cfg::BN;
        for (int kt = 0; kt < k_tiles; ++kt) {
          int st = prod.stage;
          ptx::mbarrier_wait_parity(&empty_bar[st], prod.phase);
          int32_t k0 = kt * Cfg::BK;
          ptx::mbarrier_arrive_expect_tx(&full_bar[st], Cfg::kStageBytes);
          ptx::tma_load_2d(smem_a + st * Cfg::kStageABytes, &desc_a, k0, m0, &full_bar[st],
                           ptx::kCacheNormal);
          ptx::tma_load_3d(smem_b + st * Cfg::kStageBBytes, &desc_b, k0, n0, cur_e, &full_bar[st],
                           ptx::kCacheNormal);
          prod.advance<Cfg::STAGES>();
        }
      }
    }
  } else {
    ptx::wg_reg_alloc<232>();
    const int warp_m = warp_idx / Cfg::N_WARPS;
    const int warp_n = warp_idx % Cfg::N_WARPS;
    const uint32_t smem_a_base = ptx::smem_u32(smem_a);
    const uint32_t smem_b_base = ptx::smem_u32(smem_b);
    StageState cons{0, 0};
    float fin[Cfg::MA][Cfg::NA][4];

    int cur_e = 0, prefix = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 1;
    for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
      int mt, nt;
      if (!advance_to_tile(tidx, cur_e, prefix, r_s, r_e, e_mt, group_m, mt, nt)) break;
      int64_t row_base = static_cast<int64_t>(r_s) + static_cast<int64_t>(mt) * Cfg::BM;
      int64_t row_end = static_cast<int64_t>(r_e);
      int64_t n_base = static_cast<int64_t>(nt) * Cfg::BN;
      int64_t nb = n_base / 128;

      consume_k_loop<Cfg>(fin, smem_a_base, smem_b_base, full_bar, empty_bar, cons, SA, as_sm,
                          as_sk, row_base, row_end, SB + cur_e * bs_se + nb * bs_sn, bs_sk,
                          static_cast<int>(K), warp_m, warp_n, lane);
      store_epilogue_direct<Cfg, OutT>(fin, D, row_base, row_end, n_base, N, warp_m, warp_n, lane);
    }
  }
}

template <typename Cfg, typename OutT>
__global__ void __launch_bounds__(Cfg::THREADS, 1)
grouped_masked_kernel(const __grid_constant__ CUtensorMap desc_a,
                      const __grid_constant__ CUtensorMap desc_b,
                      const float* __restrict__ SA, int64_t as_se, int64_t as_sm, int64_t as_sk,
                      const float* __restrict__ SB, int64_t bs_se, int64_t bs_sn, int64_t bs_sk,
                      const int32_t* __restrict__ masked_m, int E, int64_t max_M, int64_t N,
                      int64_t K, OutT* __restrict__ D, int sm_count, int l2_bytes) {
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

  const int num_n_tiles = static_cast<int>(N / Cfg::BN);
  const int k_tiles = static_cast<int>(K / Cfg::BK);

  auto advance_to_tile = [&](int tidx, int& cur_e, int& prefix, int& m_cnt, int& e_mt,
                             int& group_m, int& mt, int& nt) -> bool {
    while (cur_e < E) {
      if (e_mt < 0) {
        m_cnt = __ldg(&masked_m[cur_e]);
        if (m_cnt < 0) m_cnt = 0;
        if (m_cnt > static_cast<int>(max_M)) m_cnt = static_cast<int>(max_M);
        e_mt = (m_cnt > 0) ? ((m_cnt + Cfg::BM - 1) / Cfg::BM) : 0;
        group_m = 0;
      }
      int e_tiles = e_mt * num_n_tiles;
      if (tidx < prefix + e_tiles) {
        if (group_m == 0) {
          group_m = swz::choose_group_m(e_mt, num_n_tiles, Cfg::BM, Cfg::BN, static_cast<int>(K),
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
      StageState prod{0, 1};
      int cur_e = 0, prefix = 0, m_cnt = 0, e_mt = -1, group_m = 1;
      for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
        int mt, nt;
        if (!advance_to_tile(tidx, cur_e, prefix, m_cnt, e_mt, group_m, mt, nt)) break;
        int32_t m0 = mt * Cfg::BM;
        int32_t n0 = nt * Cfg::BN;
        for (int kt = 0; kt < k_tiles; ++kt) {
          int st = prod.stage;
          ptx::mbarrier_wait_parity(&empty_bar[st], prod.phase);
          int32_t k0 = kt * Cfg::BK;
          ptx::mbarrier_arrive_expect_tx(&full_bar[st], Cfg::kStageBytes);
          ptx::tma_load_3d(smem_a + st * Cfg::kStageABytes, &desc_a, k0, m0, cur_e, &full_bar[st],
                           ptx::kCacheNormal);
          ptx::tma_load_3d(smem_b + st * Cfg::kStageBBytes, &desc_b, k0, n0, cur_e, &full_bar[st],
                           ptx::kCacheNormal);
          prod.advance<Cfg::STAGES>();
        }
      }
    }
  } else {
    ptx::wg_reg_alloc<232>();
    const int warp_m = warp_idx / Cfg::N_WARPS;
    const int warp_n = warp_idx % Cfg::N_WARPS;
    const uint32_t smem_a_base = ptx::smem_u32(smem_a);
    const uint32_t smem_b_base = ptx::smem_u32(smem_b);
    StageState cons{0, 0};
    float fin[Cfg::MA][Cfg::NA][4];

    int cur_e = 0, prefix = 0, m_cnt = 0, e_mt = -1, group_m = 1;
    for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
      int mt, nt;
      if (!advance_to_tile(tidx, cur_e, prefix, m_cnt, e_mt, group_m, mt, nt)) break;
      int64_t row_base = static_cast<int64_t>(mt) * Cfg::BM;
      int64_t row_end = static_cast<int64_t>(m_cnt);
      int64_t n_base = static_cast<int64_t>(nt) * Cfg::BN;
      int64_t nb = n_base / 128;

      consume_k_loop<Cfg>(fin, smem_a_base, smem_b_base, full_bar, empty_bar, cons,
                          SA + cur_e * as_se, as_sm, as_sk, row_base, row_end,
                          SB + cur_e * bs_se + nb * bs_sn, bs_sk, static_cast<int>(K), warp_m,
                          warp_n, lane);
      store_epilogue_direct<Cfg, OutT>(fin, D + static_cast<int64_t>(cur_e) * max_M * N, row_base,
                                       row_end, n_base, N, warp_m, warp_n, lane);
    }
  }
}

using Cfg128 = Fp8TileConfig<128, 128, 128, 3, 4, 2>;
using Cfg64 = Fp8TileConfig<64, 128, 128, 4, 4, 2>;
using Cfg32 = Fp8TileConfig<32, 128, 128, 4, 2, 4>;
using Cfg16 = Fp8TileConfig<16, 128, 128, 5, 1, 8>;

template <typename Cfg, typename OutT, int Tag, typename KernelT>
Status ensure_optin_smem(KernelT kernel, size_t smem_bytes, int dev) {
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

template <typename Cfg, typename OutT>
Status launch_grouped_contig(const void* a, const void* b, const float* sa, int64_t as_sm,
                             int64_t as_sk, const float* sb, int64_t bs_se, int64_t bs_sn,
                             int64_t bs_sk, const int32_t* m_offsets, int64_t E, int64_t M_cap,
                             int64_t N, int64_t K, void* out, const DeviceProps& props,
                             cudaStream_t stream) {
  CUtensorMap desc_a, desc_b;
  Status s = make_tma_desc_2d_fp8(&desc_a, a, M_cap, K, Cfg::BM, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  s = make_tma_desc_3d_fp8(&desc_b, b, E, N, K, 1, Cfg::BN, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  s = ensure_optin_smem<Cfg, OutT, 0>(grouped_contiguous_static_kernel<Cfg, OutT>, Cfg::kSmemBytes,
                                      props.device_id);
  if (s != Status::Ok) return s;

  int grid = props.sm_count;
  grouped_contiguous_static_kernel<Cfg, OutT><<<grid, Cfg::THREADS, Cfg::kSmemBytes, stream>>>(
      desc_a, desc_b, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, m_offsets, static_cast<int>(E),
      static_cast<int>(M_cap), N, K, static_cast<OutT*>(out), props.sm_count, props.l2_bytes);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

template <typename Cfg, typename OutT>
Status launch_grouped_masked(const void* a, const void* b, const float* sa, int64_t as_se,
                             int64_t as_sm, int64_t as_sk, const float* sb, int64_t bs_se,
                             int64_t bs_sn, int64_t bs_sk, const int32_t* masked_m, int64_t E,
                             int64_t max_M, int64_t N, int64_t K, void* out,
                             const DeviceProps& props, cudaStream_t stream) {
  CUtensorMap desc_a, desc_b;
  Status s = make_tma_desc_3d_fp8(&desc_a, a, E, max_M, K, 1, Cfg::BM, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  s = make_tma_desc_3d_fp8(&desc_b, b, E, N, K, 1, Cfg::BN, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  s = ensure_optin_smem<Cfg, OutT, 1>(grouped_masked_kernel<Cfg, OutT>, Cfg::kSmemBytes, props.device_id);
  if (s != Status::Ok) return s;

  int grid = props.sm_count;
  grouped_masked_kernel<Cfg, OutT><<<grid, Cfg::THREADS, Cfg::kSmemBytes, stream>>>(
      desc_a, desc_b, sa, as_se, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, masked_m,
      static_cast<int>(E), max_M, N, K, static_cast<OutT*>(out), props.sm_count, props.l2_bytes);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

template <typename OutT>
Status dispatch_contig_static(int bm, const void* a, const void* b, const float* sa, int64_t as_sm,
                              int64_t as_sk, const float* sb, int64_t bs_se, int64_t bs_sn,
                              int64_t bs_sk, const int32_t* m_offsets, int64_t E, int64_t M_cap,
                              int64_t N, int64_t K, void* out, const DeviceProps& props,
                              cudaStream_t stream) {
  if (bm == 128) return launch_grouped_contig<Cfg128, OutT>(a, b, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, m_offsets, E, M_cap, N, K, out, props, stream);
  if (bm == 64) return launch_grouped_contig<Cfg64, OutT>(a, b, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, m_offsets, E, M_cap, N, K, out, props, stream);
  if (bm == 32) return launch_grouped_contig<Cfg32, OutT>(a, b, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, m_offsets, E, M_cap, N, K, out, props, stream);
  return launch_grouped_contig<Cfg16, OutT>(a, b, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, m_offsets, E, M_cap, N, K, out, props, stream);
}

int pick_static_bm(int64_t avg_m) {
  if (avg_m <= 16) return 16;
  if (avg_m <= 32) return 32;
  if (avg_m <= 64) return 64;
  return 128;
}

#ifdef HYPERGEMM_ENABLE_ALL_SCHEDULERS

using Cfg64_s3 = Fp8TileConfig<64, 128, 128, 3, 4, 2>;
using Cfg32_s3 = Fp8TileConfig<32, 128, 128, 3, 2, 4>;

// S1 (RampRt) & S2 (TwoBucket) shared persistent kernel reading GPU-planned SortedExpert slice.
// bucket_idx == -2 => S3 pure-128 fast path (guard on hdr->has_hetero == 0 && act_e > 0).
// bucket_idx == -1 => S1 mode (guard on hdr->chosen_bm == Cfg::BM && act_e > 0, slice [0, act_e)).
// bucket_idx >= 0  => S2 mode (guard on hdr->b_cnt[bucket_idx] > 0, slice [b_off, b_off+b_cnt)).
template <typename Cfg, typename OutT, int BucketIdx>
__global__ void __launch_bounds__(Cfg::THREADS, 1)
grouped_sorted_static_kernel(const __grid_constant__ CUtensorMap desc_a,
                             const __grid_constant__ CUtensorMap desc_b,
                             const float* __restrict__ SA, int64_t as_sm, int64_t as_sk,
                             const float* __restrict__ SB, int64_t bs_se, int64_t bs_sn,
                             int64_t bs_sk, const void* __restrict__ workspace, int64_t N,
                             int64_t K, OutT* __restrict__ D) {
  const sched::SchedHeader* hdr = sched::plan_header(workspace);
  int slice_off = 0;
  int slice_cnt = 0;
  if constexpr (BucketIdx == -2) {
    if (__ldg(&hdr->has_hetero) != 0) return;
    slice_cnt = __ldg(&hdr->act_e);
    if (slice_cnt <= 0) return;
  } else if constexpr (BucketIdx == -1) {
    if (__ldg(&hdr->chosen_bm) != Cfg::BM) return;
    slice_cnt = __ldg(&hdr->act_e);
    if (slice_cnt <= 0) return;
  } else {
    slice_cnt = __ldg(&hdr->b_cnt[BucketIdx]);
    if (slice_cnt <= 0) return;
    slice_off = __ldg(&hdr->b_off[BucketIdx]);
  }
  const sched::SortedExpert* experts = sched::plan_experts(workspace) + slice_off;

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

  const int num_n_tiles = static_cast<int>(N / Cfg::BN);
  const int k_tiles = static_cast<int>(K / Cfg::BK);

  auto advance_to_tile = [&](int tidx, int& cur_i, int& prefix, int& eid, int& r_s, int& r_e,
                             int& e_mt, int& group_m, int& mt, int& nt) -> bool {
    while (cur_i < slice_cnt) {
      if (e_mt < 0) {
        eid = __ldg(&experts[cur_i].expert_id);
        r_s = __ldg(&experts[cur_i].row_start);
        r_e = r_s + __ldg(&experts[cur_i].row_count);
        e_mt = __ldg(&experts[cur_i].m_tiles);
        group_m = __ldg(&experts[cur_i].group_m);
      }
      int e_tiles = e_mt * num_n_tiles;
      if (tidx < prefix + e_tiles) {
        swz::swizzle_mn(tidx - prefix, e_mt, num_n_tiles, group_m, mt, nt);
        return true;
      }
      prefix += e_tiles;
      ++cur_i;
      e_mt = -1;
    }
    return false;
  };

  if (warp_idx >= Cfg::NUM_MATH_WARPS) {
    ptx::wg_reg_dealloc<40>();
    if (warp_idx == Cfg::NUM_MATH_WARPS && ptx::elect_one_sync()) {
      StageState prod{0, 1};
      int cur_i = 0, prefix = 0, eid = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 1;
      for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
        int mt, nt;
        if (!advance_to_tile(tidx, cur_i, prefix, eid, r_s, r_e, e_mt, group_m, mt, nt)) break;
        int32_t m0 = r_s + mt * Cfg::BM;
        int32_t n0 = nt * Cfg::BN;
        for (int kt = 0; kt < k_tiles; ++kt) {
          int st = prod.stage;
          ptx::mbarrier_wait_parity(&empty_bar[st], prod.phase);
          int32_t k0 = kt * Cfg::BK;
          ptx::mbarrier_arrive_expect_tx(&full_bar[st], Cfg::kStageBytes);
          ptx::tma_load_2d(smem_a + st * Cfg::kStageABytes, &desc_a, k0, m0, &full_bar[st],
                           ptx::kCacheNormal);
          ptx::tma_load_3d(smem_b + st * Cfg::kStageBBytes, &desc_b, k0, n0, eid, &full_bar[st],
                           ptx::kCacheNormal);
          prod.advance<Cfg::STAGES>();
        }
      }
    }
  } else {
    ptx::wg_reg_alloc<232>();
    const int warp_m = warp_idx / Cfg::N_WARPS;
    const int warp_n = warp_idx % Cfg::N_WARPS;
    const uint32_t smem_a_base = ptx::smem_u32(smem_a);
    const uint32_t smem_b_base = ptx::smem_u32(smem_b);
    StageState cons{0, 0};
    float fin[Cfg::MA][Cfg::NA][4];

    int cur_i = 0, prefix = 0, eid = 0, r_s = 0, r_e = 0, e_mt = -1, group_m = 1;
    for (int tidx = static_cast<int>(blockIdx.x);; tidx += static_cast<int>(gridDim.x)) {
      int mt, nt;
      if (!advance_to_tile(tidx, cur_i, prefix, eid, r_s, r_e, e_mt, group_m, mt, nt)) break;
      int64_t row_base = static_cast<int64_t>(r_s) + static_cast<int64_t>(mt) * Cfg::BM;
      int64_t row_end = static_cast<int64_t>(r_e);
      int64_t n_base = static_cast<int64_t>(nt) * Cfg::BN;
      int64_t nb = n_base / 128;

      consume_k_loop<Cfg>(fin, smem_a_base, smem_b_base, full_bar, empty_bar, cons, SA, as_sm,
                          as_sk, row_base, row_end, SB + eid * bs_se + nb * bs_sn, bs_sk,
                          static_cast<int>(K), warp_m, warp_n, lane);
      store_epilogue_direct<Cfg, OutT>(fin, D, row_base, row_end, n_base, N, warp_m, warp_n, lane);
    }
  }
}

// S3 (HeteroL2): single-kernel L2-co-scheduled heterogeneous tile (bulk BM=128 + tail BM=64/32).
// R3: dynamic chunked work-stealing via 4-slot SMEM task ring (prevents static modulo-36 SM skew
// when group_m divides sm_count, while chunk_size=2 for short K<=1024 halves atomic contention).
// Combined with regime-aware alt_hc/desc ordering and pure-128 fast-path guard (has_hetero==0).
struct alignas(16) HeteroTask {
  int32_t eid;
  int32_t r_s;
  int32_t r_e;
  int32_t mt;
  int32_t nt;
  int32_t mode;  // 0=128, 1=64, 2=32
  int32_t _pad[2];
};
static_assert(sizeof(HeteroTask) == 32, "HeteroTask must be 32 bytes");

constexpr int kTaskRing = 4;
constexpr size_t kS3OffTaskBars = (Cfg128::kSmemBytes + 15) & ~size_t(15);
constexpr size_t kS3OffTaskRing = (kS3OffTaskBars + kTaskRing * 2 * sizeof(uint64_t) + 15) & ~size_t(15);
constexpr size_t kS3SmemBytes = kS3OffTaskRing + kTaskRing * sizeof(HeteroTask);
static_assert(kS3SmemBytes <= 100352, "S3 SMEM exceeds SM120 dynamic limit (101376 - 1024)");

template <typename OutT>
__global__ void __launch_bounds__(Cfg128::THREADS, 1)
grouped_hetero_l2_kernel(const __grid_constant__ CUtensorMap desc_a128,
                         const __grid_constant__ CUtensorMap desc_a64,
                         const __grid_constant__ CUtensorMap desc_a32,
                         const __grid_constant__ CUtensorMap desc_b,
                         const float* __restrict__ SA, int64_t as_sm, int64_t as_sk,
                         const float* __restrict__ SB, int64_t bs_se, int64_t bs_sn,
                         int64_t bs_sk, void* __restrict__ workspace, int64_t N, int64_t K,
                         OutT* __restrict__ D) {
  sched::SchedHeader* hdr = sched::plan_header(workspace);
  if (__ldg(&hdr->has_hetero) == 0) return;
  const int act_e = __ldg(&hdr->act_e);
  const int total_tiles = __ldg(&hdr->total_tiles);
  if (act_e <= 0 || total_tiles <= 0) return;
  const int chunk = __ldg(&hdr->chunk_size);
  const sched::SortedExpert* experts = sched::plan_experts(workspace);

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem_a = smem_raw + Cfg128::kOffsetA;
  uint8_t* smem_b = smem_raw + Cfg128::kOffsetB;
  uint64_t* full_bar = reinterpret_cast<uint64_t*>(smem_raw + Cfg128::kOffsetBars);
  uint64_t* empty_bar = full_bar + Cfg128::STAGES;
  uint64_t* task_full = reinterpret_cast<uint64_t*>(smem_raw + kS3OffTaskBars);
  uint64_t* task_empty = task_full + kTaskRing;
  volatile HeteroTask* task_ring = reinterpret_cast<volatile HeteroTask*>(smem_raw + kS3OffTaskRing);

  const int warp_idx = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  if (warp_idx == 0 && ptx::elect_one_sync()) {
#pragma unroll
    for (int s = 0; s < Cfg128::STAGES; ++s) {
      ptx::mbarrier_init(&full_bar[s], 1);
      ptx::mbarrier_init(&empty_bar[s], Cfg128::NUM_MATH_WARPS);
    }
#pragma unroll
    for (int r = 0; r < kTaskRing; ++r) {
      ptx::mbarrier_init(&task_full[r], 1);
      ptx::mbarrier_init(&task_empty[r], Cfg128::NUM_MATH_WARPS);
    }
    ptx::fence_barrier_init();
  }
  __syncthreads();

  const int num_n_tiles = static_cast<int>(N / 128);
  const int k_tiles = static_cast<int>(K / 128);

  if (warp_idx >= Cfg128::NUM_MATH_WARPS) {
    ptx::wg_reg_dealloc<40>();
    if (warp_idx == Cfg128::NUM_MATH_WARPS && ptx::elect_one_sync()) {
      StageState prod{0, 1};
      int seq = 0;
      for (;;) {
        int base_t = atomicAdd(&hdr->dyn_counter, chunk);
        if (base_t >= total_tiles) {
          int slot = seq & (kTaskRing - 1);
          uint32_t eph = (static_cast<uint32_t>(seq >> 2) & 1u) ^ 1u;
          ptx::mbarrier_wait_parity(&task_empty[slot], eph);
          task_ring[slot].eid = -1;
          __threadfence_block();
          ptx::mbarrier_arrive(&task_full[slot]);
          break;
        }
        int end_t = (base_t + chunk < total_tiles) ? (base_t + chunk) : total_tiles;
        for (int tidx = base_t; tidx < end_t; ++tidx) {
          int slot = seq & (kTaskRing - 1);
          uint32_t eph = (static_cast<uint32_t>(seq >> 2) & 1u) ^ 1u;
          ptx::mbarrier_wait_parity(&task_empty[slot], eph);

          int ei = sched::find_expert_for_tile(experts, act_e, tidx);
          int eid = __ldg(&experts[ei].expert_id);
          int r_s = __ldg(&experts[ei].row_start);
          int r_c = __ldg(&experts[ei].row_count);
          int e_mt = __ldg(&experts[ei].m_tiles);
          int gm = __ldg(&experts[ei].group_m);
          int pref = __ldg(&experts[ei].tile_prefix);
          int tm = __ldg(&experts[ei].tail_mode);
          int mt, nt;
          swz::swizzle_mn(tidx - pref, e_mt, num_n_tiles, gm, mt, nt);
          int mode = (mt == e_mt - 1) ? tm : 0;

          task_ring[slot].eid = eid;
          task_ring[slot].r_s = r_s;
          task_ring[slot].r_e = r_s + r_c;
          task_ring[slot].mt = mt;
          task_ring[slot].nt = nt;
          task_ring[slot].mode = mode;
          __threadfence_block();
          ptx::mbarrier_arrive(&task_full[slot]);

          int32_t m0 = r_s + mt * 128;
          int32_t n0 = nt * 128;
          uint32_t tx_bytes =
              (mode == 0) ? (128u * 128u + 128u * 128u)
                          : ((mode == 1) ? (64u * 128u + 128u * 128u) : (32u * 128u + 128u * 128u));
          for (int kt = 0; kt < k_tiles; ++kt) {
            int st = prod.stage;
            ptx::mbarrier_wait_parity(&empty_bar[st], prod.phase);
            int32_t k0 = kt * 128;
            ptx::mbarrier_arrive_expect_tx(&full_bar[st], tx_bytes);
            void* dst_a = smem_a + st * Cfg128::kStageABytes;
            if (mode == 0) {
              ptx::tma_load_2d(dst_a, &desc_a128, k0, m0, &full_bar[st], ptx::kCacheNormal);
            } else if (mode == 1) {
              ptx::tma_load_2d(dst_a, &desc_a64, k0, m0, &full_bar[st], ptx::kCacheNormal);
            } else {
              ptx::tma_load_2d(dst_a, &desc_a32, k0, m0, &full_bar[st], ptx::kCacheNormal);
            }
            ptx::tma_load_3d(smem_b + st * Cfg128::kStageBBytes, &desc_b, k0, n0, eid,
                             &full_bar[st], ptx::kCacheNormal);
            prod.advance<Cfg128::STAGES>();
          }
          ++seq;
        }
      }
    }
  } else {
    ptx::wg_reg_alloc<232>();
    const int wm_42 = warp_idx / 2;
    const int wn_42 = warp_idx % 2;
    const int wm_24 = warp_idx / 4;
    const int wn_24 = warp_idx % 4;
    const uint32_t smem_a_base = ptx::smem_u32(smem_a);
    const uint32_t smem_b_base = ptx::smem_u32(smem_b);
    StageState cons{0, 0};

    int seq = 0;
    for (;;) {
      int slot = seq & (kTaskRing - 1);
      uint32_t fph = static_cast<uint32_t>(seq >> 2) & 1u;
      ptx::mbarrier_wait_parity(&task_full[slot], fph);

      int eid = task_ring[slot].eid;
      int r_s = task_ring[slot].r_s;
      int r_e = task_ring[slot].r_e;
      int mt = task_ring[slot].mt;
      int nt = task_ring[slot].nt;
      int mode = task_ring[slot].mode;
      __syncwarp();
      if (lane == 0) ptx::mbarrier_arrive(&task_empty[slot]);
      if (eid < 0) break;

      int64_t row_base = static_cast<int64_t>(r_s) + static_cast<int64_t>(mt) * 128;
      int64_t row_end = static_cast<int64_t>(r_e);
      int64_t n_base = static_cast<int64_t>(nt) * 128;
      const float* sb_nb = SB + eid * bs_se + nt * bs_sn;

      if (mode == 0) {
        float fin[Cfg128::MA][Cfg128::NA][4];
        consume_k_loop<Cfg128>(fin, smem_a_base, smem_b_base, full_bar, empty_bar, cons, SA, as_sm,
                               as_sk, row_base, row_end, sb_nb, bs_sk, static_cast<int>(K), wm_42,
                               wn_42, lane);
        store_epilogue_direct<Cfg128, OutT>(fin, D, row_base, row_end, n_base, N, wm_42, wn_42,
                                            lane);
      } else if (mode == 1) {
        float fin[Cfg64_s3::MA][Cfg64_s3::NA][4];
        consume_k_loop<Cfg64_s3, Cfg128::kStageABytes, Cfg128::kStageBBytes>(
            fin, smem_a_base, smem_b_base, full_bar, empty_bar, cons, SA, as_sm, as_sk, row_base,
            row_end, sb_nb, bs_sk, static_cast<int>(K), wm_42, wn_42, lane);
        store_epilogue_direct<Cfg64_s3, OutT>(fin, D, row_base, row_end, n_base, N, wm_42, wn_42,
                                              lane);
      } else {
        float fin[Cfg32_s3::MA][Cfg32_s3::NA][4];
        consume_k_loop<Cfg32_s3, Cfg128::kStageABytes, Cfg128::kStageBBytes>(
            fin, smem_a_base, smem_b_base, full_bar, empty_bar, cons, SA, as_sm, as_sk, row_base,
            row_end, sb_nb, bs_sk, static_cast<int>(K), wm_24, wn_24, lane);
        store_epilogue_direct<Cfg32_s3, OutT>(fin, D, row_base, row_end, n_base, N, wm_24, wn_24,
                                              lane);
      }
      ++seq;
    }
  }
}

template <typename Cfg, typename OutT, int BucketIdx>
Status launch_sorted_one(const CUtensorMap& desc_b, const void* a, const float* sa, int64_t as_sm,
                         int64_t as_sk, const float* sb, int64_t bs_se, int64_t bs_sn,
                         int64_t bs_sk, int64_t M_cap, int64_t N, int64_t K, void* out,
                         const void* workspace, const DeviceProps& props, cudaStream_t stream) {
  CUtensorMap desc_a;
  Status s = make_tma_desc_2d_fp8(&desc_a, a, M_cap, K, Cfg::BM, Cfg::BK, Cfg::kTmaSwizzle);
  if (s != Status::Ok) return s;
  constexpr int kTag = 10 + BucketIdx;
  s = ensure_optin_smem<Cfg, OutT, kTag>(grouped_sorted_static_kernel<Cfg, OutT, BucketIdx>,
                                         Cfg::kSmemBytes, props.device_id);
  if (s != Status::Ok) return s;
  grouped_sorted_static_kernel<Cfg, OutT, BucketIdx>
      <<<props.sm_count, Cfg::THREADS, Cfg::kSmemBytes, stream>>>(
          desc_a, desc_b, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, workspace, N, K,
          static_cast<OutT*>(out));
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

template <typename OutT>
Status dispatch_contig_dynamic(TilePolicy policy, const void* a, const void* b, const float* sa,
                               int64_t as_sm, int64_t as_sk, const float* sb, int64_t bs_se,
                               int64_t bs_sn, int64_t bs_sk, const int32_t* m_offsets, int64_t E,
                               int64_t M_cap, int64_t N, int64_t K, void* out, void* workspace,
                               size_t workspace_bytes, const DeviceProps& props,
                               cudaStream_t stream) {
  size_t need = sched::min_plan_bytes(E);
  if (!workspace || workspace_bytes < need) {
    set_last_error("fp8_grouped_gemm_nt_contiguous: insufficient workspace for dynamic policy");
    return Status::InsufficientWorkspace;
  }
  if ((reinterpret_cast<uintptr_t>(workspace) & 15u) != 0u) {
    set_last_error("fp8_grouped_gemm_nt_contiguous: workspace must be 16-byte aligned");
    return Status::InvalidAlignment;
  }
  sched::PlanMode pm = (policy == TilePolicy::RampRt)
                           ? sched::PlanMode::RampRt
                           : ((policy == TilePolicy::TwoBucket) ? sched::PlanMode::TwoBucket
                                                                : sched::PlanMode::HeteroL2);
  cudaError_t ce = sched::launch_plan_grouped_tiles(
      m_offsets, static_cast<int32_t>(E), static_cast<int32_t>(M_cap), static_cast<int32_t>(N),
      static_cast<int32_t>(K), props.sm_count, props.l2_bytes, pm, workspace, stream);
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }

  CUtensorMap desc_b;
  Status s = make_tma_desc_3d_fp8(&desc_b, b, E, N, K, 1, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B);
  if (s != Status::Ok) return s;

  if (policy == TilePolicy::RampRt) {
    if ((s = launch_sorted_one<Cfg128, OutT, -1>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream)) != Status::Ok) return s;
    if ((s = launch_sorted_one<Cfg64, OutT, -1>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream)) != Status::Ok) return s;
    if ((s = launch_sorted_one<Cfg32, OutT, -1>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream)) != Status::Ok) return s;
    return launch_sorted_one<Cfg16, OutT, -1>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream);
  }
  if (policy == TilePolicy::TwoBucket) {
    if ((s = launch_sorted_one<Cfg128, OutT, 0>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream)) != Status::Ok) return s;
    if ((s = launch_sorted_one<Cfg64, OutT, 1>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream)) != Status::Ok) return s;
    if ((s = launch_sorted_one<Cfg32, OutT, 2>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream)) != Status::Ok) return s;
    return launch_sorted_one<Cfg16, OutT, 3>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream);
  }

  // HeteroL2 (S3): guarded pure-128 fast path (for uniform / multiple-of-128) + hetero dynamic kernel.
  if ((s = launch_sorted_one<Cfg128, OutT, -2>(desc_b, a, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, M_cap, N, K, out, workspace, props, stream)) != Status::Ok) return s;
  CUtensorMap desc_a128, desc_a64, desc_a32;
  if ((s = make_tma_desc_2d_fp8(&desc_a128, a, M_cap, K, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)) != Status::Ok) return s;
  if ((s = make_tma_desc_2d_fp8(&desc_a64, a, M_cap, K, 64, 128, CU_TENSOR_MAP_SWIZZLE_128B)) != Status::Ok) return s;
  if ((s = make_tma_desc_2d_fp8(&desc_a32, a, M_cap, K, 32, 128, CU_TENSOR_MAP_SWIZZLE_128B)) != Status::Ok) return s;
  s = ensure_optin_smem<Cfg128, OutT, 20>(grouped_hetero_l2_kernel<OutT>, kS3SmemBytes, props.device_id);
  if (s != Status::Ok) return s;
  grouped_hetero_l2_kernel<OutT><<<props.sm_count, Cfg128::THREADS, kS3SmemBytes, stream>>>(
      desc_a128, desc_a64, desc_a32, desc_b, sa, as_sm, as_sk, sb, bs_se, bs_sn, bs_sk, workspace,
      N, K, static_cast<OutT*>(out));
  ce = cudaGetLastError();
  if (ce != cudaSuccess) {
    set_last_error(cudaGetErrorString(ce));
    return Status::CudaError;
  }
  return Status::Ok;
}

#endif  // HYPERGEMM_ENABLE_ALL_SCHEDULERS

}  // namespace

Status fp8_grouped_gemm_nt_contiguous(const void* a, const void* b, const float* a_scale,
                                      int64_t as_stride_m, int64_t as_stride_k,
                                      bool /*a_scale_mn_major*/, const float* b_scale,
                                      BScaleLayout b_layout, const int32_t* m_offsets, int64_t E,
                                      int64_t M_cap, int64_t N, int64_t K, void* out,
                                      DType out_dtype, void* workspace, size_t workspace_bytes,
                                      TilePolicy policy, cudaStream_t stream) {
  if (E < 0 || M_cap < 0 || N <= 0 || K <= 0 || (N % 128) != 0 || (K % 128) != 0) {
    set_last_error("fp8_grouped_gemm_nt_contiguous: require E>=0, M_cap>=0, N>0, K>0, N%128==0, K%128==0");
    return Status::InvalidAlignment;
  }
  if (out_dtype != DType::BF16 && out_dtype != DType::FP32) {
    set_last_error("fp8_grouped_gemm_nt_contiguous: unsupported out_dtype");
    return Status::InvalidArgument;
  }
#ifndef HYPERGEMM_ENABLE_ALL_SCHEDULERS
  if (policy == TilePolicy::RampRt || policy == TilePolicy::TwoBucket ||
      policy == TilePolicy::HeteroL2) {
    set_last_error("TilePolicy not enabled in this build (rebuild with -DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON)");
    return Status::UnsupportedPolicy;
  }
#endif
  if (E == 0 || M_cap == 0) return Status::Ok;
  auto props = get_device_props(-1);
  if (props.cc_major != 12) {
    set_last_error("fp8_grouped_gemm_nt_contiguous: requires SM12x");
    return Status::UnsupportedArch;
  }
  int64_t nb = N / 128, kb = K / 128;
  int64_t bs_se = nb * kb;
  int64_t bs_sn = (b_layout == BScaleLayout::NK) ? kb : 1;
  int64_t bs_sk = (b_layout == BScaleLayout::NK) ? 1 : nb;

  int bm = 128;
  switch (policy) {
    case TilePolicy::Auto: bm = pick_static_bm(M_cap / E); break;
    case TilePolicy::Static128: bm = 128; break;
    case TilePolicy::Static64: bm = 64; break;
    case TilePolicy::Static32: bm = 32; break;
    case TilePolicy::Static16: bm = 16; break;
#ifdef HYPERGEMM_ENABLE_ALL_SCHEDULERS
    case TilePolicy::RampRt:
    case TilePolicy::TwoBucket:
    case TilePolicy::HeteroL2:
      if (out_dtype == DType::BF16) {
        return dispatch_contig_dynamic<__nv_bfloat16>(
            policy, a, b, a_scale, as_stride_m, as_stride_k, b_scale, bs_se, bs_sn, bs_sk,
            m_offsets, E, M_cap, N, K, out, workspace, workspace_bytes, props, stream);
      }
      return dispatch_contig_dynamic<float>(
          policy, a, b, a_scale, as_stride_m, as_stride_k, b_scale, bs_se, bs_sn, bs_sk,
          m_offsets, E, M_cap, N, K, out, workspace, workspace_bytes, props, stream);
#endif
    default:
      (void)workspace;
      (void)workspace_bytes;
      set_last_error("TilePolicy not enabled in this build (enable M3 schedulers via -DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON)");
      return Status::UnsupportedPolicy;
  }
  if (out_dtype == DType::BF16) {
    return dispatch_contig_static<__nv_bfloat16>(bm, a, b, a_scale, as_stride_m, as_stride_k,
                                                 b_scale, bs_se, bs_sn, bs_sk, m_offsets, E, M_cap,
                                                 N, K, out, props, stream);
  }
  return dispatch_contig_static<float>(bm, a, b, a_scale, as_stride_m, as_stride_k, b_scale, bs_se,
                                       bs_sn, bs_sk, m_offsets, E, M_cap, N, K, out, props, stream);
}

Status fp8_grouped_gemm_nt_masked(const void* a, const void* b, const float* a_scale,
                                  int64_t as_stride_e, int64_t as_stride_m, int64_t as_stride_k,
                                  bool /*a_scale_mn_major*/, const float* b_scale,
                                  BScaleLayout b_layout, const int32_t* masked_m, int64_t E,
                                  int64_t max_M, int64_t N, int64_t K, void* out, DType out_dtype,
                                  cudaStream_t stream) {
  if (E < 0 || max_M < 0 || N <= 0 || K <= 0 || (N % 128) != 0 || (K % 128) != 0) {
    set_last_error("fp8_grouped_gemm_nt_masked: require E>=0, max_M>=0, N>0, K>0, N%128==0, K%128==0");
    return Status::InvalidAlignment;
  }
  if (out_dtype != DType::BF16 && out_dtype != DType::FP32) {
    set_last_error("fp8_grouped_gemm_nt_masked: unsupported out_dtype");
    return Status::InvalidArgument;
  }
  if (E == 0 || max_M == 0) return Status::Ok;
  auto props = get_device_props(-1);
  if (props.cc_major != 12) {
    set_last_error("fp8_grouped_gemm_nt_masked: requires SM12x");
    return Status::UnsupportedArch;
  }
  int64_t nb = N / 128, kb = K / 128;
  int64_t bs_se = nb * kb;
  int64_t bs_sn = (b_layout == BScaleLayout::NK) ? kb : 1;
  int64_t bs_sk = (b_layout == BScaleLayout::NK) ? 1 : nb;
  int bm = pick_static_bm(max_M);

  auto go = [&](auto tag) -> Status {
    using OutT = decltype(tag);
    if (bm == 128) return launch_grouped_masked<Cfg128, OutT>(a, b, a_scale, as_stride_e, as_stride_m, as_stride_k, b_scale, bs_se, bs_sn, bs_sk, masked_m, E, max_M, N, K, out, props, stream);
    if (bm == 64) return launch_grouped_masked<Cfg64, OutT>(a, b, a_scale, as_stride_e, as_stride_m, as_stride_k, b_scale, bs_se, bs_sn, bs_sk, masked_m, E, max_M, N, K, out, props, stream);
    if (bm == 32) return launch_grouped_masked<Cfg32, OutT>(a, b, a_scale, as_stride_e, as_stride_m, as_stride_k, b_scale, bs_se, bs_sn, bs_sk, masked_m, E, max_M, N, K, out, props, stream);
    return launch_grouped_masked<Cfg16, OutT>(a, b, a_scale, as_stride_e, as_stride_m, as_stride_k, b_scale, bs_se, bs_sn, bs_sk, masked_m, E, max_M, N, K, out, props, stream);
  };
  return (out_dtype == DType::BF16) ? go(__nv_bfloat16{}) : go(float{});
}

}  // namespace hypergemm
