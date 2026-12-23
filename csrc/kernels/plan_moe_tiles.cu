#include "kernels/scheduler_sm120.cuh"
#include "kernels/swizzle_sm120.cuh"

#include <climits>

namespace hypergemm::sched {
namespace {

constexpr int kPlanThreads = 256;
constexpr int kMaxSortE = 1024;

__device__ __forceinline__ int next_pow2(int x) {
  if (x <= 1) return 1;
  return 1 << (32 - __clz(x - 1));
}

__device__ __forceinline__ int bucket_of_m(int m) {
  if (m > 64) return 0;   // BM=128
  if (m > 32) return 1;   // BM=64
  if (m > 16) return 2;   // BM=32
  return 3;               // BM=16
}

__device__ __forceinline__ void clamp_range(int32_t& rs, int32_t& re, int32_t M_cap) {
  if (rs < 0) rs = 0;
  if (re > M_cap) re = M_cap;
  if (re < rs) re = rs;
}

__global__ void plan_grouped_tiles_kernel(const int32_t* __restrict__ m_offsets, int32_t E,
                                          int32_t M_cap, int32_t N, int32_t K, int32_t sm_count,
                                          int32_t l2_bytes, int32_t mode_i,
                                          void* __restrict__ workspace) {
  __shared__ int32_t s_m[kMaxSortE];
  __shared__ int32_t s_rs[kMaxSortE];
  __shared__ int32_t s_eid[kMaxSortE];
  __shared__ int32_t s_tiles[kMaxSortE];
  __shared__ int32_t s_act;
  __shared__ int32_t s_bcnt[4];
  __shared__ int32_t s_tcnt[4];  // tile sums for S1: 128, 64, 32, 16
  __shared__ int32_t s_max_m;
  __shared__ int32_t s_tot_m;
  __shared__ int32_t s_chosen_bm;

  const int tid = threadIdx.x;
  SchedHeader* hdr = plan_header(workspace);
  SortedExpert* out_e = plan_experts(workspace);
  const int num_n_tiles = N / 128;
  const PlanMode mode = static_cast<PlanMode>(mode_i);

  if (tid == 0) {
    s_act = 0;
    s_max_m = 0;
    s_tot_m = 0;
    s_chosen_bm = 128;
    for (int b = 0; b < 4; ++b) {
      s_bcnt[b] = 0;
      s_tcnt[b] = 0;
    }
  }
  __syncthreads();

  if (E > kMaxSortE) {
    // Fallback for unusually large E > 1024 (unsorted single-thread compaction).
    if (tid == 0) {
      int act = 0, max_m = 0, tot_m = 0;
      int t128 = 0, t64 = 0, t32 = 0, t16 = 0;
      int bcnt[4] = {0, 0, 0, 0};
      for (int e = 0; e < E; ++e) {
        int rs = __ldg(&m_offsets[e]);
        int re = __ldg(&m_offsets[e + 1]);
        clamp_range(rs, re, M_cap);
        int mc = re - rs;
        if (mc <= 0) continue;
        if (mc > max_m) max_m = mc;
        tot_m += mc;
        t128 += (mc + 127) >> 7;
        t64 += (mc + 63) >> 6;
        t32 += (mc + 31) >> 5;
        t16 += (mc + 15) >> 4;
        bcnt[bucket_of_m(mc)]++;
        out_e[act++] = {e, rs, mc, 0, 1, 0, 0, 0};
      }
      int chosen = 128;
      if (mode == PlanMode::RampRt) {
        // Matches calibrated R3 DRAM-aware S1 weights in the E <= 1024 path below.
        float c[4] = {t128 * 1.000f, t64 * 0.620f, t32 * 0.480f, t16 * 0.420f};
        int bms[4] = {128, 64, 32, 16};
        int best = 0;
        for (int b = 1; b < 4; ++b) {
          if (c[b] < c[best]) best = b;
        }
        chosen = bms[best];
      }
      int pref = 0;
      for (int i = 0; i < act; ++i) {
        int mc = out_e[i].row_count;
        if (mode == PlanMode::RampRt) {
          int mt = (mc + chosen - 1) / chosen;
          out_e[i].m_tiles = mt;
          out_e[i].group_m = swz::choose_group_m(mt, num_n_tiles, chosen, 128, K, sm_count, l2_bytes, true);
          out_e[i].tile_prefix = pref;
          out_e[i].tail_mode = 0;
          pref += mt * num_n_tiles;
        } else if (mode == PlanMode::HeteroL2) {
          int q = mc >> 7;
          int rem = mc & 127;
          int mt = q + (rem > 0 ? 1 : 0);
          int tm = (rem == 0 || rem > 64) ? 0 : (rem > 32 ? 1 : 2);
          out_e[i].m_tiles = mt;
          out_e[i].group_m = swz::choose_group_m(mt, num_n_tiles, 128, 128, K, sm_count, l2_bytes, true);
          out_e[i].tile_prefix = pref;
          out_e[i].tail_mode = tm;
          pref += mt * num_n_tiles;
        }
      }
      if (mode == PlanMode::TwoBucket) {
        // Simple in-place-safe write: re-scan m_offsets by bucket
        int boff[4] = {0, bcnt[0], bcnt[0] + bcnt[1], bcnt[0] + bcnt[1] + bcnt[2]};
        int bcur[4] = {boff[0], boff[1], boff[2], boff[3]};
        int bms[4] = {128, 64, 32, 16};
        for (int e = 0; e < E; ++e) {
          int rs = __ldg(&m_offsets[e]);
          int re = __ldg(&m_offsets[e + 1]);
          clamp_range(rs, re, M_cap);
          int mc = re - rs;
          if (mc <= 0) continue;
          int b = bucket_of_m(mc);
          int bm = bms[b];
          int mt = (mc + bm - 1) / bm;
          out_e[bcur[b]++] = {e, rs, mc, mt,
                              swz::choose_group_m(mt, num_n_tiles, bm, 128, K, sm_count, l2_bytes, true),
                              0, 0, 0};
        }
        for (int b = 0; b < 4; ++b) {
          hdr->b_off[b] = boff[b];
          hdr->b_cnt[b] = bcnt[b];
        }
      } else {
        for (int b = 0; b < 4; ++b) {
          hdr->b_off[b] = 0;
          hdr->b_cnt[b] = 0;
        }
      }
      hdr->act_e = act;
      hdr->total_tiles = pref;
      hdr->chosen_bm = chosen;
      hdr->dyn_counter = 0;
      hdr->max_m = max_m;
      hdr->total_m = tot_m;
      int hh = 0;
      for (int i = 0; i < act; ++i) {
        if (out_e[i].tail_mode != 0) { hh = 1; break; }
      }
      hdr->has_hetero = hh;
      hdr->chunk_size = (K <= 1024) ? 2 : 1;
    }
    return;
  }

  // Fast path: E <= 1024. Compact active experts in parallel into SMEM.
  for (int e = tid; e < E; e += kPlanThreads) {
    int rs = __ldg(&m_offsets[e]);
    int re = __ldg(&m_offsets[e + 1]);
    clamp_range(rs, re, M_cap);
    int mc = re - rs;
    if (mc > 0) {
      int idx = atomicAdd(&s_act, 1);
      s_m[idx] = mc;
      s_rs[idx] = rs;
      s_eid[idx] = e;
      atomicMax(&s_max_m, mc);
      atomicAdd(&s_tot_m, mc);
      atomicAdd(&s_tcnt[0], (mc + 127) >> 7);
      atomicAdd(&s_tcnt[1], (mc + 63) >> 6);
      atomicAdd(&s_tcnt[2], (mc + 31) >> 5);
      atomicAdd(&s_tcnt[3], (mc + 15) >> 4);
      atomicAdd(&s_bcnt[bucket_of_m(mc)], 1);
    }
  }
  __syncthreads();

  const int act = s_act;
  if (act == 0) {
    if (tid == 0) {
      hdr->act_e = 0;
      hdr->total_tiles = 0;
      hdr->chosen_bm = 128;
      hdr->dyn_counter = 0;
      hdr->max_m = 0;
      hdr->total_m = 0;
      hdr->has_hetero = 0;
      hdr->chunk_size = 1;
      for (int b = 0; b < 4; ++b) {
        hdr->b_off[b] = 0;
        hdr->b_cnt[b] = 0;
      }
    }
    return;
  }

  // Select S1 global BM via DRAM-aware calibrated SM120 cost model (R3: raised smaller-BM weights
  // so BM=64 is only chosen when pad128 overhead genuinely outweighs BM=64's lower AI/DRAM floor).
  if (tid == 0 && mode == PlanMode::RampRt) {
    float c[4] = {
        s_tcnt[0] * 1.000f,
        s_tcnt[1] * 0.620f,
        s_tcnt[2] * 0.480f,
        s_tcnt[3] * 0.420f,
    };
    int bms[4] = {128, 64, 32, 16};
    int best = 0;
    for (int b = 1; b < 4; ++b) {
      if (c[b] < c[best]) best = b;
    }
    s_chosen_bm = bms[best];
  }

  // Bitonic sort active experts descending by (m_cnt, -expert_id) for heaviest-first scheduling.
  const int P = next_pow2(act);
  for (int i = act + tid; i < P; i += kPlanThreads) {
    s_m[i] = -1;
    s_rs[i] = 0;
    s_eid[i] = INT_MAX;
  }
  __syncthreads();

  for (int k = 2; k <= P; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int i = tid; i < P; i += kPlanThreads) {
        int ixj = i ^ j;
        if (ixj > i) {
          bool desc = ((i & k) == 0);
          int mi = s_m[i], mj = s_m[ixj];
          int ei = s_eid[i], ej = s_eid[ixj];
          // "greater" means heavier expert (or smaller expert_id on tie)
          bool i_greater = (mi > mj) || (mi == mj && ei < ej);
          bool swap_it = desc ? (!i_greater) : i_greater;
          if (swap_it) {
            s_m[i] = mj;
            s_m[ixj] = mi;
            int ri = s_rs[i];
            s_rs[i] = s_rs[ixj];
            s_rs[ixj] = ri;
            s_eid[i] = ej;
            s_eid[ixj] = ei;
          }
        }
      }
      __syncthreads();
    }
  }

  // Regime-aware expert ordering for S1/S3:
  // - Fine-grained MoE (num_n_tiles < sm_count): multiple experts coexist on SMs simultaneously.
  //   Pure heaviest-first segregates compute-bound hot and DRAM-bound cold experts into serial
  //   phases; interleaving hot/cold [0, act-1, 1, act-2, ...] overlaps DRAM fetches with MMA.
  // - Coarse-grained MoE (num_n_tiles >= sm_count, e.g. Mixtral): keep heaviest-first LPT to cut
  //   final wave tail. S2 (TwoBucket) requires sorted-descending slices for its 4 buckets.
  const bool use_alt_hc =
      (mode != PlanMode::TwoBucket) && (num_n_tiles < sm_count) && (act >= 4);
  if (use_alt_hc) {
    for (int i = tid; i < act; i += kPlanThreads) {
      int dst = (i % 2 == 0) ? (i >> 1) : (act - 1 - (i >> 1));
      s_tiles[i] = dst;  // reuse s_tiles temporarily as source index map
    }
    __syncthreads();
  }

  const int chosen_bm = s_chosen_bm;
  const int bms[4] = {128, 64, 32, 16};

  for (int i = tid; i < act; i += kPlanThreads) {
    int src = use_alt_hc ? s_tiles[i] : i;
    int mc = s_m[src];
    int eid_i = s_eid[src];
    int rs_i = s_rs[src];
    int mt = 0;
    int gm = 1;
    int tm = 0;
    if (mode == PlanMode::RampRt) {
      mt = (mc + chosen_bm - 1) / chosen_bm;
      gm = swz::choose_group_m(mt, num_n_tiles, chosen_bm, 128, K, sm_count, l2_bytes, true);
    } else if (mode == PlanMode::TwoBucket) {
      int bm = bms[bucket_of_m(mc)];
      mt = (mc + bm - 1) / bm;
      gm = swz::choose_group_m(mt, num_n_tiles, bm, 128, K, sm_count, l2_bytes, true);
    } else {
      // HeteroL2: bulk BM=128 tiles + single tail tile in {128, 64, 32}
      int q = mc >> 7;
      int rem = mc & 127;
      mt = q + (rem > 0 ? 1 : 0);
      tm = (rem == 0 || rem > 64) ? 0 : (rem > 32 ? 1 : 2);
      gm = swz::choose_group_m(mt, num_n_tiles, 128, 128, K, sm_count, l2_bytes, true);
    }
    out_e[i] = {eid_i, rs_i, mc, mt, gm, 0, tm, 0};
  }
  __syncthreads();

  // Compute exclusive tile prefix sum for S1/S3 (act <= 1024; single-thread scan takes < 0.5 us).
  if (tid == 0) {
    int pref = 0;
    int hh = 0;
    for (int i = 0; i < act; ++i) {
      out_e[i].tile_prefix = pref;
      pref += out_e[i].m_tiles * num_n_tiles;
      if (out_e[i].tail_mode != 0) hh = 1;
    }
    hdr->act_e = act;
    hdr->total_tiles = pref;
    hdr->chosen_bm = chosen_bm;
    hdr->dyn_counter = 0;
    hdr->max_m = s_max_m;
    hdr->total_m = s_tot_m;
    hdr->has_hetero = hh;
    hdr->chunk_size = (K <= 1024) ? 2 : 1;
    // Because out_e is sorted descending by m_cnt, S2 buckets are contiguous slices!
    hdr->b_off[0] = 0;
    hdr->b_cnt[0] = s_bcnt[0];
    hdr->b_off[1] = s_bcnt[0];
    hdr->b_cnt[1] = s_bcnt[1];
    hdr->b_off[2] = s_bcnt[0] + s_bcnt[1];
    hdr->b_cnt[2] = s_bcnt[2];
    hdr->b_off[3] = s_bcnt[0] + s_bcnt[1] + s_bcnt[2];
    hdr->b_cnt[3] = s_bcnt[3];
  }
}

}  // namespace

cudaError_t launch_plan_grouped_tiles(const int32_t* m_offsets, int32_t E, int32_t M_cap, int32_t N,
                                      int32_t K, int32_t sm_count, int32_t l2_bytes, PlanMode mode,
                                      void* workspace, cudaStream_t stream) {
  plan_grouped_tiles_kernel<<<1, kPlanThreads, 0, stream>>>(
      m_offsets, E, M_cap, N, K, sm_count, l2_bytes, static_cast<int32_t>(mode), workspace);
  return cudaGetLastError();
}

}  // namespace hypergemm::sched
