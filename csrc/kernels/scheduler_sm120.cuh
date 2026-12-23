#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace hypergemm::sched {

// Compact 32-byte per-expert scheduling descriptor produced on GPU (zero CPU sync).
struct alignas(16) SortedExpert {
  int32_t expert_id;
  int32_t row_start;
  int32_t row_count;
  int32_t m_tiles;      // number of M-tiles for this expert
  int32_t group_m;      // L2 swizzle M-group width
  int32_t tile_prefix;  // exclusive tile offset (used by S3 binary search)
  int32_t tail_mode;    // S3 tail tile mode: 0=BM128, 1=BM64, 2=BM32
  int32_t _pad;
};
static_assert(sizeof(SortedExpert) == 32, "SortedExpert must be 32 bytes");

// 64-byte header placed at workspace offset 0 (followed by SortedExpert[E] at offset 256).
struct alignas(16) SchedHeader {
  int32_t act_e;
  int32_t total_tiles;  // total tiles across all active experts (S1/S3)
  int32_t chosen_bm;    // S1 selected BM in {16, 32, 64, 128}
  int32_t dyn_counter;  // dynamic work-stealing counter (reset to 0 every plan call)
  int32_t b_off[4];     // S2 bucket start indices inside SortedExpert[E]: 0=128,1=64,2=32,3=16
  int32_t b_cnt[4];     // S2 bucket counts
  int32_t max_m;
  int32_t total_m;
  int32_t has_hetero;   // S3: 1 if any active expert uses tail_mode != 0 (else fast-path Cfg128)
  int32_t chunk_size;   // S3: tiles claimed per dynamic atomicAdd (1 for large K, 2-4 for short K)
};
static_assert(sizeof(SchedHeader) == 64, "SchedHeader must be 64 bytes");

enum class PlanMode : int32_t {
  RampRt = 1,     // S1: single runtime-chosen BM + heaviest-first expert order
  TwoBucket = 2,  // S2: disjoint whole-expert bucketing (128 / 64 / 32 / 16)
  HeteroL2 = 3,   // S3: single-kernel L2-co-scheduled (128 bulk + 64/32 tail)
};

__host__ __device__ __forceinline__ size_t min_plan_bytes(int64_t E) {
  size_t eb = static_cast<size_t>(E > 0 ? E : 1) * sizeof(SortedExpert);
  return 256 + ((eb + 255) & ~size_t(255));
}

__host__ __device__ __forceinline__ SchedHeader* plan_header(void* ws) {
  return reinterpret_cast<SchedHeader*>(ws);
}

__host__ __device__ __forceinline__ const SchedHeader* plan_header(const void* ws) {
  return reinterpret_cast<const SchedHeader*>(ws);
}

__host__ __device__ __forceinline__ SortedExpert* plan_experts(void* ws) {
  return reinterpret_cast<SortedExpert*>(static_cast<uint8_t*>(ws) + 256);
}

__host__ __device__ __forceinline__ const SortedExpert* plan_experts(const void* ws) {
  return reinterpret_cast<const SortedExpert*>(static_cast<const uint8_t*>(ws) + 256);
}

// Binary search for the unique expert i with experts[i].tile_prefix <= tidx < next_prefix.
__device__ __forceinline__ int find_expert_for_tile(const SortedExpert* __restrict__ experts,
                                                    int act_e, int tidx) {
  int lo = 0;
  int hi = act_e - 1;
  while (lo < hi) {
    int mid = (lo + hi + 1) >> 1;
    if (__ldg(&experts[mid].tile_prefix) <= tidx) {
      lo = mid;
    } else {
      hi = mid - 1;
    }
  }
  return lo;
}

// Launch 100% GPU-side tile planner (single CTA, zero CPU sync, CUDA Graph safe).
cudaError_t launch_plan_grouped_tiles(const int32_t* m_offsets, int32_t E, int32_t M_cap, int32_t N,
                                      int32_t K, int32_t sm_count, int32_t l2_bytes, PlanMode mode,
                                      void* workspace, cudaStream_t stream);

}  // namespace hypergemm::sched
