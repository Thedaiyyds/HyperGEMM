#pragma once
#include <cstdint>

namespace hypergemm::swz {

// SMEM byte offset matching TMA SWIZZLE_128B (BK=128) and SWIZZLE_64B (BK=64) for FP8 (1 B/elem).
// col must be 16-byte aligned.
template <int BK>
__device__ __forceinline__ uint32_t fp8_offset(int row, int col) {
  if constexpr (BK == 128) {
    // Swizzle<3, 4, 3>: 8x16B chunks, chunk ^= (row & 7)
    return static_cast<uint32_t>((row << 7) | (col ^ ((row & 7) << 4)));
  } else if constexpr (BK == 64) {
    // Swizzle<2, 4, 3>: 4x16B chunks, chunk ^= ((row >> 1) & 3)
    return static_cast<uint32_t>((row << 6) | (col ^ (((row >> 1) & 3) << 4)));
  } else {
    static_assert(BK == 128 || BK == 64, "Unsupported BK for FP8 TMA swizzle");
    return 0;
  }
}

// Compute 1D M-group L2 swizzle width parameterized by runtime sm_count and l2_bytes.
// Aims to keep concurrent B-tiles within 75% of L2 while minimizing A+B perimeter traffic.
__host__ __device__ __forceinline__ int choose_group_m(int num_m_tiles, int num_n_tiles, int BM,
                                                       int BN, int K, int sm_count, int l2_bytes,
                                                       bool fine = false) {
  if (num_m_tiles <= 1 || num_n_tiles <= 1) return 1;
  int64_t b_tile_bytes = static_cast<int64_t>(BN) * K;
  int64_t l2_budget = static_cast<int64_t>(l2_bytes) * 3 / 4;
  int best_g = 1;
  int64_t best_cost = (1LL << 60);
  const int cands_coarse[5] = {1, 2, 4, 8, 16};
  const int cands_fine[10] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16};
  const int* cands = fine ? cands_fine : cands_coarse;
  const int nc = fine ? 10 : 5;
  for (int i = 0; i < nc; ++i) {
    int g = cands[i];
    if (g > num_m_tiles && i > 0) break;
    int eff_g = (g < num_m_tiles) ? g : num_m_tiles;
    int active_n = (sm_count + eff_g - 1) / eff_g;
    if (active_n > num_n_tiles) active_n = num_n_tiles;
    int64_t cost = static_cast<int64_t>(eff_g) * BM + static_cast<int64_t>(active_n) * BN;
    // Penalize exceeding 75% L2 with concurrent B tiles
    if (static_cast<int64_t>(active_n) * b_tile_bytes > l2_budget) {
      cost *= 4;
    }
    // Prefer whole-expert single-pass when fine=true and B exceeds 75% L2
    if (fine && static_cast<int64_t>(num_n_tiles) * b_tile_bytes > l2_budget) {
      int passes = (num_m_tiles + g - 1) / g;
      cost += static_cast<int64_t>(passes - 1) * BN * 2;
    }
    if (cost < best_cost) {
      best_cost = cost;
      best_g = g;
    }
  }
  return best_g;
}

// Map linear tile index [0, num_m_tiles * num_n_tiles) -> (m_tile, n_tile) with 1D M-group swizzle.
__device__ __forceinline__ void swizzle_mn(int linear_idx, int num_m_tiles, int num_n_tiles,
                                           int group_m, int& m_tile, int& n_tile) {
  int tiles_per_group = group_m * num_n_tiles;
  int group_id = linear_idx / tiles_per_group;
  int first_m = group_id * group_m;
  int rem_m = num_m_tiles - first_m;
  int width = (rem_m < group_m) ? rem_m : group_m;
  int in_group = linear_idx - group_id * tiles_per_group;
  m_tile = first_m + (in_group % width);
  n_tile = in_group / width;
}

}  // namespace hypergemm::swz
