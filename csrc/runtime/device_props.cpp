#include "hypergemm/hypergemm.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <mutex>

namespace hypergemm {

namespace {
thread_local std::string g_last_err;
constexpr int kMaxDevices = 64;
std::array<DeviceProps, kMaxDevices> g_props{};
std::mutex g_props_mu;

inline size_t align_up(size_t x, size_t a = 256) { return (x + a - 1) / a * a; }
}  // namespace

const std::string& last_error_message() { return g_last_err; }
void set_last_error(const std::string& msg) { g_last_err = msg; }

DeviceProps get_device_props(int device) {
  if (device < 0) {
    if (cudaGetDevice(&device) != cudaSuccess) {
      return DeviceProps{};
    }
  }
  if (device >= 0 && device < kMaxDevices) {
    std::lock_guard<std::mutex> lk(g_props_mu);
    if (g_props[device].device_id == device) {
      return g_props[device];
    }
  }
  DeviceProps p{};
  p.device_id = device;
  cudaDeviceGetAttribute(&p.cc_major, cudaDevAttrComputeCapabilityMajor, device);
  cudaDeviceGetAttribute(&p.cc_minor, cudaDevAttrComputeCapabilityMinor, device);
  cudaDeviceGetAttribute(&p.sm_count, cudaDevAttrMultiProcessorCount, device);
  cudaDeviceGetAttribute(&p.l2_bytes, cudaDevAttrL2CacheSize, device);
  cudaDeviceGetAttribute(&p.smem_per_block_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
  if (device >= 0 && device < kMaxDevices) {
    std::lock_guard<std::mutex> lk(g_props_mu);
    g_props[device] = p;
  }
  return p;
}

size_t grouped_gemm_workspace_bytes(int64_t E, int64_t M_cap, int64_t N, int64_t /*K*/) {
  if (E <= 0 || N <= 0) return 256;
  // Compact per-expert descriptor plan (SchedHeader + SortedExpert[E]) plus legacy margin.
  size_t plan_bytes = 256 + align_up(static_cast<size_t>(E) * 32);
  size_t max_m_tiles = static_cast<size_t>((M_cap + 15) / 16 + E);
  size_t max_n_tiles = static_cast<size_t>((N + 63) / 64);
  size_t max_tasks = std::max<size_t>(1, max_m_tiles * max_n_tiles);
  size_t total = 256 + align_up(sizeof(int32_t) * static_cast<size_t>(E + 1)) +
                 align_up(sizeof(TaskDesc) * max_tasks);
  return std::max(total, plan_bytes + 256);
}

size_t moe_workspace_bytes(int64_t T, int64_t E_local, int64_t top_k, int64_t H, int64_t I,
                           bool need_fp32_scratch, bool prequant_input) {
  if (T < 0 || E_local < 0 || top_k < 0 || H < 0 || I < 0) return 0;
  int64_t M_cap = T * top_k;
  int64_t M_pad4 = (M_cap + 3) / 4 * 4;
  size_t total = 0;
  if (!prequant_input) {
    total += align_up(static_cast<size_t>(T * H));                         // a1_q FP8
    total += align_up(static_cast<size_t>(T * (H / 128)) * sizeof(float)); // a1_sf FP32
  }
  total += align_up(static_cast<size_t>(E_local + 1) * sizeof(int32_t));   // m_offsets
  total += align_up(static_cast<size_t>(E_local + 1) * sizeof(int32_t));   // cursors / counts
  total += align_up(static_cast<size_t>(M_cap) * sizeof(int32_t));         // token_map
  total += align_up(static_cast<size_t>(M_cap) * sizeof(float));           // token_weights
  total += align_up(static_cast<size_t>(M_cap) * sizeof(int32_t));         // inverse_map (det)
  total += align_up(static_cast<size_t>(M_cap * I));                       // q1 FP8
  total += align_up(static_cast<size_t>(M_pad4 * (I / 128)) * sizeof(float)); // sf1 FP32
  total += align_up(static_cast<size_t>(M_cap * H) * 2);                   // fc2_out BF16 (det)
  if (need_fp32_scratch) {
    total += align_up(static_cast<size_t>(T * H) * sizeof(float));         // fp32_atomic accum
  }
  size_t sched_fc1 = grouped_gemm_workspace_bytes(E_local, M_cap, I, H);
  size_t sched_fc2 = grouped_gemm_workspace_bytes(E_local, M_cap, H, I);
  total += std::max(sched_fc1, sched_fc2);
  return std::max<size_t>(total, 256);
}

Status make_tma_desc_2d_fp8(CUtensorMap* out, const void* ptr, int64_t rows, int64_t cols,
                            uint32_t box_rows, uint32_t box_cols, CUtensorMapSwizzle swizzle) {
  if (!ptr || rows <= 0 || cols <= 0 || (cols % 16) != 0) {
    set_last_error("make_tma_desc_2d_fp8: invalid shape or alignment");
    return Status::InvalidAlignment;
  }
  cuuint64_t global_dim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
  cuuint64_t global_strides[1] = {static_cast<cuuint64_t>(cols)};
  cuuint32_t box_dim[2] = {box_cols, box_rows};
  cuuint32_t elem_strides[2] = {1, 1};
  CUresult r = cuTensorMapEncodeTiled(
      out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(ptr), global_dim, global_strides,
      box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "cuTensorMapEncodeTiled 2D failed: CUresult=%d", (int)r);
    set_last_error(buf);
    return Status::CudaError;
  }
  return Status::Ok;
}

Status make_tma_desc_3d_fp8(CUtensorMap* out, const void* ptr, int64_t d2, int64_t d1, int64_t d0,
                            uint32_t box_d2, uint32_t box_d1, uint32_t box_d0,
                            CUtensorMapSwizzle swizzle) {
  if (!ptr || d2 <= 0 || d1 <= 0 || d0 <= 0 || (d0 % 16) != 0) {
    set_last_error("make_tma_desc_3d_fp8: invalid shape or alignment");
    return Status::InvalidAlignment;
  }
  cuuint64_t global_dim[3] = {static_cast<cuuint64_t>(d0), static_cast<cuuint64_t>(d1),
                              static_cast<cuuint64_t>(d2)};
  cuuint64_t global_strides[2] = {static_cast<cuuint64_t>(d0), static_cast<cuuint64_t>(d1 * d0)};
  cuuint32_t box_dim[3] = {box_d0, box_d1, box_d2};
  cuuint32_t elem_strides[3] = {1, 1, 1};
  CUresult r = cuTensorMapEncodeTiled(
      out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void*>(ptr), global_dim, global_strides,
      box_dim, elem_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) {
    char buf[128];
    std::snprintf(buf, sizeof(buf), "cuTensorMapEncodeTiled 3D failed: CUresult=%d", (int)r);
    set_last_error(buf);
    return Status::CudaError;
  }
  return Status::Ok;
}

}  // namespace hypergemm
