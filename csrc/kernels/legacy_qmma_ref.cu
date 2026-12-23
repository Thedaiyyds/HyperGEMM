#include "hypergemm/hypergemm.h"
#include <cstdint>

namespace hypergemm {
namespace {

__global__ void legacy_qmma_ref_kernel(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,
                                       const float* __restrict__ SA, int64_t as_sm, int64_t as_sk,
                                       const float* __restrict__ SB, int64_t bs_sn, int64_t bs_sk,
                                       float* __restrict__ D, int64_t M, int64_t N, int64_t K) {
  int m0 = static_cast<int>(blockIdx.y) * 16;
  int n0 = static_cast<int>(blockIdx.x) * 8;
  int lane = threadIdx.x & 31;
  int gid = lane >> 2;
  int tid = lane & 3;
  int kb_cnt = static_cast<int>(K / 128);
  int nb = n0 / 128;

  int r0 = m0 + gid;
  int r1 = m0 + gid + 8;
  int cn = n0 + gid;

  float fin[4] = {0.f, 0.f, 0.f, 0.f};
  for (int kb = 0; kb < kb_cnt; ++kb) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int ks = 0; ks < 4; ++ks) {
      int k0 = kb * 128 + ks * 32;
      uint32_t a[4] = {0, 0, 0, 0};
      uint32_t b[2] = {0, 0};
      if (r0 < M) {
        a[0] = *reinterpret_cast<const uint32_t*>(A + (int64_t)r0 * K + k0 + tid * 4);
        a[2] = *reinterpret_cast<const uint32_t*>(A + (int64_t)r0 * K + k0 + tid * 4 + 16);
      }
      if (r1 < M) {
        a[1] = *reinterpret_cast<const uint32_t*>(A + (int64_t)r1 * K + k0 + tid * 4);
        a[3] = *reinterpret_cast<const uint32_t*>(A + (int64_t)r1 * K + k0 + tid * 4 + 16);
      }
      if (cn < N) {
        b[0] = *reinterpret_cast<const uint32_t*>(B + (int64_t)cn * K + k0 + tid * 4);
        b[1] = *reinterpret_cast<const uint32_t*>(B + (int64_t)cn * K + k0 + tid * 4 + 16);
      }
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
          : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    }
    float sb = SB[nb * bs_sn + kb * bs_sk];
    if (r0 < M) {
      float s0 = SA[r0 * as_sm + kb * as_sk] * sb;
      fin[0] = fmaf(acc[0], s0, fin[0]);
      fin[1] = fmaf(acc[1], s0, fin[1]);
    }
    if (r1 < M) {
      float s1 = SA[r1 * as_sm + kb * as_sk] * sb;
      fin[2] = fmaf(acc[2], s1, fin[2]);
      fin[3] = fmaf(acc[3], s1, fin[3]);
    }
  }
  int c0 = n0 + tid * 2;
  int c1 = c0 + 1;
  if (r0 < M && c0 < N) D[(int64_t)r0 * N + c0] = fin[0];
  if (r0 < M && c1 < N) D[(int64_t)r0 * N + c1] = fin[1];
  if (r1 < M && c0 < N) D[(int64_t)r1 * N + c0] = fin[2];
  if (r1 < M && c1 < N) D[(int64_t)r1 * N + c1] = fin[3];
}

}  // namespace

Status fp8_gemm_nt_legacy_ref(const void* a, const void* b, const float* a_scale,
                              int64_t as_stride_m, int64_t as_stride_k, const float* b_scale,
                              BScaleLayout b_layout, float* out, int64_t M, int64_t N, int64_t K,
                              cudaStream_t stream) {
  if (M == 0) return Status::Ok;
  if ((K % 128) != 0 || (N % 128) != 0 || M < 0 || N <= 0 || K <= 0) {
    set_last_error("fp8_gemm_nt_legacy_ref: require N%128==0, K%128==0, M>=0");
    return Status::InvalidAlignment;
  }
  int64_t bs_sn = (b_layout == BScaleLayout::NK) ? (K / 128) : 1;
  int64_t bs_sk = (b_layout == BScaleLayout::NK) ? 1 : (N / 128);
  dim3 grid(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>((M + 15) / 16));
  legacy_qmma_ref_kernel<<<grid, 32, 0, stream>>>(
      static_cast<const uint8_t*>(a), static_cast<const uint8_t*>(b), a_scale, as_stride_m,
      as_stride_k, b_scale, bs_sn, bs_sk, out, M, N, K);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    set_last_error(cudaGetErrorString(e));
    return Status::CudaError;
  }
  return Status::Ok;
}

}  // namespace hypergemm
