#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstring>

#include <cutlass/arch/reg_reconfig.h>

namespace hypergemm::ptx {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ bool elect_one_sync() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t pred = 0;
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "elect.sync _|p, 0xFFFFFFFF;\n\t"
      "selp.b32 %0, 1, 0, p;\n\t"
      "}\n"
      : "=r"(pred));
  return pred != 0;
#else
  return (threadIdx.x & 31) == 0;
#endif
}

template <int RegCount>
__device__ __forceinline__ void wg_reg_alloc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(RegCount));
#else
  cutlass::arch::warpgroup_reg_alloc<RegCount>();
#endif
}

template <int RegCount>
__device__ __forceinline__ void wg_reg_dealloc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(RegCount));
#else
  cutlass::arch::warpgroup_reg_dealloc<RegCount>();
#endif
}

__device__ __forceinline__ void fence_barrier_init() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
#else
  __threadfence_block();
#endif
}

__device__ __forceinline__ void fence_view_async_shared() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#else
  __threadfence_block();
#endif
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t arrive_count) {
  uint32_t addr = smem_u32(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" : : "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
  uint32_t addr = smem_u32(bar);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" : : "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
  uint32_t addr = smem_u32(bar);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
               : : "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, uint32_t phase) {
  uint32_t addr = smem_u32(bar);
  asm volatile(
      "{\n\t"
      ".reg .pred p;\n\t"
      "LAB_WAIT:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra LAB_WAIT;\n\t"
      "}\n"
      : : "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(void* smem_dst, const CUtensorMap* desc, int32_t c0,
                                            int32_t c1, uint64_t* mbar,
                                            uint64_t cache_hint = 0x1000000000000000ULL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t dst = smem_u32(smem_dst);
  uint32_t bar = smem_u32(mbar);
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
      : : "r"(dst), "l"(desc), "r"(c0), "r"(c1), "r"(bar), "l"(cache_hint) : "memory");
#endif
}

__device__ __forceinline__ void tma_load_3d(void* smem_dst, const CUtensorMap* desc, int32_t c0,
                                            int32_t c1, int32_t c2, uint64_t* mbar,
                                            uint64_t cache_hint = 0x1000000000000000ULL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t dst = smem_u32(smem_dst);
  uint32_t bar = smem_u32(mbar);
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
      ".L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;\n"
      : : "r"(dst), "l"(desc), "r"(c0), "r"(c1), "r"(c2), "r"(bar), "l"(cache_hint) : "memory");
#endif
}

__device__ __forceinline__ void tma_prefetch_2d(const CUtensorMap* desc, int32_t c0, int32_t c1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];\n"
               : : "l"(desc), "r"(c0), "r"(c1));
#endif
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile("cp.async.cg.shared::cta.global.L2::128B [%0], [%1], 16;\n"
               : : "r"(smem_addr), "l"(gmem_ptr) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_mbarrier_arrive(uint64_t* bar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t addr = smem_u32(bar);
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" : : "r"(addr) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared::cta.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(smem_addr));
}

// SM120 full-rate block-scaled FP8 MMA (QMMA.SF.16832.F32.E4M3.E4M3.E8) with unity UE8M0 (0x7F=1.0).
// Prior art: Humming (vllm-project/humming, mxmma.cuh:36 kSFOne=0x7f) & SM120 community.
// Empirically verified 0-ULP bit-identical to legacy QMMA.16832.F32 on RTX 5060 Ti (SM120) across
// 19/19 extended test suites (172,032 outputs); not PTX-guaranteed on untested silicon (e.g. SM121).
__device__ __forceinline__ void mma_e4m3_sf_unity(float (&d)[4], const uint32_t (&a)[4],
                                                  uint32_t b0, uint32_t b1, const float (&c)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
  constexpr uint32_t kUnitySF = 0x7f7f7f7fu;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X"
      ".m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
      "{%14}, {0, 0}, {%15}, {0, 0};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
        "r"(kUnitySF), "r"(kUnitySF));
#else
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
        "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#endif
}

__device__ __forceinline__ void mma_e4m3_sf_unity_zero_c(float (&d)[4], const uint32_t (&a)[4],
                                                         uint32_t b0, uint32_t b1) {
  float z[4] = {0.f, 0.f, 0.f, 0.f};
  mma_e4m3_sf_unity(d, a, b0, b1, z);
}

// L2 cache eviction policy hints (PTX 8.0+ / Hopper & Blackwell).
constexpr uint64_t kCacheNormal = 0x1000000000000000ULL;
constexpr uint64_t kCacheEvictFirst = 0x12F0000000000000ULL;
constexpr uint64_t kCacheEvictLast = 0x14F0000000000000ULL;

__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat162* dst, __nv_bfloat162 val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint32_t raw;
  static_assert(sizeof(__nv_bfloat162) == 4, "bf16x2 must be 4 bytes");
  memcpy(&raw, &val, 4);
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;\n" : : "l"(dst), "r"(raw) : "memory");
#else
  atomicAdd(dst, val);
#endif
}

__device__ __forceinline__ void named_barrier_sync(uint32_t bar_id, uint32_t num_threads) {
  asm volatile("bar.sync %0, %1;\n" : : "r"(bar_id), "r"(num_threads) : "memory");
}

}  // namespace hypergemm::ptx
