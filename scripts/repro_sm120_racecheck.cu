// Strengthened standalone SM120 Compute Sanitizer racecheck reproducer (M6.1).
//
// Improvements over M6 initial reproducer (addressing external review §4):
//   1. Writes distinguishable per-iteration & per-thread-lane values (not constant 1s),
//      so reading stale data from a previous ring-buffer stage is guaranteed to fail verification.
//   2. Verifies EVERY output element (all 128 uint32_t values = 32 threads x 4 lanes) against
//      exact host-computed reference sums, and checks every CUDA API return code.
//   3. Includes a deliberate NEGATIVE CONTROL kernel (`--negative-control`) that omits the
//      producer-consumer wait, proving that BOTH `racecheck` and `racecheck --racecheck-memcpy-async no`
//      actively detect real synchronization races on SM120.
//
// Build:
//   nvcc -arch=sm_120f -O3 -lineinfo scripts/repro_sm120_racecheck.cu -o repro_sm120_racecheck
// Run:
//   ./repro_sm120_racecheck                     # positive cases (CCCL + PTX)
//   ./repro_sm120_racecheck --negative-control  # deliberate missing-sync race
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cuda/barrier>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

#define CUDA_CHECK(expr)                                                                       \
  do {                                                                                         \
    cudaError_t _err = (expr);                                                                 \
    if (_err != cudaSuccess) {                                                                 \
      fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,                       \
              cudaGetErrorString(_err), static_cast<int>(_err));                               \
      std::exit(2);                                                                            \
    }                                                                                          \
  } while (0)

static constexpr int kIters = 6;
static constexpr int kElemsPerIter = 128;  // 32 threads x 4 uint32_t (16B)

static uint32_t pattern_val(int it, int tid, int lane) {
  return ((static_cast<uint32_t>(it + 1) * 0x01010101u) ^
          (static_cast<uint32_t>(tid + 1) * 0x00010001u) ^
          (static_cast<uint32_t>(lane + 1) * 0x13579bdfu));
}

// Positive Case 1: NVIDIA official CCCL cuda::memcpy_async + cuda::barrier<thread_scope_block>
__global__ void test_libcu(const uint32_t* __restrict__ in, uint32_t* __restrict__ out) {
  __shared__ __align__(128) uint32_t buf[2][kElemsPerIter];
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ cuda::barrier<cuda::thread_scope_block> bar[2];
  int tid = threadIdx.x;
  if (tid == 0) {
    init(&bar[0], 64);
    init(&bar[1], 64);
  }
  __syncthreads();

  uint32_t acc[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    int st = it & 1;
    if (tid >= 32) {
      int pt = tid - 32;
      cuda::memcpy_async(&buf[st][pt * 4], in + it * kElemsPerIter + pt * 4,
                         sizeof(uint32_t) * 4, bar[st]);
      bar[st].arrive_and_wait();
    } else {
      bar[st].arrive_and_wait();
      for (int l = 0; l < 4; ++l) {
        acc[l] += buf[st][tid * 4 + l] * static_cast<uint32_t>(it + 1);
      }
    }
    __syncthreads();
  }
  if (tid < 32) {
    for (int l = 0; l < 4; ++l) {
      out[tid * 4 + l] = acc[l];
    }
  }
}

// Positive Case 2: Inline PTX cp.async.cg + cp.async.mbarrier.arrive.noinc + acquire/release mbarrier
__global__ void test_ptx_acq(const uint32_t* __restrict__ in, uint32_t* __restrict__ out) {
  __shared__ __align__(128) uint32_t buf[2][kElemsPerIter];
  __shared__ uint64_t full[2], empty[2];
  int tid = threadIdx.x;
  auto u32 = [](const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); };
  if (tid == 0) {
    for (int s = 0; s < 2; ++s) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;\n" :: "r"(u32(&full[s])) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 32;\n" :: "r"(u32(&empty[s])) : "memory");
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  uint32_t acc[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    int st = it & 1;
    uint32_t pph = ((it >> 1) & 1) ^ 1;
    uint32_t cph = (it >> 1) & 1;
    if (tid >= 32) {
      int pt = tid - 32;
      asm volatile(
          "{\n.reg .pred p;\nL1:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n@!p bra L1;\n}\n"
          :: "r"(u32(&empty[st])), "r"(pph) : "memory");
      asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16;\n"
                   :: "r"(u32(&buf[st][pt * 4])), "l"(in + it * kElemsPerIter + pt * 4) : "memory");
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"
                   :: "r"(u32(&full[st])) : "memory");
    } else {
      asm volatile(
          "{\n.reg .pred p;\nL2:\nmbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n@!p bra L2;\n}\n"
          :: "r"(u32(&full[st])), "r"(cph) : "memory");
      for (int l = 0; l < 4; ++l) {
        acc[l] += buf[st][tid * 4 + l] * static_cast<uint32_t>(it + 1);
      }
      asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                   :: "r"(u32(&empty[st])) : "memory");
    }
  }
  if (tid < 32) {
    for (int l = 0; l < 4; ++l) {
      out[tid * 4 + l] = acc[l];
    }
  }
}

// Negative Control: DELIBERATELY OMITS synchronization between producer write & consumer read
// to prove compute-sanitizer racecheck (both default and --racecheck-memcpy-async no) IS active.
__global__ void test_negative_missing_wait(const uint32_t* __restrict__ in, uint32_t* __restrict__ out) {
  __shared__ __align__(128) uint32_t buf[kElemsPerIter];
  int tid = threadIdx.x;
  if (tid < 32) {
    for (int l = 0; l < 4; ++l) buf[tid * 4 + l] = 0u;
  }
  __syncthreads();

  uint32_t acc[4] = {0u, 0u, 0u, 0u};
#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    if (tid >= 32) {
      int pt = tid - 32;
      // Deliberate unsynchronized regular SMEM write (no barrier before consumer read!)
      for (int l = 0; l < 4; ++l) {
        buf[pt * 4 + l] = in[it * kElemsPerIter + pt * 4 + l];
      }
    } else {
      // Deliberately missing barrier wait -> genuine RAW/WAR race!
      for (int l = 0; l < 4; ++l) {
        acc[l] += buf[tid * 4 + l] * static_cast<uint32_t>(it + 1);
      }
    }
  }
  if (tid < 32) {
    for (int l = 0; l < 4; ++l) out[tid * 4 + l] = acc[l];
  }
}

static int verify_all(const char* name, const uint32_t* got, const uint32_t* ref) {
  int mismatches = 0;
  for (int i = 0; i < kElemsPerIter; ++i) {
    if (got[i] != ref[i]) {
      if (mismatches < 4) {
        fprintf(stderr, "[%s] MISMATCH at idx=%d: got=0x%08x expected=0x%08x\n",
                name, i, got[i], ref[i]);
      }
      ++mismatches;
    }
  }
  printf("[%s] verified %d/%d elements exact match (mismatches=%d)\n",
         name, kElemsPerIter - mismatches, kElemsPerIter, mismatches);
  return mismatches == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
  bool run_neg = (argc > 1 && std::strcmp(argv[1], "--negative-control") == 0);

  uint32_t h_in[kIters * kElemsPerIter];
  uint32_t h_ref[kElemsPerIter] = {0};
  for (int it = 0; it < kIters; ++it) {
    for (int tid = 0; tid < 32; ++tid) {
      for (int l = 0; l < 4; ++l) {
        uint32_t v = pattern_val(it, tid, l);
        h_in[it * kElemsPerIter + tid * 4 + l] = v;
        h_ref[tid * 4 + l] += v * static_cast<uint32_t>(it + 1);
      }
    }
  }

  uint32_t *d_in = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(h_in)));
  CUDA_CHECK(cudaMalloc(&d_out1, kElemsPerIter * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_out2, kElemsPerIter * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_out1, 0, kElemsPerIter * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_out2, 0, kElemsPerIter * sizeof(uint32_t)));

  int rc = 0;
  if (run_neg) {
    printf("=== Running NEGATIVE CONTROL (deliberately missing sync -> expect racecheck errors) ===\n");
    test_negative_missing_wait<<<1, 64>>>(d_in, d_out1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
  } else {
    printf("=== Running POSITIVE CASE 1: test_libcu (official CCCL cuda::memcpy_async + cuda::barrier) ===\n");
    test_libcu<<<1, 64>>>(d_in, d_out1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("=== Running POSITIVE CASE 2: test_ptx_acq (cp.async.cg + cp.async.mbarrier.arrive.noinc) ===\n");
    test_ptx_acq<<<1, 64>>>(d_in, d_out2);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    uint32_t h_out1[kElemsPerIter], h_out2[kElemsPerIter];
    CUDA_CHECK(cudaMemcpy(h_out1, d_out1, sizeof(h_out1), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out2, d_out2, sizeof(h_out2), cudaMemcpyDeviceToHost));
    rc |= verify_all("test_libcu", h_out1, h_ref);
    rc |= verify_all("test_ptx_acq", h_out2, h_ref);
  }

  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out1));
  CUDA_CHECK(cudaFree(d_out2));
  return rc;
}
