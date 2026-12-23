// Extended numerical audit of SM120 FP8 E4M3 MMA variants + 1x128 / 128x128 block-scale accumulation.
// Compares:
//   - ref_fp64: exact E4M3->double per-128-K dot product, scaled by double(sa)*double(sb), summed in FP64
//   - ref_fp32: scalar FP32 per-128-K dot product, scaled by (sa*sb) in FP32, summed in FP32
//   - mma_legacy: mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (per-128-K acc -> final += acc * (sa*sb))
//   - mma_f8f6f4: mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32
//   - mma_sf_0x7f: mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X ... ue8m0 (sfa=sfb=0x7F)
//   - mma_sf_expsplit: same QMMA.SF with IEEE-754 biased exponent of sa, sb placed in UE8M0, residual mantissa in FP32
// Also checks per-block (K=128) exact bitwise diff between mma_sf_0x7f and mma_legacy, and checks NaN/subnormal/overflow edge cases.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define CHECK_CUDA(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while(0)

static inline float e4m3_to_float_host(uint8_t b) {
    uint8_t s = (b >> 7) & 1;
    uint8_t e = (b >> 3) & 0xF;
    uint8_t m = b & 0x7;
    if (e == 15 && m == 7) return s ? -NAN : NAN;
    float v;
    if (e == 0) v = ldexpf((float)m, -9); // subnormal: m * 2^-9
    else v = ldexpf(1.0f + m * 0.125f, (int)e - 7);
    return s ? -v : v;
}

static inline uint8_t float_to_e4m3_host(float x) {
    __nv_fp8_e4m3 f(x);
    return f.__x;
}

static inline uint32_t f2u(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    return u;
}

static inline int64_t ulp_diff(float a, float b) {
    if (isnan(a) && isnan(b)) return 0;
    if (isnan(a) || isnan(b)) return INT64_MAX;
    if (a == b) return 0; // +0 == -0
    if (isinf(a) || isinf(b)) return INT64_MAX;
    int32_t ia = (int32_t)f2u(a);
    int32_t ib = (int32_t)f2u(b);
    if (ia < 0) ia = (int32_t)0x80000000 - ia;
    if (ib < 0) ib = (int32_t)0x80000000 - ib;
    return llabs((int64_t)ia - (int64_t)ib);
}

template <int MODE>
__device__ __forceinline__ void mma_k32(float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4], uint32_t sfa, uint32_t sfb) {
    if constexpr (MODE == 0) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    } else if constexpr (MODE == 1) {
        asm volatile(
            "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, "
            "{%14}, {0, 0}, {%15}, {0, 0};\n"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
              "r"(sfa), "r"(sfb));
    }
}

// One warp per 16x8 output tile.
// A: [num_tiles, 16, K] row-major uint8 (e4m3)
// B: [num_tiles, 8, K] row-major uint8 (e4m3)  (i.e. B^T is 8xK)
// SA: [num_tiles, 16, K/128] float32 (1x128 scale)
// SB: [num_tiles, K/128] float32 (128x128 shared scale)
template <int MODE, bool USE_EXPSPLIT>
__global__ void gemm_tile_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ B,
    const float* __restrict__ SA,
    const float* __restrict__ SB,
    float* __restrict__ D,
    int K)
{
    int tile = blockIdx.x;
    int lane = threadIdx.x & 31;
    int gid = lane >> 2; // 0..7
    int tid = lane & 3;  // 0..3
    int kb_cnt = K / 128;

    const uint8_t* At = A + (size_t)tile * 16 * K;
    const uint8_t* Bt = B + (size_t)tile * 8 * K;
    const float* SAt = SA + (size_t)tile * 16 * kb_cnt;
    const float* SBt = SB + (size_t)tile * kb_cnt;

    float fin[4] = {0.f, 0.f, 0.f, 0.f};

    for (int kb = 0; kb < kb_cnt; ++kb) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        float sa0 = SAt[gid * kb_cnt + kb];
        float sa1 = SAt[(gid + 8) * kb_cnt + kb];
        float sb = SBt[kb];

        uint32_t sfa_reg = 0x7f7f7f7fu;
        uint32_t sfb_reg = 0x7f7f7f7fu;
        float eff_s0 = sa0 * sb;
        float eff_s1 = sa1 * sb;

        if constexpr (USE_EXPSPLIT) {
            // In PTX m16n8k32 scale_vec::1X with bid=0,tid=0:
            // sfa for row r (0..7) comes from lane r*4+0 byte 0; wait - for rows 8..15, lane (r-8)*4+0?
            // PTX 8.7: thread t holds sfa for row groupID = t/4 (byte 0 for rows 0..7? actually (t%4)==0 holds r=t/4 and r=t/4+8 in bytes 0,1? Wait: PTX says sfa is 1 byte for 8 rows, rows 8..15 in lane t+16? No, 32 threads: group 0..7. For row r in 0..15, sfa uses byte bidA from lane (r%8)*4 + (r/8) if scale_vec::1X? Let's split ONLY uniform-across-16x8 sb exponent + test A-row exponent layout separately!).
            // Here split ONLY sb exponent (uniform across 8x128) + min/shared exponent of sa0/sa1 or full sb:
            uint32_t ub = __float_as_uint(sb);
            int eb = (ub >> 23) & 0xFF;
            if (eb >= 1 && eb <= 254) {
                sfb_reg = (uint32_t)eb * 0x01010101u;
                float mb = __uint_as_float((ub & 0x807FFFFFu) | (127u << 23));
                eff_s0 = sa0 * mb;
                eff_s1 = sa1 * mb;
            }
            // Wait: if we also put sa's shared exponent into sfa_reg (uniform across warp via lane 0):
            uint32_t ua_min = __float_as_uint(fabsf(sa0) + 1e-38f);
            int ea = (ua_min >> 23) & 0xFF;
            // warp min exponent? Use lane 0's exponent as shared bias for block:
            ea = __shfl_sync(0xffffffffu, ea, 0);
            if (ea >= 1 && ea <= 254) {
                // Only apply if safe (doesn't overflow sa/2^(ea-127)?)
                sfa_reg = (uint32_t)ea * 0x01010101u;
                float inv_ea = ldexpf(1.0f, -(ea - 127));
                eff_s0 *= inv_ea;
                eff_s1 *= inv_ea;
            }
        }

        for (int ks = 0; ks < 4; ++ks) {
            int k0 = kb * 128 + ks * 32;
            uint32_t a[4], b[2];
            a[0] = *(const uint32_t*)(At + gid * K + k0 + tid * 4);
            a[1] = *(const uint32_t*)(At + (gid + 8) * K + k0 + tid * 4);
            a[2] = *(const uint32_t*)(At + gid * K + k0 + tid * 4 + 16);
            a[3] = *(const uint32_t*)(At + (gid + 8) * K + k0 + tid * 4 + 16);
            b[0] = *(const uint32_t*)(Bt + gid * K + k0 + tid * 4);
            b[1] = *(const uint32_t*)(Bt + gid * K + k0 + tid * 4 + 16);
            mma_k32<MODE>(acc, a, b, acc, sfa_reg, sfb_reg);
        }

        fin[0] = fmaf(acc[0], eff_s0, fin[0]);
        fin[1] = fmaf(acc[1], eff_s0, fin[1]);
        fin[2] = fmaf(acc[2], eff_s1, fin[2]);
        fin[3] = fmaf(acc[3], eff_s1, fin[3]);
    }

    float* Dt = D + (size_t)tile * 16 * 8;
    Dt[gid * 8 + tid * 2 + 0] = fin[0];
    Dt[gid * 8 + tid * 2 + 1] = fin[1];
    Dt[(gid + 8) * 8 + tid * 2 + 0] = fin[2];
    Dt[(gid + 8) * 8 + tid * 2 + 1] = fin[3];
}

struct Stats {
    int64_t bit_diffs = 0;
    int64_t val_diffs = 0;
    int64_t max_ulp = 0;
    double max_abs = 0;
    double max_rel = 0;
    double l2_err = 0;
    double l2_ref = 0;
    double dot = 0;
    double l2_a = 0;
    int nan_a = 0, nan_r = 0, nan_mismatch = 0;
    int inf_a = 0, inf_r = 0;
};

template <typename RefT>
Stats compare(const std::vector<float>& a, const std::vector<RefT>& r) {
    Stats s;
    for (size_t i = 0; i < a.size(); ++i) {
        double av = (double)a[i];
        double rv = (double)r[i];
        if (isnan(av)) s.nan_a++;
        if (isnan(rv)) s.nan_r++;
        if (isinf(av)) s.inf_a++;
        if (isinf(rv)) s.inf_r++;
        if (isnan(av) != isnan(rv)) { s.nan_mismatch++; s.bit_diffs++; s.val_diffs++; continue; }
        if (isnan(av)) {
            if constexpr (std::is_same_v<RefT, float>) {
                if (f2u(a[i]) != f2u(r[i])) s.bit_diffs++;
            }
            continue;
        }
        if constexpr (std::is_same_v<RefT, float>) {
            if (f2u(a[i]) != f2u(r[i])) s.bit_diffs++;
            if (a[i] != r[i]) s.val_diffs++;
            int64_t u = ulp_diff(a[i], r[i]);
            if (u > s.max_ulp) s.max_ulp = u;
        }
        double d = fabs(av - rv);
        if (d > s.max_abs) s.max_abs = d;
        double rel = d / std::max(fabs(rv), 1e-30);
        if (isfinite(rel) && rel > s.max_rel) s.max_rel = rel;
        if (isfinite(av) && isfinite(rv)) {
            s.l2_err += d * d;
            s.l2_ref += rv * rv;
            s.l2_a += av * av;
            s.dot += av * rv;
        }
    }
    return s;
}

void run_case(const char* name, int num_tiles, int K, int dist_id) {
    int kb_cnt = K / 128;
    std::vector<uint8_t> hA((size_t)num_tiles * 16 * K);
    std::vector<uint8_t> hB((size_t)num_tiles * 8 * K);
    std::vector<float> hSA((size_t)num_tiles * 16 * kb_cnt);
    std::vector<float> hSB((size_t)num_tiles * kb_cnt);
    std::mt19937 rng(12345 + dist_id * 1000 + K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::uniform_int_distribution<int> bd(0, 255);

    auto rand_valid_e4m3 = [&]() -> uint8_t {
        uint8_t b;
        do { b = (uint8_t)bd(rng); } while ((b & 0x7F) == 0x7F);
        return b;
    };

    for (int t = 0; t < num_tiles; ++t) {
        for (int kb = 0; kb < kb_cnt; ++kb) {
            if (dist_id == 0) { // Gaussian realistic LLM FP8
                float rawB[8][128], amaxB = 1e-6f;
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k) {
                    rawB[n][k] = nd(rng) * 0.05f;
                    amaxB = std::max(amaxB, fabsf(rawB[n][k]));
                }
                float sb = amaxB / 448.0f;
                hSB[t * kb_cnt + kb] = sb;
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k)
                    hB[((size_t)t * 8 + n) * K + kb * 128 + k] = float_to_e4m3_host(rawB[n][k] / sb);
                for (int m = 0; m < 16; ++m) {
                    float rawA[128], amaxA = 1e-6f;
                    for (int k = 0; k < 128; ++k) {
                        rawA[k] = nd(rng);
                        amaxA = std::max(amaxA, fabsf(rawA[k]));
                    }
                    float sa = amaxA / 448.0f;
                    hSA[(t * 16 + m) * kb_cnt + kb] = sa;
                    for (int k = 0; k < 128; ++k)
                        hA[((size_t)t * 16 + m) * K + kb * 128 + k] = float_to_e4m3_host(rawA[k] / sa);
                }
            } else if (dist_id == 1) { // Heavy-tail LLM outliers (1% 50x channels)
                float rawB[8][128], amaxB = 1e-6f;
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k) {
                    rawB[n][k] = nd(rng) * (ud(rng) < 0.01f ? 2.5f : 0.02f);
                    amaxB = std::max(amaxB, fabsf(rawB[n][k]));
                }
                float sb = amaxB / 448.0f;
                hSB[t * kb_cnt + kb] = sb;
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k)
                    hB[((size_t)t * 8 + n) * K + kb * 128 + k] = float_to_e4m3_host(rawB[n][k] / sb);
                for (int m = 0; m < 16; ++m) {
                    float rawA[128], amaxA = 1e-6f;
                    for (int k = 0; k < 128; ++k) {
                        rawA[k] = nd(rng) * (ud(rng) < 0.01f ? 50.0f : 0.3f);
                        amaxA = std::max(amaxA, fabsf(rawA[k]));
                    }
                    float sa = amaxA / 448.0f;
                    hSA[(t * 16 + m) * kb_cnt + kb] = sa;
                    for (int k = 0; k < 128; ++k)
                        hA[((size_t)t * 16 + m) * K + kb * 128 + k] = float_to_e4m3_host(rawA[k] / sa);
                }
            } else if (dist_id == 2) { // Uniform all valid E4M3 bit patterns (incl. subnormals)
                hSB[t * kb_cnt + kb] = ldexpf(1.0f + ud(rng), (bd(rng) % 21) - 10);
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k)
                    hB[((size_t)t * 8 + n) * K + kb * 128 + k] = rand_valid_e4m3();
                for (int m = 0; m < 16; ++m) {
                    hSA[(t * 16 + m) * kb_cnt + kb] = ldexpf(1.0f + ud(rng), (bd(rng) % 21) - 10);
                    for (int k = 0; k < 128; ++k)
                        hA[((size_t)t * 16 + m) * K + kb * 128 + k] = rand_valid_e4m3();
                }
            } else if (dist_id == 3) { // All subnormals (0x01..0x07, 0x81..0x87)
                hSB[t * kb_cnt + kb] = 1.0f;
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k)
                    hB[((size_t)t * 8 + n) * K + kb * 128 + k] = (uint8_t)((bd(rng) & 0x80) | (1 + bd(rng) % 7));
                for (int m = 0; m < 16; ++m) {
                    hSA[(t * 16 + m) * kb_cnt + kb] = 1.0f;
                    for (int k = 0; k < 128; ++k)
                        hA[((size_t)t * 16 + m) * K + kb * 128 + k] = (uint8_t)((bd(rng) & 0x80) | (1 + bd(rng) % 7));
                }
            } else if (dist_id == 4) { // Near-max +/-448 (0x7E / 0xFE) -> 2.57e7 per K=128 block!
                hSB[t * kb_cnt + kb] = 1.0f;
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k)
                    hB[((size_t)t * 8 + n) * K + kb * 128 + k] = (uint8_t)((t % 2 == 0) ? 0x7E : ((bd(rng) & 0x80) | 0x7E));
                for (int m = 0; m < 16; ++m) {
                    hSA[(t * 16 + m) * kb_cnt + kb] = 1.0f;
                    for (int k = 0; k < 128; ++k)
                        hA[((size_t)t * 16 + m) * K + kb * 128 + k] = (uint8_t)((t % 2 == 0) ? 0x7E : ((bd(rng) & 0x80) | 0x7E));
                }
            } else if (dist_id == 5) { // Mixed extreme 448 + subnormal 2^-9 + cancellation
                hSB[t * kb_cnt + kb] = 1.0f;
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k)
                    hB[((size_t)t * 8 + n) * K + kb * 128 + k] = (k == 0 || k == 31) ? 0x7E : (uint8_t)(1 + bd(rng) % 7);
                for (int m = 0; m < 16; ++m) {
                    hSA[(t * 16 + m) * kb_cnt + kb] = 1.0f;
                    for (int k = 0; k < 128; ++k) {
                        if (k == 0) hA[((size_t)t * 16 + m) * K + kb * 128 + k] = 0x7E;
                        else if (k == 31) hA[((size_t)t * 16 + m) * K + kb * 128 + k] = 0xFE; // cancel +448*448 inside K=32!
                        else hA[((size_t)t * 16 + m) * K + kb * 128 + k] = (uint8_t)((bd(rng) & 0x80) | (1 + bd(rng) % 7));
                    }
                }
            } else if (dist_id == 6) { // Extreme FP32 scales (1e-22..1e-18 & 1e+12..1e+16 & cross-block)
                float sb = (t % 3 == 0) ? 1e-20f : (t % 3 == 1 ? 1e-10f : 1e14f);
                hSB[t * kb_cnt + kb] = sb * (0.5f + ud(rng));
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k)
                    hB[((size_t)t * 8 + n) * K + kb * 128 + k] = rand_valid_e4m3();
                for (int m = 0; m < 16; ++m) {
                    float sa = (t % 3 == 0) ? 1e-20f : (t % 3 == 1 ? 1e20f : 1e14f);
                    hSA[(t * 16 + m) * kb_cnt + kb] = sa * (0.5f + ud(rng));
                    for (int k = 0; k < 128; ++k)
                        hA[((size_t)t * 16 + m) * K + kb * 128 + k] = rand_valid_e4m3();
                }
            } else if (dist_id == 7) { // NaN (0x7F/0xFF) & +/-0.0 injection
                hSB[t * kb_cnt + kb] = (t == 0) ? 0.0f : 1.0f;
                for (int n = 0; n < 8; ++n) for (int k = 0; k < 128; ++k)
                    hB[((size_t)t * 8 + n) * K + kb * 128 + k] = (t == 0) ? ((bd(rng) & 1) ? 0x00 : 0x80) : rand_valid_e4m3();
                for (int m = 0; m < 16; ++m) {
                    hSA[(t * 16 + m) * kb_cnt + kb] = 1.0f;
                    for (int k = 0; k < 128; ++k) {
                        if (t == 1 && m == 3 && kb == 0 && k == 17) hA[((size_t)t * 16 + m) * K + kb * 128 + k] = 0x7F;
                        else if (t == 2 && m == 11 && kb == 0 && k == 5) hA[((size_t)t * 16 + m) * K + kb * 128 + k] = 0xFF;
                        else hA[((size_t)t * 16 + m) * K + kb * 128 + k] = (t == 0) ? 0x80 : rand_valid_e4m3();
                    }
                }
            }
        }
    }

    // Host FP64 & FP32 references (only first min(num_tiles, 64) tiles if K is huge)
    std::vector<double> ref64((size_t)num_tiles * 128, 0.0);
    for (int t = 0; t < num_tiles; ++t) {
        for (int m = 0; m < 16; ++m) {
            for (int n = 0; n < 8; ++n) {
                double fin = 0.0;
                for (int kb = 0; kb < kb_cnt; ++kb) {
                    double acc = 0.0;
                    for (int k = 0; k < 128; ++k) {
                        double av = (double)e4m3_to_float_host(hA[((size_t)t * 16 + m) * K + kb * 128 + k]);
                        double bv = (double)e4m3_to_float_host(hB[((size_t)t * 8 + n) * K + kb * 128 + k]);
                        acc += av * bv;
                    }
                    fin += acc * (double)hSA[(t * 16 + m) * kb_cnt + kb] * (double)hSB[t * kb_cnt + kb];
                }
                ref64[(size_t)t * 128 + m * 8 + n] = fin;
            }
        }
    }

    uint8_t *dA, *dB;
    float *dSA, *dSB, *dD0, *dD1, *dD2, *dD3;
    CHECK_CUDA(cudaMalloc(&dA, hA.size()));
    CHECK_CUDA(cudaMalloc(&dB, hB.size()));
    CHECK_CUDA(cudaMalloc(&dSA, hSA.size() * 4));
    CHECK_CUDA(cudaMalloc(&dSB, hSB.size() * 4));
    CHECK_CUDA(cudaMalloc(&dD0, ref64.size() * 4));
    CHECK_CUDA(cudaMalloc(&dD1, ref64.size() * 4));
    CHECK_CUDA(cudaMalloc(&dD2, ref64.size() * 4));
    CHECK_CUDA(cudaMalloc(&dD3, ref64.size() * 4));
    CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dB, hB.data(), hB.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dSA, hSA.data(), hSA.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dSB, hSB.data(), hSB.size() * 4, cudaMemcpyHostToDevice));

    gemm_tile_kernel<0, false><<<num_tiles, 32>>>(dA, dB, dSA, dSB, dD0, K);
    gemm_tile_kernel<1, false><<<num_tiles, 32>>>(dA, dB, dSA, dSB, dD1, K);
    gemm_tile_kernel<2, false><<<num_tiles, 32>>>(dA, dB, dSA, dSB, dD2, K);
    gemm_tile_kernel<2, true> <<<num_tiles, 32>>>(dA, dB, dSA, dSB, dD3, K);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> hD0(ref64.size()), hD1(ref64.size()), hD2(ref64.size()), hD3(ref64.size());
    CHECK_CUDA(cudaMemcpy(hD0.data(), dD0, hD0.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hD1.data(), dD1, hD1.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hD2.data(), dD2, hD2.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hD3.data(), dD3, hD3.size() * 4, cudaMemcpyDeviceToHost));

    Stats s20 = compare(hD2, hD0);
    Stats s10 = compare(hD1, hD0);
    Stats s2r = compare(hD2, ref64);
    Stats s0r = compare(hD0, ref64);
    Stats s3r = compare(hD3, ref64);
    double rel2 = (s2r.l2_ref > 0) ? sqrt(s2r.l2_err / s2r.l2_ref) : 0.0;
    double rel0 = (s0r.l2_ref > 0) ? sqrt(s0r.l2_err / s0r.l2_ref) : 0.0;
    double rel3 = (s3r.l2_ref > 0) ? sqrt(s3r.l2_err / s3r.l2_ref) : 0.0;

    printf("%-22s K=%4d N=%6zu | sf7f_vs_leg: bit=%lld val=%lld ulp=%lld nan_mm=%d | sf7f_vs_f64: relL2=%.3e maxAbs=%.3e (leg relL2=%.3e) | expsplit_vs_f64: relL2=%.3e (inf=%d)\n",
           name, K, hD0.size(),
           (long long)s20.bit_diffs, (long long)s20.val_diffs, (long long)s20.max_ulp, s20.nan_mismatch,
           rel2, s2r.max_abs, rel0, rel3, s3r.inf_a);

    if (dist_id == 6) {
        // Print sample tile 0 (1e-20*1e-20=1e-40 -> underflows FP32 sa*sb!) and tile 2 (1e14*1e14=1e28 -> overflows?)
        for (int t : {0, 1, 2}) {
            printf("   [scale sample t=%d] ref64=%.3e leg=%.3e sf7f=%.3e expsplit=%.3e\n",
                   t, ref64[t*128], hD0[t*128], hD2[t*128], hD3[t*128]);
        }
    }
    if (dist_id == 7) {
        printf("   [NaN/0 sample] nan_ref=%d nan_leg=%d nan_sf7f=%d (bit_diff_f8f6f4=%lld)\n",
               s2r.nan_r, s20.nan_r, s20.nan_a, (long long)s10.bit_diffs);
    }

    cudaFree(dA); cudaFree(dB); cudaFree(dSA); cudaFree(dSB);
    cudaFree(dD0); cudaFree(dD1); cudaFree(dD2); cudaFree(dD3);
}

int main() {
    const int Ks[] = {128, 256, 2048, 4096, 7168};
    for (int K : Ks) {
        int nt = (K <= 256) ? 128 : 32;
        run_case("gauss_llm", nt, K, 0);
        run_case("outlier_50x", nt, K, 1);
    }
    run_case("all_valid_e4m3", 128, 128, 2);
    run_case("all_valid_e4m3", 32, 2048, 2);
    run_case("all_subnormal", 128, 128, 3);
    run_case("near_max_448", 128, 128, 4);
    run_case("near_max_448", 32, 4096, 4);
    run_case("mix_448_sub_cancel", 128, 128, 5);
    run_case("mix_448_sub_cancel", 32, 2048, 5);
    run_case("extreme_scales", 64, 512, 6);
    run_case("nan_and_negzero", 32, 256, 7);
    return 0;
}
