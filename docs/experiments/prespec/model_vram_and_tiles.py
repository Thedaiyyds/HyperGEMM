"""Analytical VRAM, Roofline regime, and heterogeneous-tile feasibility model for SM120.

Uses Phase-1 verified RTX 5060 Ti empirical ceilings (426.1 GB/s DRAM, 1800 GB/s L2,
105.1 TF legacy QMMA, 205.0 TF QMMA.SF) and exact HF checkpoint sizes where fetched.
"""
import math
import numpy as np

# 1. Exact Qwen3-30B-A3B-FP8 VRAM audit (from HF safetensors index: 32,444,792,832 B)
ckpt_bytes = 32_444_792_832
ckpt_gib = ckpt_bytes / (1024**3)
# Qwen3-30B-A3B: 48 layers, 4 KV heads, head_dim=128, BF16 (2B) * 2 (K+V)
kv_b_per_tok = 48 * 2 * 4 * 128 * 2
print("=== 1. Qwen3-30B-A3B-FP8 Exact VRAM Breakdown ===")
print(f"Checkpoint safetensors total_size: {ckpt_bytes:,} B = {ckpt_gib:.3f} GiB")
print(f"KV cache (BF16) per token: {kv_b_per_tok/1024:.1f} KiB/tok")
for ctx in (1024, 4096, 16384, 32768, 40960):
    kv_gib = ctx * kv_b_per_tok / (1024**3)
    # Typical vLLM overhead: CUDA context ~0.8 GiB + activations/workspace/cudagraph ~1.5-2.5 GiB
    tot_lo = ckpt_gib + kv_gib + 1.8
    tot_hi = ckpt_gib + kv_gib + 3.0
    print(f"  ctx={ctx:5d}: KV={kv_gib:5.2f} GiB | total_est={tot_lo:5.2f}-{tot_hi:5.2f} GiB | fits_5090(31.8GiB)? {'TIGHT/NO' if tot_lo>29.5 else 'YES'} | fits_PRO6000(95GiB)? YES")

# Also single MoE layer weight sizes (FP8 + FP32 128x128 scale)
print("\n=== 2. Single MoE Layer Footprint & Regime Ridge (RTX 5060 Ti: 426.1 GB/s, 205 TF QMMA.SF) ===")
BW = 426.1e9
L2_BW = 1800e9
TF_SF = 205.0e12
TF_LEG = 105.1e12
BPW_FP8 = 1.0 + 4.0 / (128 * 128)
models = [
    ("Qwen3-30B-A3B (EP=1)",   128, 8, 2048,  768),
    ("Qwen3-235B-A22B (EP=1)", 128, 8, 4096, 1536),
    ("Qwen3-235B-A22B (EP=8)",  16, 1, 4096, 1536), # 1/8 experts, same M_tot=T_global
    ("DeepSeek-V3 (EP=1)",     256, 8, 7168, 2048),
    ("DeepSeek-V3 (EP=8)",      32, 1, 7168, 2048),
    ("Mixtral-8x7B (EP=1)",      8, 2, 4096, 14336),
]
for name, E, k, H, I in models:
    w_layer = E * 3 * H * I * BPW_FP8
    w_fc1_exp = 2 * H * I * BPW_FP8
    # Uniform M_i ridge point where compute (2*M_i*3*H*I / TF) == weight read (3*H*I*BPW / BW)
    # => M_i_ridge = BPW * TF / (2 * BW)
    mi_ridge_sf = BPW_FP8 * TF_SF / (2 * BW)
    mi_ridge_leg = BPW_FP8 * TF_LEG / (2 * BW)
    T_ridge_sf = mi_ridge_sf * E / k
    # RTX 5090 (170 SM, ~4.72x compute, ~1700 GB/s est -> ~1.18x higher ridge)
    mi_ridge_5090 = mi_ridge_sf * (170 / 36) / (1700 / 426.1)
    # B-tile working set for 36 SMs (BN=128, K=H)
    b_tile_kib = 128 * H * BPW_FP8 / 1024
    ws_36sm_mib = b_tile_kib * 36 / 1024
    ws_170sm_mib = b_tile_kib * 170 / 1024
    print(f"  {name:24s}: layer={w_layer/1e9:5.2f} GB | 1exp_FC1={w_fc1_exp/1e6:5.1f} MB | B(128xH)={b_tile_kib:5.0f} KiB (36SM={ws_36sm_mib:4.1f} MiB, 170SM={ws_170sm_mib:5.1f} MiB) | T_ridge_sf={T_ridge_sf:6.0f} (M_i={mi_ridge_sf:.0f}, leg={mi_ridge_leg:.0f}, 5090~{mi_ridge_5090:.0f})")

# 3. Padding waste across Zipf alphas & SM120 SMEM/Register budget
print("\n=== 3. Padding Waste (% extra M-rows) under Static BM vs Heterogeneous/Elastic-M ===")
def zipf_counts(E, T, k, alpha):
    M_tot = T * k
    r = np.arange(1, E + 1, dtype=np.float64)
    p = r ** (-alpha); p /= p.sum()
    rem = M_tot; c = np.zeros(E, dtype=np.int64); act = np.ones(E, dtype=bool)
    while rem > 0:
        pa = p * act; pa /= pa.sum()
        raw = pa * rem
        add = np.minimum(np.floor(raw).astype(np.int64), T - c)
        if add.sum() == 0:
            idx = int(np.argmax(np.where(act & (c < T), raw - np.floor(raw), -1.0)))
            c[idx] += 1; rem -= 1
        else:
            c += add; rem -= int(add.sum())
        act = c < T
    return c.tolist()

for label, E, k, T, alpha in [
    ("Mixtral T=1024 a=1.0", 8, 2, 1024, 1.0),
    ("Mixtral T=1024 a=1.3", 8, 2, 1024, 1.3),
    ("Mixtral T=2048 a=1.0", 8, 2, 2048, 1.0),
    ("Qwen3-30B T=1024 a=1.0", 128, 8, 1024, 1.0),
    ("Qwen3-30B T=4096 a=1.0", 128, 8, 4096, 1.0),
    ("Qwen3-30B T=4096 a=1.3", 128, 8, 4096, 1.3),
    ("Qwen3-30B T=8192 a=1.0", 128, 8, 8192, 1.0),
    ("DSV3-EP8 T=4096 a=1.0", 32, 2, 4096, 1.0),
    ("DSV3-EP8 T=8192 a=1.0", 32, 2, 8192, 1.0),
]:
    c = zipf_counts(E, T, k, alpha)
    mv = sum(c)
    p128 = 100 * (sum(math.ceil(x/128)*128 for x in c) - mv) / mv
    p64  = 100 * (sum(math.ceil(x/64)*64 for x in c) - mv) / mv
    p32  = 100 * (sum(math.ceil(x/32)*32 for x in c) - mv) / mv
    # Hybrid: bulk 128 + tail rounded to {16, 32, 64, 128}
    def htile(x):
        if x == 0: return 0
        b = (x // 128) * 128
        r = x % 128
        if r == 0: return b
        for w in (16, 32, 64, 128):
            if r <= w: return b + w
    phyb = 100 * (sum(htile(x) for x in c) - mv) / mv
    # Elastic-M: last bulk absorbs tail <= 32 (so 128->160)
    def elastic_b_loads(x):
        if x == 0: return 0
        if x <= 128: return 1
        q, r = divmod(x, 128)
        return q if r <= 32 else q + 1
    b_stat = sum(math.ceil(x/128) for x in c)
    b_elas = sum(elastic_b_loads(x) for x in c)
    print(f"  {label:24s} min={min(c):3d} med={int(np.median(c)):3d} max={max(c):4d} | pad128={p128:5.1f}% pad64={p64:4.1f}% pad32={p32:4.1f}% | hyb={phyb:4.1f}% | B_loads: {b_stat:3d}->{b_elas:3d} ({100*(b_elas-b_stat)/b_stat:+5.1f}%)")

# 4. SM120 SMEM (99 KiB = 101,376 B) & Register File (65,536 regs/SM) Budget
print("\n=== 4. SM120 (99 KiB SMEM, 64K regs/SM) Tile Budget ===")
for BM, BN, BK, nw_math, nw_prod, stages in [
    (128, 128, 128, 8, 1, 2),
    (128, 128, 128, 8, 1, 3),
    (128, 128, 64,  8, 1, 4),
    (128, 128, 64,  8, 1, 5),
    (128, 64,  128, 4, 1, 3),
    (128, 64,  128, 8, 1, 3),
    (64,  128, 128, 4, 1, 3),
    (64,  128, 128, 8, 1, 3),
    (64,  64,  128, 4, 1, 4),
    (32,  128, 128, 4, 1, 4),
    (16,  128, 128, 4, 1, 4),
    (160, 128, 64,  8, 1, 4), # Elastic-M 128+32!
]:
    smem_a = BM * BK
    smem_b = BN * BK
    smem_sf = BM * 4 + 4 # 1x128 FP32 + 128x128 FP32 (tiny!)
    smem_tot = stages * (smem_a + smem_b + smem_sf) + 1024 # +1 KiB mbarriers
    # Dual accumulator FP32 (acc per K=128 + final_accum): 2 * BM * BN / (nw_math * 32)
    dual_acc_regs = 2 * BM * BN // (nw_math * 32)
    # Single acc + promoted-in-place via K=128 (still needs final_accum!)
    # Max regs per math thread using setmaxnreg (producer uses 24 or 40 regs/thread)
    prod_regs = nw_prod * 32 * 40
    max_math_regs = min(255, (65536 - prod_regs) // (nw_math * 32))
    # For 2 CTAs/SM:
    fits_2cta_smem = (smem_tot * 2 <= 101376)
    fits_1cta_smem = (smem_tot <= 101376)
    headroom = max_math_regs - dual_acc_regs
    print(f"  {BM:3d}x{BN:3d}x{BK:3d} s={stages} ({nw_math}m+{nw_prod}p) | SMEM={smem_tot/1024:5.1f} KiB ({'2CTA' if fits_2cta_smem else ('1CTA' if fits_1cta_smem else 'OVER')}) | dual_acc={dual_acc_regs:3d}r | max_m={max_math_regs:3d}r | headroom={headroom:4d}r")
