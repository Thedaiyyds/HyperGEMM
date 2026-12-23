"""M1 Dense FP8 block-scale NT GEMM benchmark (cold/hot 128 MiB L2 flush, NVML logged)."""
import argparse
import csv
import os
import sys
import warnings

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.append(ROOT)
try:
    import hypergemm  # noqa: F401 - prefer installed wheel
except ImportError:
    sys.path.append(os.path.join(ROOT, "python"))

import torch
import hypergemm
from benchmarks.common import L2Flusher, bench_cold_hot, nvml_snapshot
from tests.ref import quant_fp8_128x128, quant_fp8_1x128

SHAPES = [
    ("sq_2048", 2048, 2048, 2048),
    ("sq_4096", 4096, 4096, 4096),
    ("sq_8192", 8192, 8192, 8192),
    ("qwen3_qkv_M1", 1, 5120, 2048),
    ("qwen3_qkv_M16", 16, 5120, 2048),
    ("qwen3_qkv_M64", 64, 5120, 2048),
    ("qwen3_qkv_M256", 256, 5120, 2048),
    ("qwen3_qkv_M1024", 1024, 5120, 2048),
    ("qwen3_qkv_M4096", 4096, 5120, 2048),
    ("qwen3_235_qkv", 4096, 9216, 4096),
    ("dsv3_lin_M1024", 1024, 7168, 7168),
    ("dsv3_lin_M4096", 4096, 4096, 7168),
    ("mixtral_gup_M256", 256, 28672, 4096),
    ("mixtral_gup_M512", 512, 28672, 4096),
]

VARIANT_NAMES = {
    -1: "auto",
    0: "V0_128x128x128_s3",
    1: "V1_128x128x64_s6",
    2: "V2_128x64x128_s4",
    3: "V3_64x128x128_s4",
    4: "V4_32x128x128_s4",
    5: "V5_16x128x128_s5",
}


def try_import_baselines():
    fi = None
    dg = None
    try:
        import flashinfer.gemm as fg
        fi = fg
    except Exception:
        pass
    dg_dir = os.environ.get("HYPERGEMM_DEEPGEMM_DIR", "")
    if dg_dir and os.path.isdir(dg_dir):
        sys.path.insert(0, dg_dir)
        try:
            import deep_gemm
            dg = deep_gemm
        except Exception:
            pass
    return fi, dg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablate", action="store_true", help="sweep variants 0..5 on all shapes")
    ap.add_argument("--layouts", default="MK,KM", help="a_scale layouts to test")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs/experiments/m1_dense/bench_dense.csv"))
    ap.add_argument("--with-baselines", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fl = L2Flusher(128)
    print(f"GPU: {hypergemm.device_info()}")
    print(f"NVML: {nvml_snapshot()}")
    fi, dg = try_import_baselines() if args.with_baselines else (None, None)

    variants = list(range(6)) if args.ablate else [-1]
    layouts = args.layouts.split(",")

    with open(args.out, "w", newline="") as f:
        cw = csv.writer(f)
        cw.writerow(["shape", "M", "N", "K", "backend", "a_layout", "cold_us", "cold_iqr", "hot_us", "tflops_cold", "tflops_hot", "gbs_cold"])
        for sname, M, N, K in SHAPES:
            torch.manual_seed(42)
            a_bf = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5
            b_bf = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05
            aq, as_mk = quant_fp8_1x128(a_bf)
            bq, bs_nk = quant_fp8_128x128(b_bf)
            as_km = as_mk.t().contiguous()
            bs_kn = bs_nk.t().contiguous()
            out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
            flops = 2.0 * M * N * K
            bytes_rw = M * K + N * K + 2.0 * M * N + 4.0 * (M * (K // 128) + (N // 128) * (K // 128))
            del a_bf, b_bf

            print(f"\n=== {sname} ({M}x{N}x{K}) ===", flush=True)
            for lay in layouts:
                sa = as_mk if lay == "MK" else as_km
                for v in variants:
                    if args.ablate and M <= 16 and v in (0, 1, 2):
                        continue
                    def _hg():
                        return torch.ops.hypergemm.fp8_gemm_nt_out(aq, bq, sa, bs_nk, out, lay, "NK", v)
                    st = bench_cold_hot(_hg, fl, cold_iters=20, hot_iters=20)
                    tfc = flops / (st["cold_us"] * 1e6)
                    tfh = flops / (st["hot_us"] * 1e6)
                    gbs = bytes_rw / (st["cold_us"] * 1e3)
                    print(f"  {VARIANT_NAMES[v]:20s} {lay} | cold={st['cold_us']:7.1f} us (iqr={st['cold_iqr']:4.1f}) hot={st['hot_us']:7.1f} | {tfc:6.1f} TF (hot {tfh:6.1f}) | {gbs:5.1f} GB/s", flush=True)
                    cw.writerow([sname, M, N, K, VARIANT_NAMES[v], lay, f"{st['cold_us']:.2f}", f"{st['cold_iqr']:.2f}", f"{st['hot_us']:.2f}", f"{tfc:.2f}", f"{tfh:.2f}", f"{gbs:.1f}"])
                    f.flush()

            if fi is not None:
                for smode, sa, sb in [("K", as_mk, bs_nk), ("MN", as_km, bs_kn)]:
                    try:
                        def _fi():
                            return fi.gemm_fp8_nt_groupwise(aq, bq, sa, sb, scale_major_mode=smode, out=out, backend="cutlass")
                        st = bench_cold_hot(_fi, fl, cold_iters=15, hot_iters=15)
                        tfc = flops / (st["cold_us"] * 1e6)
                        print(f"  {'fi_cutlass_fp32':20s} {smode:2s} | cold={st['cold_us']:7.1f} us | {tfc:6.1f} TF", flush=True)
                        cw.writerow([sname, M, N, K, "fi_cutlass_fp32", smode, f"{st['cold_us']:.2f}", f"{st['cold_iqr']:.2f}", f"{st['hot_us']:.2f}", f"{tfc:.2f}", f"{flops/(st['hot_us']*1e6):.2f}", f"{bytes_rw/(st['cold_us']*1e3):.1f}"])
                    except Exception as ex:
                        print(f"  fi_cutlass {smode} FAIL: {str(ex).splitlines()[0][:80]}")

            if dg is not None:
                try:
                    dg_dir = os.environ.get("HYPERGEMM_DEEPGEMM_DIR", "")
                    if dg_dir and os.path.join(dg_dir, "tests") not in sys.path:
                        sys.path.insert(0, os.path.join(dg_dir, "tests"))
                    from generators import MajorTypeAB, QuantConfig as DGQC, cast_fp8_fp4_with_major
                    qcfg = DGQC((128, 128, False, False))
                    recipe, ra, rb = qcfg.get_recipes(is_wgrad=False)
                    a_dg = cast_fp8_fp4_with_major(torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.5, MajorTypeAB.KMajor, 128, False, True)
                    b_dg = cast_fp8_fp4_with_major(torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.05, MajorTypeAB.KMajor, 128, False, True, use_block_cast_for_fp8=True)
                    def _dg2():
                        dg.fp8_fp4_gemm_nt(a_dg, b_dg, out, disable_ue8m0_cast=False, recipe=recipe, recipe_a=ra, recipe_b=rb)
                    st = bench_cold_hot(_dg2, fl, cold_iters=15, hot_iters=15)
                    tfc = flops / (st["cold_us"] * 1e6)
                    print(f"  {'deepgemm_ue8m0':20s} -- | cold={st['cold_us']:7.1f} us | {tfc:6.1f} TF", flush=True)
                    cw.writerow([sname, M, N, K, "deepgemm_ue8m0", "UE8M0", f"{st['cold_us']:.2f}", f"{st['cold_iqr']:.2f}", f"{st['hot_us']:.2f}", f"{tfc:.2f}", f"{flops/(st['hot_us']*1e6):.2f}", f"{bytes_rw/(st['cold_us']*1e3):.1f}"])
                    del a_dg, b_dg
                except Exception as ex:
                    print(f"  deepgemm FAIL: {str(ex).splitlines()[0][:100]}")

            del aq, bq, as_mk, bs_nk, as_km, bs_kn, out
            torch.cuda.empty_cache()

    print(f"\nNVML_END: {nvml_snapshot()}")
    print(f"DONE -> {args.out}")


if __name__ == "__main__":
    main()
