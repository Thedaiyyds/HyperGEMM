"""HyperGEMM f330215 offline evidence audit and optional SM120 reference replay.

Default mode reads M8 JSON only. GPU mode requires a trusted checkout, installed
wheel, pinned snapshot and M8 Pass 1 ref_canonical_L48 cache. No network calls.
The original tests/ref.py is used directly, with no threshold changes.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

DET = "C_HyperGEMM_fp32_det"
REF = "Ref_BlockFP8"
LIMIT, COS = 0.005, 0.9999


def audit(root):
    directory = root / "docs/experiments/m8_2_validation"
    on, off, end = [json.loads((directory / (name + ".json")).read_text())
                    for name in ("full48_layers_e8m0_on", "full48_layers_e8m0_off",
                                 "full48_logits_and_parity")]
    for source in (on, off):
        if ([r["layer"] for r in source["layers"]] != list(range(48))
                or source["seq_meta"] != on["seq_meta"]
                or source["revision"] != end["revision"]):
            raise ValueError("Inconsistent layer IDs, sequence metadata or revision")
    rows, best, passed = [], [], []
    for a, b in zip(on["layers"], off["layers"]):
        i = a["layer"]
        d = {**a["same_input_per_layer"], **b["same_input_per_layer"]}
        vals = {k: v["vs_Ref_BlockFP8_all"] for k, v in d.items() if k != REF}
        if len(vals) != 5 or any(v["nonfinite"] or not math.isfinite(v["rel_l2"])
                                 or not math.isfinite(v["cos"]) for v in vals.values()):
            raise ValueError(f"Missing or nonfinite data at layer {i}")
        m = vals[DET]
        rows.append(m)
        if m["rel_l2"] == min(x["rel_l2"] for x in vals.values()):
            best.append(i)
        if m["rel_l2"] <= LIMIT and m["cos"] >= COS:
            passed.append(i)
    err = [m["rel_l2"] for m in rows]
    print("Archive only. Different reference from tests/ref.py.")
    print("C lowest rel_l2 layers:", len(best), "within numeric bounds:", passed)
    print("mean", statistics.mean(err), "max", max(err), "layer", err.index(max(err)),
          "min cos", min(m["cos"] for m in rows))
    pairs = end["modes"]["natural_routing_48L"]["aggregate_pairwise"]
    for k, splits in pairs.items():
        if not (k.endswith("__vs__Ref_HighPrec") or k.startswith(DET + "__vs__")):
            continue
        for s in ("A_all576", "B_all576"):
            q = splits[s]
            z = q["target_logprob_abs_diff"]
            if z["n"] != 576:
                raise ValueError("Unexpected position count")
            print(k, s, "KL %.6f top1 %.4f dlp mean/p95/max %.6f %.6f %.6f" %
                  (q["kl_ref_to_cand"]["mean"], q["top1_agreement_rate"],
                   z["mean"], z["p95"], z["max"]))
    return on


def replay(args, archive):
    import torch
    import hypergemm
    sys.path.insert(0, str(args.repo / "scripts/m8_2_validation"))
    import run_full_48layer_validation as m8
    spec = importlib.util.spec_from_file_location("frozen_tests_ref", args.repo / "tests/ref.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    reader = m8.ShardedSafetensorsReader(str(args.snapshot))
    device = torch.device("cuda:0")
    lens = [s["seq_len"] for s in archive["seq_meta"]]
    print("Loaded", hypergemm.__file__, torch.cuda.get_device_name(0), torch.__version__)
    layers = list(range(48)) if args.layers == "all" else [int(v) for v in args.layers.split(",")]
    if len(set(layers)) != len(layers) or not all(0 <= i < 48 for i in layers):
        raise ValueError("Invalid or repeated layers")

    def metrics(a, b):
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise FloatingPointError("Nonfinite operand")
        return old.check_metrics(a, b)

    def get_layer(i):
        cache = args.cache / f"layer_{i:02d}.pt"
        data = torch.load(cache, map_location="cpu", weights_only=True)
        groups = [[x.to(device).contiguous() for x in data[k]]
                  for k in ("xmoe_seqs", "ids_seqs", "wts_seqs")]
        if any([int(x.shape[0]) for x in group] != lens for group in groups):
            raise ValueError("Wrong cache lengths")
        x, ids, w = [torch.cat(g) for g in groups]
        weights = m8.load_raw_layer_experts_sharded(reader, i, 128, device)
        if x.shape != (1160, 2048) or ids.shape != (1160, 8) or ids.shape != w.shape:
            raise ValueError("Wrong canonical input shape")
        if ids.min() < 0 or ids.max() >= 128:
            raise ValueError("Invalid expert")
        new = data["y_ref_q_bf16"].to(device)
        if new.shape != x.shape:
            raise ValueError("Wrong cache reference shape")
        # Match the sequence-by-sequence kernel sizes. Concatenate for metrics only.
        def launch(xs, scales=None):
            out = []
            for t, (a, tid, wt) in enumerate(zip(xs, groups[1], groups[2])):
                out.append(hypergemm.fused_moe_fp8(
                    a, *weights, tid, wt, deterministic=True, reduction_mode="fp32_det",
                    w1_order="gate_up", w_scale_layout="NK", a1_scale_layout="MK",
                    a1_scale=None if scales is None else scales[t]))
            return torch.cat(out)
        y = launch(groups[0])
        obs = metrics(y, new)
        recorded = archive["layers"][i]["same_input_per_layer"][DET]["vs_Ref_BlockFP8_all"]
        q, scale = old.quant_fp8_1x128(x)
        q8, scale8 = m8.fp8_e4m3_quant_1x128_fp64_ref(x)
        pre = launch(q.split(lens), scale.split(lens))
        # Direct use of the original oracle. This can take several minutes per layer.
        original = old.ref_fused_moe_fp32(x, *weights, ids, w, w1_order="gate_up")
        primary = metrics(y, original)
        def within(m):
            return m["rel_l2"] <= LIMIT and m["cos_sim"] >= COS
        per_seq = [dict(name=s["name"], **metrics(a, b)) for s, a, b in zip(
            archive["seq_meta"], y.split(lens), original.split(lens))]
        return dict(layer=i, kernel_vs_original=primary, kernel_vs_M8=obs,
                    original_all_within=within(primary), original_per_seq=per_seq,
                    original_all_seqs_within=all(map(within, per_seq)),
                    reference_drift=metrics(new, original),
                    original_prequant_vs_original=metrics(pre, original),
                    bf16_in_vs_prequant=metrics(y, pre),
                    q1_changed_elements=int((q.double() != q8).sum()),
                    s1_changed_elements=int((scale != scale8).sum()),
                    archive_rel_l2=recorded["rel_l2"],
                    matches_archived_metrics=all(math.isclose(obs[k], recorded[r],
                        abs_tol=1e-8, rel_tol=1e-5) for k, r in
                        [("rel_l2", "rel_l2"), ("cos_sim", "cos"), ("max_abs", "max_abs")]))

    ok = True
    try:
        with args.output.open("x", encoding="utf-8") as out, torch.inference_mode():
            for i in layers:
                print(f"Running L{i:02d} on all 1,160 rows", flush=True)
                row = get_layer(i)
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(i, row["kernel_vs_original"], "matches M8 metrics",
                      row["matches_archived_metrics"], flush=True)
                ok &= (row["matches_archived_metrics"] and row["original_all_within"]
                       and row["original_all_seqs_within"])
    finally:
        reader.close()
    print("Layers tested:", layers, "see individual metrics in", args.output)
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--gpu", action="store_true", help="Replay using tests/ref.py and local M8 cache")
    p.add_argument("--cache", type=Path, help="Pass 1 ref_canonical_L48 directory")
    p.add_argument("--snapshot", type=Path, help="Pinned Qwen3-30B-A3B-FP8 snapshot root")
    p.add_argument("--layers", default="0,4,29", help="Comma separated zero-based IDs or all")
    p.add_argument("--output", type=Path, default=Path("m8_replay.jsonl"), help="New file only")
    args = p.parse_args()
    args.repo = args.repo.resolve()
    if args.gpu and (not args.cache or not args.snapshot):
        p.error("--gpu requires --cache and --snapshot")
    archive = audit(args.repo)
    if args.gpu:
        return replay(args, archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
