"""M4 End-to-end Fused FP8 MoE tests (Spec §4.1, §4.3, §5.1 #4, Review Focus #4 & #5)."""
import os
import pytest
import torch
import torch.nn.functional as F

import hypergemm
from tests.ref import check_metrics, quant_fp8_128x128, quant_fp8_1x128, ref_fused_moe_fp32


def _make_moe_inputs(T, E_local, top_k, H, I, seed=0, local_offset=0, include_neg1=False,
                     zero_tok_idx=None, w1_order="gate_up", w_layout="NK"):
    torch.manual_seed(seed)
    x_bf = torch.randn((T, H), device="cuda", dtype=torch.bfloat16) * 0.7
    wg = torch.randn((E_local, I, H), device="cuda", dtype=torch.bfloat16) * 0.05
    wu = torch.randn((E_local, I, H), device="cuda", dtype=torch.bfloat16) * 0.05
    w1_bf = torch.cat([wg, wu], dim=1) if w1_order == "gate_up" else torch.cat([wu, wg], dim=1)
    w2_bf = torch.randn((E_local, H, I), device="cuda", dtype=torch.bfloat16) * 0.05
    w1, w1s = quant_fp8_128x128(w1_bf)
    w2, w2s = quant_fp8_128x128(w2_bf)
    if w_layout == "KN":
        w1s = w1s.transpose(1, 2).contiguous()
        w2s = w2s.transpose(1, 2).contiguous()

    # Distinct top_k experts per token
    E_glob = E_local + local_offset + (2 if include_neg1 else 0)
    scores = torch.randn((T, max(E_glob, top_k)), device="cuda")
    _, topk_ids = torch.topk(scores, top_k, dim=-1)
    topk_ids = topk_ids.to(torch.int32)
    if include_neg1:
        mask = torch.rand((T, top_k), device="cuda") < 0.25
        topk_ids[mask] = -1
    if zero_tok_idx is not None:
        for t in zero_tok_idx:
            topk_ids[t, :] = -1
    topk_weights = torch.softmax(torch.randn((T, top_k), device="cuda"), dim=-1).float()
    return x_bf, w1, w2, w1s, w2s, topk_ids, topk_weights, w1_bf, w2_bf


def _ref_unquant_bf16(x_bf, w1_bf, w2_bf, topk_ids, topk_weights, w1_order="gate_up", local_offset=0):
    T, H = x_bf.shape
    E_local = w1_bf.size(0)
    I = w2_bf.size(2)
    out = torch.zeros((T, H), device=x_bf.device, dtype=torch.float32)
    for t in range(T):
        for j in range(topk_ids.size(1)):
            e = int(topk_ids[t, j].item()) - local_offset
            if e < 0 or e >= E_local:
                continue
            y1 = x_bf[t : t + 1].float() @ w1_bf[e].float().t()
            g, u = (y1[:, :I], y1[:, I:]) if w1_order == "gate_up" else (y1[:, I:], y1[:, :I])
            y2 = (F.silu(g) * u) @ w2_bf[e].float().t()
            out[t] += y2.squeeze(0) * topk_weights[t, j].float()
    return out


@pytest.mark.parametrize("w1_order", ["gate_up", "up_gate"])
@pytest.mark.parametrize("w_layout", ["NK", "KN"])
def test_fused_moe_bf16_default_det_and_unquant_cos(w1_order, w_layout):
    T, E, k, H, I = 37, 6, 2, 256, 256
    x, w1, w2, w1s, w2s, ids, wts, w1_bf, w2_bf = _make_moe_inputs(
        T, E, k, H, I, seed=11, w1_order=w1_order, w_layout=w_layout
    )
    out1 = hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, ids, wts, w1_order=w1_order, w_scale_layout=w_layout
    )
    out2 = hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, ids, wts, w1_order=w1_order, w_scale_layout=w_layout
    )
    assert out1.shape == (T, H) and out1.dtype == torch.bfloat16
    # Bitwise determinism under default deterministic=True
    assert torch.equal(out1.view(torch.uint16), out2.view(torch.uint16))

    ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, ids, wts, w1_order=w1_order, w_scale_layout=w_layout)
    check_metrics(out1, ref, rel_l2_max=5e-3, cos_min=0.9999)

    ref_bf = _ref_unquant_bf16(x, w1_bf, w2_bf, ids, wts, w1_order=w1_order)
    check_metrics(out1, ref_bf, cos_min=0.995)


@pytest.mark.parametrize("a_lay", ["MK", "KM", "col"])
def test_fused_moe_prequant_fp8_all_a1_scale_layouts(a_lay):
    T, E, k, H, I = 29, 8, 4, 384, 256
    x, w1, w2, w1s, w2s, ids, wts, _, _ = _make_moe_inputs(T, E, k, H, I, seed=22)
    aq, as_mk = quant_fp8_1x128(x)
    if a_lay == "MK":
        sa, lay_arg = as_mk, "MK"
    elif a_lay == "KM":
        sa, lay_arg = as_mk.t().contiguous(), "KM"
    else:
        pad = 48
        buf = torch.full((H // 128, pad), -99.0, device="cuda", dtype=torch.float32)
        buf[:, :T] = as_mk.t()
        sa, lay_arg = buf[:, :T].t(), "auto"
    got = hypergemm.fused_moe_fp8(
        aq, w1, w2, w1s, w2s, ids, wts, a1_scale=sa, a1_scale_layout=lay_arg
    )
    ref = ref_fused_moe_fp32(aq, w1, w2, w1s, w2s, ids, wts, a1_scale=sa, a1_layout=lay_arg)
    check_metrics(got, ref, rel_l2_max=5e-3, cos_min=0.9999)


def test_fused_moe_all_three_reduction_modes_strict_tolerances():
    T, E, k, H, I = 41, 16, 8, 256, 256
    x, w1, w2, w1s, w2s, ids, wts, _, _ = _make_moe_inputs(T, E, k, H, I, seed=33)
    ref_f32 = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, ids, wts)
    ref_bf_seq = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, ids, wts, bf16_seq_reduce=True)

    # 1. fp32_det (default)
    g_det = hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts, deterministic=True, reduction_mode="fp32_det")
    check_metrics(g_det, ref_f32, rel_l2_max=5e-3, cos_min=0.9999)

    # 2. fp32_atomic (deterministic=False default)
    g_f32a = hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts, deterministic=False, reduction_mode="auto")
    check_metrics(g_f32a, ref_f32, rel_l2_max=5e-3, cos_min=0.9999)

    # 3. bf16_atomic (explicit opt-in fast path, Spec §4.3 dual tolerance)
    g_bf16a = hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts, deterministic=False, reduction_mode="bf16_atomic")
    check_metrics(g_bf16a, ref_f32, rel_l2_max=1.2e-2, cos_min=0.9995)
    check_metrics(g_bf16a, ref_bf_seq, rel_l2_max=5e-3)

    # deterministic=True rejects non-deterministic modes
    for bad in ("fp32_atomic", "bf16_atomic"):
        with pytest.raises(RuntimeError):
            hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts, deterministic=True, reduction_mode=bad)


@pytest.mark.parametrize("det,mode", [(True, "fp32_det"), (False, "fp32_atomic"), (False, "bf16_atomic")])
def test_fused_moe_ep_offset_neg1_and_zero_local_expert_prefilled_999(det, mode):
    T, E_local, k, H, I, offset = 24, 4, 3, 256, 128, 5
    zero_toks = [0, 7, 23]
    x, w1, w2, w1s, w2s, ids, wts, _, _ = _make_moe_inputs(
        T, E_local, k, H, I, seed=44, local_offset=offset, include_neg1=True, zero_tok_idx=zero_toks
    )
    out = torch.full((T, H), 999.0, device="cuda", dtype=torch.bfloat16)
    hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, ids, wts,
        local_expert_offset=offset, deterministic=det, reduction_mode=mode, out=out
    )
    for t in zero_toks:
        assert torch.all(out[t] == 0.0), f"mode={mode} token {t} with 0 local experts was not zeroed!"
    # Also check any other token that happened to have 0 local experts
    in_range = (ids >= offset) & (ids < offset + E_local)
    has_local = in_range.any(dim=1)
    for t in range(T):
        if not has_local[t]:
            assert torch.all(out[t] == 0.0)
    ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, ids, wts, local_expert_offset=offset)
    if ref.abs().max() > 0:
        check_metrics(out, ref, rel_l2_max=1.2e-2 if mode == "bf16_atomic" else 5e-3, cos_min=0.9995)


def test_fused_moe_unfinalized_contract_and_reconstruction():
    T, E_local, k, H, I, offset = 19, 4, 3, 256, 128, 2
    x, w1, w2, w1s, w2s, ids, wts, _, _ = _make_moe_inputs(
        T, E_local, k, H, I, seed=55, local_offset=offset, include_neg1=True
    )
    fc2_out, token_map, m_offsets = hypergemm.fused_moe_fp8(
        x, w1, w2, w1s, w2s, ids, wts, local_expert_offset=offset, do_finalize=False
    )
    M_cap = T * k
    assert fc2_out.shape == (M_cap, H) and fc2_out.dtype == torch.bfloat16
    assert token_map.shape == (M_cap,) and token_map.dtype == torch.int32
    assert m_offsets.shape == (E_local + 1,) and m_offsets.dtype == torch.int32
    assert int(m_offsets[0].item()) == 0
    m_act = int(m_offsets[E_local].item())
    assert 0 <= m_act <= M_cap

    # Reconstruct [T, H] externally using flattened slot s = t * k + j
    rec = torch.zeros((T, H), device="cuda", dtype=torch.float32)
    for p in range(m_act):
        s = int(token_map[p].item())
        t, j = divmod(s, k)
        rec[t] += fc2_out[p].float() * wts[t, j].float()
    ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, ids, wts, local_expert_offset=offset)
    check_metrics(rec, ref, rel_l2_max=5e-3, cos_min=0.9999)


@pytest.mark.parametrize("prequant", [False, True])
def test_fused_moe_apply_router_weight_on_input(prequant):
    T, E, H, I = 23, 4, 256, 128
    x, w1, w2, w1s, w2s, ids, wts, _, _ = _make_moe_inputs(T, E, 1, H, I, seed=66)
    wts = (torch.rand((T, 1), device="cuda") * 1.5 + 0.1).float()
    if prequant:
        aq, sa = quant_fp8_1x128(x)
        got = hypergemm.fused_moe_fp8(
            aq, w1, w2, w1s, w2s, ids, wts, a1_scale=sa, apply_router_weight_on_input=True
        )
        ref = ref_fused_moe_fp32(
            aq, w1, w2, w1s, w2s, ids, wts, a1_scale=sa, apply_router_weight_on_input=True
        )
    else:
        got = hypergemm.fused_moe_fp8(
            x, w1, w2, w1s, w2s, ids, wts, apply_router_weight_on_input=True
        )
        ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, ids, wts, apply_router_weight_on_input=True)
    check_metrics(got, ref, rel_l2_max=5e-3, cos_min=0.9999)

    # top_k > 1 rejected
    ids2 = torch.zeros((T, 2), dtype=torch.int32, device="cuda")
    wts2 = torch.ones((T, 2), dtype=torch.float32, device="cuda") * 0.5
    with pytest.raises(RuntimeError):
        hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids2, wts2, apply_router_weight_on_input=True)


def test_fused_moe_large_path_and_cudagraph_replay():
    # T*k > 1024 exercises general multi-kernel route path + BM=128 FC2
    T, E, k, H, I = 192, 4, 2, 256, 256
    x, w1, w2, w1s, w2s, ids, wts, _, _ = _make_moe_inputs(T, E, k, H, I, seed=77)
    # Also test M_cap=1200 in separate small-K eager check
    T_big = 600
    xb = torch.randn((T_big, 128), device="cuda", dtype=torch.bfloat16) * 0.5
    w1b, w1sb = quant_fp8_128x128(torch.randn((2, 256, 128), device="cuda", dtype=torch.bfloat16) * 0.05)
    w2b, w2sb = quant_fp8_128x128(torch.randn((2, 128, 128), device="cuda", dtype=torch.bfloat16) * 0.05)
    idsb = torch.tensor([[0, 1]] * T_big, dtype=torch.int32, device="cuda")
    wtsb = torch.tensor([[0.6, 0.4]] * T_big, dtype=torch.float32, device="cuda")
    gb = hypergemm.fused_moe_fp8(xb, w1b, w2b, w1sb, w2sb, idsb, wtsb)
    # Spot check first 16 rows vs ref
    refb = ref_fused_moe_fp32(xb[:16], w1b, w2b, w1sb, w2sb, idsb[:16], wtsb[:16])
    check_metrics(gb[:16], refb, rel_l2_max=5e-3, cos_min=0.9999)

    # CUDA Graph replay with mutated topk_ids & topk_weights (including all -1)
    out = torch.empty((T, H), device="cuda", dtype=torch.bfloat16)
    ws = torch.empty((hypergemm.moe_workspace_bytes(T, E, k, H, I, True, False),), dtype=torch.uint8, device="cuda")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts, workspace=ws, out=out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts, workspace=ws, out=out)

    # Replay 1: all -1
    out.fill_(123.0)
    ids.fill_(-1)
    g.replay()
    assert torch.all(out == 0.0)

    # Replay 2: new skewed routing (all routed to expert 2 & 3)
    new_ids = torch.zeros_like(ids)
    new_ids[:, 0] = 2
    new_ids[:, 1] = 3
    ids.copy_(new_ids)
    wts.copy_(torch.tensor([[0.8, 0.2]] * T, device="cuda", dtype=torch.float32))
    g.replay()
    ref_cg = ref_fused_moe_fp32(x[:32], w1, w2, w1s, w2s, ids[:32], wts[:32])
    check_metrics(out[:32], ref_cg, rel_l2_max=5e-3, cos_min=0.9999)


def test_fused_moe_real_qwen3_30b_fp8_weight_slice():
    slice_path = os.environ.get("HYPERGEMM_QWEN3_SLICE", "")
    if not slice_path or not os.path.exists(slice_path):
        pytest.skip("Set HYPERGEMM_QWEN3_SLICE to run real Qwen3-30B-A3B-FP8 weight slice test")
    d = torch.load(slice_path, map_location="cuda", weights_only=True)
    wg = d["model.layers.0.mlp.experts.0.gate_proj.weight"].view(torch.float8_e4m3fn)
    wgs = d["model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"]
    wu = d["model.layers.0.mlp.experts.0.up_proj.weight"].view(torch.float8_e4m3fn)
    wus = d["model.layers.0.mlp.experts.0.up_proj.weight_scale_inv"]
    wd = d["model.layers.0.mlp.experts.0.down_proj.weight"].view(torch.float8_e4m3fn)
    wds = d["model.layers.0.mlp.experts.0.down_proj.weight_scale_inv"]

    w1 = torch.cat([wg, wu], dim=0).unsqueeze(0).contiguous()  # [1, 1536, 2048]
    w1s = torch.cat([wgs, wus], dim=0).unsqueeze(0).contiguous()  # [1, 12, 16]
    w2 = wd.unsqueeze(0).contiguous()  # [1, 2048, 768]
    w2s = wds.unsqueeze(0).contiguous()  # [1, 16, 6]
    torch.manual_seed(888)
    T = 73  # crosses BM=64 boundary
    x = torch.randn((T, 2048), device="cuda", dtype=torch.bfloat16) * 0.5
    ids = torch.zeros((T, 1), dtype=torch.int32, device="cuda")
    wts = torch.ones((T, 1), dtype=torch.float32, device="cuda")

    got = hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts)
    ref = ref_fused_moe_fp32(x, w1, w2, w1s, w2s, ids, wts)
    check_metrics(got, ref, rel_l2_max=5e-3, cos_min=0.9999)

    # Also test T=1 decode path and T=197 (crosses BM=128 -> FC1-B path)
    got1 = hypergemm.fused_moe_fp8(x[:1], w1, w2, w1s, w2s, ids[:1], wts[:1])
    check_metrics(got1, ref[:1], rel_l2_max=5e-3, cos_min=0.9999)

    x197 = torch.randn((197, 2048), device="cuda", dtype=torch.bfloat16) * 0.5
    ids197 = torch.zeros((197, 1), dtype=torch.int32, device="cuda")
    wts197 = torch.ones((197, 1), dtype=torch.float32, device="cuda")
    got197 = hypergemm.fused_moe_fp8(x197, w1, w2, w1s, w2s, ids197, wts197)
    ref197 = ref_fused_moe_fp32(x197, w1, w2, w1s, w2s, ids197, wts197)
    check_metrics(got197, ref197, rel_l2_max=5e-3, cos_min=0.9999)


def test_fused_moe_schema_and_faketensor():
    from torch._subclasses.fake_tensor import FakeTensorMode

    assert not torch.ops.hypergemm.fused_moe_fp8.default._schema.is_mutable or any(
        a.name == "workspace" for a in torch.ops.hypergemm.fused_moe_fp8.default._schema.arguments
    )
    assert torch.ops.hypergemm.fused_moe_fp8_out.default._schema.is_mutable
    assert torch.ops.hypergemm.fused_moe_fp8_unfinalized_out.default._schema.is_mutable
    out_arg = [a for a in torch.ops.hypergemm.fused_moe_fp8_out.default._schema.arguments if a.name == "out"][0]
    assert out_arg.is_write
    ws_arg = [a for a in torch.ops.hypergemm.fused_moe_fp8.default._schema.arguments if a.name == "workspace"][0]
    assert ws_arg.is_write

    with FakeTensorMode():
        x = torch.empty((16, 256), device="cuda", dtype=torch.bfloat16)
        w1 = torch.empty((4, 512, 256), device="cuda", dtype=torch.float8_e4m3fn)
        w2 = torch.empty((4, 256, 256), device="cuda", dtype=torch.float8_e4m3fn)
        w1s = torch.empty((4, 4, 2), device="cuda", dtype=torch.float32)
        w2s = torch.empty((4, 2, 2), device="cuda", dtype=torch.float32)
        ids = torch.empty((16, 2), device="cuda", dtype=torch.int32)
        wts = torch.empty((16, 2), device="cuda", dtype=torch.float32)
        y = torch.ops.hypergemm.fused_moe_fp8(x, w1, w2, w1s, w2s, ids, wts)
        assert y.shape == (16, 256) and y.dtype == torch.bfloat16
        fc2, tmap, moff = torch.ops.hypergemm.fused_moe_fp8_unfinalized(x, w1, w2, w1s, w2s, ids, wts)
        assert fc2.shape == (32, 256) and tmap.shape == (32,) and moff.shape == (5,)
