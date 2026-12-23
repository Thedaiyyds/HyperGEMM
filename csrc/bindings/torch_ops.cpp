#include <Python.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <torch/torch.h>

#include <cmath>
#include <string>
#include <tuple>

#include "hypergemm/hypergemm.h"

namespace hypergemm_py {

using namespace hypergemm;

namespace {

void check_status(Status s, const char* op) {
  if (s != Status::Ok) {
    TORCH_CHECK(false, op, " failed [", status_to_string(s), "]: ", last_error_message());
  }
}

BScaleLayout parse_b_layout(const std::string& s) {
  if (s == "NK" || s == "K") return BScaleLayout::NK;
  if (s == "KN" || s == "MN") return BScaleLayout::KN;
  TORCH_CHECK(false, "Invalid b_scale_layout '", s, "' (expected 'NK' or 'KN')");
}

TilePolicy parse_tile_policy(const std::string& s) {
  if (s == "auto") return TilePolicy::Auto;
  if (s == "static_128") return TilePolicy::Static128;
  if (s == "static_64") return TilePolicy::Static64;
  if (s == "static_32") return TilePolicy::Static32;
  if (s == "static_16") return TilePolicy::Static16;
  if (s == "ramp_rt") return TilePolicy::RampRt;
  if (s == "two_bucket") return TilePolicy::TwoBucket;
  if (s == "hetero_l2") return TilePolicy::HeteroL2;
  TORCH_CHECK(false, "Invalid tile_policy '", s, "'");
}

ReductionMode parse_reduction_mode(const std::string& s) {
  if (s == "auto") return ReductionMode::Auto;
  if (s == "fp32_det") return ReductionMode::Fp32Det;
  if (s == "fp32_atomic") return ReductionMode::Fp32Atomic;
  if (s == "bf16_atomic") return ReductionMode::Bf16Atomic;
  TORCH_CHECK(false, "Invalid reduction_mode '", s, "' (expected auto/fp32_det/fp32_atomic/bf16_atomic)");
}

W1Order parse_w1_order(const std::string& s) {
  if (s == "gate_up") return W1Order::GateUp;
  if (s == "up_gate") return W1Order::UpGate;
  TORCH_CHECK(false, "Invalid w1_order '", s, "' (expected 'gate_up' or 'up_gate')");
}

struct AScaleInfo {
  int64_t stride_m = 0;
  int64_t stride_k = 0;
  bool mn_major = false;
};

AScaleInfo resolve_a_scale_2d(const torch::Tensor& s, int64_t M, int64_t kb,
                              const std::string& layout) {
  TORCH_CHECK(s.is_cuda() && s.scalar_type() == torch::kFloat32,
              "a_scale must be CUDA float32");
  TORCH_CHECK(s.dim() == 2, "a_scale must be 2D, got ", s.dim(), "D");
  int64_t d0 = s.size(0), d1 = s.size(1);
  int64_t st0 = s.stride(0), st1 = s.stride(1);

  bool shape_mk = (d0 == M && d1 == kb);
  bool shape_km = (d0 == kb && d1 == M);
  TORCH_CHECK(shape_mk || shape_km, "a_scale shape [", d0, ", ", d1, "] mismatches M=", M,
              ", K/128=", kb);

  // Explicit disambiguation when square (M == kb) and contiguous
  if (shape_mk && shape_km) {
    if (s.is_contiguous()) {
      if (layout == "KM") return {1, M, true};
      TORCH_CHECK(layout == "auto" || layout == "MK", "Invalid a_scale_layout '", layout, "'");
      return {kb, 1, false};
    }
    if (st0 == 1 && st1 >= M) {
      TORCH_CHECK(layout == "auto" || layout == "KM",
                  "Strided column-major a_scale incompatible with a_scale_layout='", layout, "'");
      return {1, st1, true};
    }
    TORCH_CHECK(false, "Unsupported a_scale stride (", st0, ", ", st1, ")");
  }

  if (shape_mk) {
    bool ok_mk = (st1 == 1 && (M <= 1 || st0 == kb));
    bool ok_km = ((M <= 1 || st0 == 1) && (kb <= 1 || st1 >= M));
    if (ok_km && (layout == "KM" || !ok_mk)) {
      TORCH_CHECK(layout == "auto" || layout == "KM",
                  "a_scale [M, K/128] col-major conflicts with a_scale_layout='", layout, "'");
      return {(M <= 1) ? 1 : st0, (kb <= 1) ? std::max<int64_t>(st1, M) : st1, true};
    }
    if (ok_mk) {
      TORCH_CHECK(layout == "auto" || layout == "MK",
                  "a_scale [M, K/128] K-contiguous conflicts with a_scale_layout='", layout, "'");
      return {kb, 1, false};
    }
    TORCH_CHECK(false, "Unsupported a_scale [M, K/128] stride (", st0, ", ", st1, ")");
  }

  // shape_km: transposed contiguous [K/128, M]
  TORCH_CHECK(s.is_contiguous(), "a_scale [K/128, M] must be contiguous");
  TORCH_CHECK(layout == "auto" || layout == "KM",
              "a_scale [K/128, M] conflicts with a_scale_layout='", layout, "'");
  return {1, M, true};
}

void check_b_scale_2d(const torch::Tensor& s, int64_t nb, int64_t kb, BScaleLayout lay) {
  TORCH_CHECK(s.is_cuda() && s.scalar_type() == torch::kFloat32 && s.is_contiguous(),
              "b_scale must be contiguous CUDA float32");
  TORCH_CHECK(s.dim() == 2, "b_scale must be 2D");
  if (lay == BScaleLayout::NK) {
    TORCH_CHECK(s.size(0) == nb && s.size(1) == kb, "b_scale NK expected [", nb, ", ", kb, "]");
  } else {
    TORCH_CHECK(s.size(0) == kb && s.size(1) == nb, "b_scale KN expected [", kb, ", ", nb, "]");
  }
}

std::vector<int64_t> device_info(int64_t device) {
  auto p = get_device_props(static_cast<int>(device));
  return {p.device_id, p.cc_major, p.cc_minor, p.sm_count, p.l2_bytes, p.smem_per_block_optin};
}

int64_t grouped_gemm_workspace_bytes_op(int64_t E, int64_t M_cap, int64_t N, int64_t K) {
  return static_cast<int64_t>(grouped_gemm_workspace_bytes(E, M_cap, N, K));
}

int64_t moe_workspace_bytes_op(int64_t T, int64_t E_local, int64_t top_k, int64_t H, int64_t I,
                               bool need_fp32_scratch, bool prequant_input) {
  TORCH_CHECK(T >= 0 && E_local >= 0 && top_k >= 0 && H >= 0 && I >= 0,
              "moe_workspace_bytes: dimensions must be non-negative");
  return static_cast<int64_t>(
      moe_workspace_bytes(T, E_local, top_k, H, I, need_fp32_scratch, prequant_input));
}

bool tensors_overlap(const torch::Tensor& x, const torch::Tensor& y) {
  if (x.numel() == 0 || y.numel() == 0 || x.device() != y.device()) return false;
  if (!x.storage().is_alias_of(y.storage())) return false;
  auto xs = reinterpret_cast<uintptr_t>(x.data_ptr());
  auto ys = reinterpret_cast<uintptr_t>(y.data_ptr());
  auto span = [](const torch::Tensor& t) -> uintptr_t {
    int64_t mx = 0;
    for (int64_t d = 0; d < t.dim(); ++d) {
      if (t.size(d) > 1) mx += (t.size(d) - 1) * std::abs(t.stride(d));
    }
    return static_cast<uintptr_t>(mx + 1) * t.element_size();
  };
  return (xs < ys + span(y)) && (ys < xs + span(x));
}

void check_out_aligned_and_disjoint(const torch::Tensor& out, torch::ScalarType dt,
                                    std::initializer_list<const torch::Tensor*> inputs) {
  if (out.numel() > 0) {
    uintptr_t align = (dt == torch::kBFloat16 || dt == torch::kInt32) ? 4 : 8;
    TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) % align) == 0,
                "out tensor data_ptr must be ", align, "-byte aligned for vectorized stores");
  }
  for (const auto* inp : inputs) {
    if (inp && inp->defined()) {
      TORCH_CHECK(!tensors_overlap(out, *inp), "out tensor must not alias input/output tensors");
    }
  }
}

void check_workspace_aligned_and_disjoint(const torch::Tensor& ws,
                                          std::initializer_list<const torch::Tensor*> others) {
  if (ws.nbytes() > 0) {
    TORCH_CHECK((reinterpret_cast<uintptr_t>(ws.data_ptr()) & 15u) == 0u,
                "workspace data_ptr must be 16-byte aligned");
  }
  for (const auto* t : others) {
    if (t && t->defined()) {
      TORCH_CHECK(!tensors_overlap(ws, *t), "workspace must not alias input or output tensors");
    }
  }
}

bool policy_compiled_in(TilePolicy pol) {
#ifdef HYPERGEMM_ENABLE_ALL_SCHEDULERS
  (void)pol;
  return true;
#else
  return pol != TilePolicy::RampRt && pol != TilePolicy::TwoBucket && pol != TilePolicy::HeteroL2;
#endif
}

torch::Tensor fp8_gemm_nt_impl(const torch::Tensor& a, const torch::Tensor& b,
                               const torch::Tensor& a_scale, const torch::Tensor& b_scale,
                               const std::string& a_scale_layout, const std::string& b_scale_layout,
                               torch::ScalarType dt, torch::Tensor* out_ptr,
                               int64_t variant_override) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a and b must be CUDA tensors");
  TORCH_CHECK(b.device() == a.device() && a_scale.device() == a.device() &&
                  b_scale.device() == a.device(),
              "All input tensors must be on the same CUDA device");
  TORCH_CHECK(a.scalar_type() == torch::kFloat8_e4m3fn && b.scalar_type() == torch::kFloat8_e4m3fn,
              "a and b must be float8_e4m3fn");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "a and b must be contiguous");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be 2D");
  int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "K mismatch");
  TORCH_CHECK(K > 0 && N > 0 && K % 128 == 0 && N % 128 == 0,
              "Require N>0, K>0, N%128==0 and K%128==0");
  auto blay = parse_b_layout(b_scale_layout);
  check_b_scale_2d(b_scale, N / 128, K / 128, blay);
  auto asi = resolve_a_scale_2d(a_scale, M, K / 128, a_scale_layout);
  TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat32,
              "out_dtype must be bfloat16 or float32");
  c10::cuda::CUDAGuard guard(a.device());
  torch::Tensor out =
      (out_ptr != nullptr) ? *out_ptr : torch::empty({M, N}, a.options().dtype(dt));
  if (out_ptr != nullptr) {
    TORCH_CHECK(out.is_cuda() && out.device() == a.device() && out.is_contiguous() &&
                    out.dim() == 2 && out.size(0) == M && out.size(1) == N &&
                    out.scalar_type() == dt,
                "out tensor shape/dtype/device/contiguity mismatch");
    check_out_aligned_and_disjoint(out, dt, {&a, &b, &a_scale, &b_scale});
  }
  if (M == 0) return out;
  DType hg_dt = (dt == torch::kBFloat16) ? DType::BF16 : DType::FP32;
  auto s = fp8_gemm_nt(a.data_ptr(), b.data_ptr(), a_scale.data_ptr<float>(), asi.stride_m,
                       asi.stride_k, asi.mn_major, b_scale.data_ptr<float>(), blay, out.data_ptr(),
                       hg_dt, M, N, K, at::cuda::getCurrentCUDAStream(),
                       static_cast<int>(variant_override));
  check_status(s, "fp8_gemm_nt");
  return out;
}

torch::Tensor fp8_gemm_nt_op(const torch::Tensor& a, const torch::Tensor& b,
                             const torch::Tensor& a_scale, const torch::Tensor& b_scale,
                             const std::string& a_scale_layout, const std::string& b_scale_layout,
                             c10::optional<torch::ScalarType> out_dtype, int64_t variant_override) {
  return fp8_gemm_nt_impl(a, b, a_scale, b_scale, a_scale_layout, b_scale_layout,
                          out_dtype.value_or(torch::kBFloat16), nullptr, variant_override);
}

torch::Tensor fp8_gemm_nt_out_op(const torch::Tensor& a, const torch::Tensor& b,
                                 const torch::Tensor& a_scale, const torch::Tensor& b_scale,
                                 torch::Tensor out, const std::string& a_scale_layout,
                                 const std::string& b_scale_layout, int64_t variant_override) {
  return fp8_gemm_nt_impl(a, b, a_scale, b_scale, a_scale_layout, b_scale_layout,
                          out.scalar_type(), &out, variant_override);
}

torch::Tensor fp8_grouped_gemm_nt_contiguous_impl(
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_scale,
    const torch::Tensor& b_scale, const torch::Tensor& m_offsets,
    const std::string& a_scale_layout, const std::string& b_scale_layout, torch::ScalarType dt,
    torch::Tensor* out_ptr, c10::optional<torch::Tensor> ws_opt, const std::string& tile_policy) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && m_offsets.is_cuda(), "Tensors must be CUDA");
  TORCH_CHECK(b.device() == a.device() && m_offsets.device() == a.device() &&
                  a_scale.device() == a.device() && b_scale.device() == a.device(),
              "All input tensors must be on the same CUDA device");
  TORCH_CHECK(a.scalar_type() == torch::kFloat8_e4m3fn && b.scalar_type() == torch::kFloat8_e4m3fn,
              "a and b must be float8_e4m3fn");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && m_offsets.is_contiguous(),
              "a, b, m_offsets must be contiguous");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 3 && m_offsets.dim() == 1, "Invalid dims");
  TORCH_CHECK(m_offsets.scalar_type() == torch::kInt32, "m_offsets must be int32");
  int64_t M_cap = a.size(0), K = a.size(1), E = b.size(0), N = b.size(1);
  TORCH_CHECK(b.size(2) == K && m_offsets.size(0) == E + 1, "Shape mismatch");
  TORCH_CHECK(K > 0 && N > 0 && K % 128 == 0 && N % 128 == 0, "Require N%128==0 and K%128==0");
  auto blay = parse_b_layout(b_scale_layout);
  TORCH_CHECK(b_scale.is_cuda() && b_scale.scalar_type() == torch::kFloat32 &&
                  b_scale.is_contiguous() && b_scale.dim() == 3 && b_scale.size(0) == E,
              "b_scale must be contiguous 3D CUDA float32");
  if (blay == BScaleLayout::NK) {
    TORCH_CHECK(b_scale.size(1) == N / 128 && b_scale.size(2) == K / 128,
                "b_scale NK shape mismatch");
  } else {
    TORCH_CHECK(b_scale.size(1) == K / 128 && b_scale.size(2) == N / 128,
                "b_scale KN shape mismatch");
  }
  auto asi = resolve_a_scale_2d(a_scale, M_cap, K / 128, a_scale_layout);
  auto pol = parse_tile_policy(tile_policy);
  TORCH_CHECK(policy_compiled_in(pol), "TilePolicy '", tile_policy,
              "' not enabled in this build [UnsupportedPolicy] "
              "(rebuild with -DHYPERGEMM_ENABLE_ALL_SCHEDULERS=ON)");
  TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat32, "out_dtype must be bf16 or fp32");
  c10::cuda::CUDAGuard guard(a.device());
  torch::Tensor out =
      (out_ptr != nullptr) ? *out_ptr : torch::empty({M_cap, N}, a.options().dtype(dt));
  if (out_ptr != nullptr) {
    TORCH_CHECK(out.is_cuda() && out.device() == a.device() && out.is_contiguous() &&
                    out.dim() == 2 && out.size(0) == M_cap && out.size(1) == N &&
                    out.scalar_type() == dt,
                "out mismatch");
    check_out_aligned_and_disjoint(out, dt, {&a, &b, &a_scale, &b_scale, &m_offsets});
  }
  bool need_ws =
      (pol == TilePolicy::RampRt || pol == TilePolicy::TwoBucket || pol == TilePolicy::HeteroL2);
  void* ws_ptr = nullptr;
  size_t ws_bytes = 0;
  torch::Tensor ws_tmp;
  if (need_ws) {
    size_t need = grouped_gemm_workspace_bytes(E, M_cap, N, K);
    if (ws_opt.has_value()) {
      auto& w = ws_opt.value();
      TORCH_CHECK(w.is_cuda() && w.device() == a.device() && w.is_contiguous() &&
                      w.nbytes() >= need,
                  "workspace too small or wrong device: need ", need, " bytes");
      check_workspace_aligned_and_disjoint(w, {&a, &b, &a_scale, &b_scale, &m_offsets, &out});
      ws_ptr = w.data_ptr();
      ws_bytes = w.nbytes();
    } else if (E > 0 && M_cap > 0) {
      ws_tmp = torch::empty({static_cast<int64_t>(need)}, a.options().dtype(torch::kUInt8));
      ws_ptr = ws_tmp.data_ptr();
      ws_bytes = need;
    }
  }
  if (E == 0 || M_cap == 0) return out;
  DType hg_dt = (dt == torch::kBFloat16) ? DType::BF16 : DType::FP32;
  auto s = fp8_grouped_gemm_nt_contiguous(
      a.data_ptr(), b.data_ptr(), a_scale.data_ptr<float>(), asi.stride_m, asi.stride_k,
      asi.mn_major, b_scale.data_ptr<float>(), blay, m_offsets.data_ptr<int32_t>(), E, M_cap, N, K,
      out.data_ptr(), hg_dt, ws_ptr, ws_bytes, pol, at::cuda::getCurrentCUDAStream());
  check_status(s, "fp8_grouped_gemm_nt_contiguous");
  return out;
}

torch::Tensor fp8_grouped_gemm_nt_contiguous_op(
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_scale,
    const torch::Tensor& b_scale, const torch::Tensor& m_offsets,
    const std::string& a_scale_layout, const std::string& b_scale_layout,
    c10::optional<torch::ScalarType> out_dtype, c10::optional<torch::Tensor> ws_opt,
    const std::string& tile_policy) {
  return fp8_grouped_gemm_nt_contiguous_impl(a, b, a_scale, b_scale, m_offsets, a_scale_layout,
                                             b_scale_layout, out_dtype.value_or(torch::kBFloat16),
                                             nullptr, ws_opt, tile_policy);
}

torch::Tensor fp8_grouped_gemm_nt_contiguous_out_op(
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_scale,
    const torch::Tensor& b_scale, const torch::Tensor& m_offsets, torch::Tensor out,
    const std::string& a_scale_layout, const std::string& b_scale_layout,
    c10::optional<torch::Tensor> ws_opt, const std::string& tile_policy) {
  return fp8_grouped_gemm_nt_contiguous_impl(a, b, a_scale, b_scale, m_offsets, a_scale_layout,
                                             b_scale_layout, out.scalar_type(), &out, ws_opt,
                                             tile_policy);
}

torch::Tensor fp8_grouped_gemm_nt_masked_impl(
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_scale,
    const torch::Tensor& b_scale, const torch::Tensor& masked_m,
    const std::string& a_scale_layout, const std::string& b_scale_layout, torch::ScalarType dt,
    torch::Tensor* out_ptr) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && masked_m.is_cuda(), "Tensors must be CUDA");
  TORCH_CHECK(b.device() == a.device() && masked_m.device() == a.device() &&
                  a_scale.device() == a.device() && b_scale.device() == a.device(),
              "All input tensors must be on the same CUDA device");
  TORCH_CHECK(a.scalar_type() == torch::kFloat8_e4m3fn && b.scalar_type() == torch::kFloat8_e4m3fn,
              "a and b must be float8_e4m3fn");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() && masked_m.is_contiguous(),
              "a, b, masked_m must be contiguous");
  TORCH_CHECK(a.dim() == 3 && b.dim() == 3 && masked_m.dim() == 1, "Invalid dims");
  TORCH_CHECK(masked_m.scalar_type() == torch::kInt32, "masked_m must be int32");
  int64_t E = a.size(0), max_M = a.size(1), K = a.size(2), N = b.size(1);
  int64_t kb = K / 128;
  TORCH_CHECK(b.size(0) == E && b.size(2) == K && masked_m.size(0) == E, "Shape mismatch");
  TORCH_CHECK(K > 0 && N > 0 && K % 128 == 0 && N % 128 == 0, "Require N%128==0 and K%128==0");
  auto blay = parse_b_layout(b_scale_layout);
  TORCH_CHECK(b_scale.is_cuda() && b_scale.scalar_type() == torch::kFloat32 &&
                  b_scale.is_contiguous() && b_scale.dim() == 3 && b_scale.size(0) == E,
              "b_scale must be contiguous 3D CUDA float32");
  if (blay == BScaleLayout::NK) {
    TORCH_CHECK(b_scale.size(1) == N / 128 && b_scale.size(2) == kb, "b_scale NK shape mismatch");
  } else {
    TORCH_CHECK(b_scale.size(1) == kb && b_scale.size(2) == N / 128, "b_scale KN shape mismatch");
  }
  TORCH_CHECK(a_scale.is_cuda() && a_scale.scalar_type() == torch::kFloat32 && a_scale.dim() == 3 &&
                  a_scale.size(0) == E,
              "a_scale must be 3D CUDA float32 [E, ...]");
  AScaleInfo asi{};
  if (E > 0) {
    auto a_scale_0 = a_scale.select(0, 0);
    asi = resolve_a_scale_2d(a_scale_0, max_M, kb, a_scale_layout);
    if (E > 1 && max_M > 0) {
      int64_t min_se = asi.mn_major ? (kb * asi.stride_k) : (max_M * kb);
      TORCH_CHECK(a_scale.stride(0) >= min_se, "Unsupported 3D a_scale.stride(0)=",
                  a_scale.stride(0), " (expected >= ", min_se, ")");
    }
  } else {
    bool ok_shape = (a_scale.size(1) == max_M && a_scale.size(2) == kb) ||
                    (a_scale.size(1) == kb && a_scale.size(2) == max_M);
    TORCH_CHECK(ok_shape, "a_scale shape mismatch for E=0");
  }
  TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat32, "out_dtype must be bf16 or fp32");
  c10::cuda::CUDAGuard guard(a.device());
  torch::Tensor out =
      (out_ptr != nullptr) ? *out_ptr : torch::empty({E, max_M, N}, a.options().dtype(dt));
  if (out_ptr != nullptr) {
    TORCH_CHECK(out.is_cuda() && out.device() == a.device() && out.is_contiguous() &&
                    out.dim() == 3 && out.size(0) == E && out.size(1) == max_M &&
                    out.size(2) == N && out.scalar_type() == dt,
                "out mismatch");
    check_out_aligned_and_disjoint(out, dt, {&a, &b, &a_scale, &b_scale, &masked_m});
  }
  if (E == 0 || max_M == 0) return out;
  DType hg_dt = (dt == torch::kBFloat16) ? DType::BF16 : DType::FP32;
  auto s = fp8_grouped_gemm_nt_masked(
      a.data_ptr(), b.data_ptr(), a_scale.data_ptr<float>(), a_scale.stride(0), asi.stride_m,
      asi.stride_k, asi.mn_major, b_scale.data_ptr<float>(), blay, masked_m.data_ptr<int32_t>(), E,
      max_M, N, K, out.data_ptr(), hg_dt, at::cuda::getCurrentCUDAStream());
  check_status(s, "fp8_grouped_gemm_nt_masked");
  return out;
}

torch::Tensor fp8_grouped_gemm_nt_masked_op(
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_scale,
    const torch::Tensor& b_scale, const torch::Tensor& masked_m,
    const std::string& a_scale_layout, const std::string& b_scale_layout,
    c10::optional<torch::ScalarType> out_dtype) {
  return fp8_grouped_gemm_nt_masked_impl(a, b, a_scale, b_scale, masked_m, a_scale_layout,
                                         b_scale_layout, out_dtype.value_or(torch::kBFloat16),
                                         nullptr);
}

torch::Tensor fp8_grouped_gemm_nt_masked_out_op(
    const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& a_scale,
    const torch::Tensor& b_scale, const torch::Tensor& masked_m, torch::Tensor out,
    const std::string& a_scale_layout, const std::string& b_scale_layout) {
  return fp8_grouped_gemm_nt_masked_impl(a, b, a_scale, b_scale, masked_m, a_scale_layout,
                                         b_scale_layout, out.scalar_type(), &out);
}

void run_fused_moe_checked(
    const torch::Tensor& hidden_states, const torch::Tensor& w1, const torch::Tensor& w2,
    const torch::Tensor& w1_scale, const torch::Tensor& w2_scale, const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights, const c10::optional<torch::Tensor>& a1_scale_opt,
    const std::string& a1_scale_layout, const std::string& w_scale_layout,
    const std::string& w1_order, double a_scale_eps, bool apply_router_weight_on_input,
    int64_t local_expert_offset, bool do_finalize, bool deterministic,
    const std::string& reduction_mode, const std::string& tile_policy,
    const c10::optional<torch::Tensor>& ws_opt, torch::Tensor& out,
    torch::Tensor* out_token_map, torch::Tensor* out_m_offsets) {
  TORCH_CHECK(hidden_states.is_cuda() && w1.is_cuda() && w2.is_cuda() && topk_ids.is_cuda() &&
                  topk_weights.is_cuda(),
              "fused_moe_fp8: all tensors must be CUDA");
  auto dev = hidden_states.device();
  TORCH_CHECK(w1.device() == dev && w2.device() == dev && w1_scale.device() == dev &&
                  w2_scale.device() == dev && topk_ids.device() == dev &&
                  topk_weights.device() == dev && out.device() == dev,
              "fused_moe_fp8: all tensors must be on the same CUDA device");
  TORCH_CHECK(hidden_states.is_contiguous() && w1.is_contiguous() && w2.is_contiguous() &&
                  w1_scale.is_contiguous() && w2_scale.is_contiguous() &&
                  topk_ids.is_contiguous() && topk_weights.is_contiguous(),
              "fused_moe_fp8: inputs must be contiguous");
  TORCH_CHECK(hidden_states.dim() == 2 && w1.dim() == 3 && w2.dim() == 3 && topk_ids.dim() == 2 &&
                  topk_weights.dim() == 2,
              "fused_moe_fp8: invalid tensor dims");
  bool is_fp8 = (hidden_states.scalar_type() == torch::kFloat8_e4m3fn);
  TORCH_CHECK(is_fp8 || hidden_states.scalar_type() == torch::kBFloat16,
              "hidden_states must be bfloat16 or float8_e4m3fn");
  TORCH_CHECK(w1.scalar_type() == torch::kFloat8_e4m3fn &&
                  w2.scalar_type() == torch::kFloat8_e4m3fn,
              "w1 and w2 must be float8_e4m3fn");
  TORCH_CHECK(w1_scale.scalar_type() == torch::kFloat32 &&
                  w2_scale.scalar_type() == torch::kFloat32,
              "w1_scale and w2_scale must be float32");
  TORCH_CHECK(topk_ids.scalar_type() == torch::kInt32 &&
                  topk_weights.scalar_type() == torch::kFloat32,
              "topk_ids must be int32 and topk_weights must be float32");

  int64_t T = hidden_states.size(0), H = hidden_states.size(1);
  int64_t E_local = w1.size(0), I2 = w1.size(1);
  TORCH_CHECK(I2 % 2 == 0, "w1.size(1) must be 2*I");
  int64_t I = I2 / 2;
  int64_t top_k = topk_ids.size(1);
  TORCH_CHECK(top_k > 0, "top_k must be > 0");
  TORCH_CHECK(std::isfinite(a_scale_eps) && a_scale_eps >= 0.0,
              "a_scale_eps must be finite and >= 0");
  if (hidden_states.numel() > 0) {
    uintptr_t xa = is_fp8 ? 16 : 4;
    TORCH_CHECK((reinterpret_cast<uintptr_t>(hidden_states.data_ptr()) % xa) == 0,
                "hidden_states data_ptr must be ", xa, "-byte aligned");
  }
  TORCH_CHECK(w1.size(2) == H && w2.size(0) == E_local && w2.size(1) == H && w2.size(2) == I,
              "w1/w2 shape mismatch");
  TORCH_CHECK(topk_ids.size(0) == T && topk_weights.size(0) == T && topk_weights.size(1) == top_k,
              "topk_ids/topk_weights shape mismatch");
  TORCH_CHECK(H > 0 && I > 0 && H % 128 == 0 && I % 128 == 0, "Require H%128==0 and I%128==0");

  auto wlay = parse_b_layout(w_scale_layout);
  auto w1ord = parse_w1_order(w1_order);
  auto rmode = parse_reduction_mode(reduction_mode);
  auto pol = parse_tile_policy(tile_policy);
  TORCH_CHECK(w1_scale.dim() == 3 && w2_scale.dim() == 3 && w1_scale.size(0) == E_local &&
                  w2_scale.size(0) == E_local,
              "w1_scale/w2_scale must be 3D [E_local, ...]");
  if (wlay == BScaleLayout::NK) {
    TORCH_CHECK(w1_scale.size(1) == (2 * I) / 128 && w1_scale.size(2) == H / 128 &&
                    w2_scale.size(1) == H / 128 && w2_scale.size(2) == I / 128,
                "w1_scale/w2_scale NK shape mismatch");
  } else {
    TORCH_CHECK(w1_scale.size(1) == H / 128 && w1_scale.size(2) == (2 * I) / 128 &&
                    w2_scale.size(1) == I / 128 && w2_scale.size(2) == H / 128,
                "w1_scale/w2_scale KN shape mismatch");
  }

  AScaleInfo asi{};
  const float* a1s_ptr = nullptr;
  if (is_fp8) {
    TORCH_CHECK(a1_scale_opt.has_value(), "a1_scale is required when hidden_states is float8_e4m3fn");
    auto& a1s = a1_scale_opt.value();
    TORCH_CHECK(a1s.device() == dev, "a1_scale must be on the same CUDA device");
    asi = resolve_a_scale_2d(a1s, T, H / 128, a1_scale_layout);
    a1s_ptr = a1s.data_ptr<float>();
  }

  const torch::Tensor* a1s_tensor = a1_scale_opt.has_value() ? &a1_scale_opt.value() : nullptr;
  int64_t M_cap = T * top_k;
  if (do_finalize) {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16 &&
                    out.dim() == 2 && out.size(0) == T && out.size(1) == H,
                "out must be contiguous BF16 [T, H]");
    check_out_aligned_and_disjoint(
        out, torch::kBFloat16,
        {&hidden_states, &w1, &w2, &w1_scale, &w2_scale, &topk_ids, &topk_weights, a1s_tensor});
  } else {
    TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == torch::kBFloat16 &&
                    out.dim() == 2 && out.size(0) == M_cap && out.size(1) == H,
                "out_fc2 must be contiguous BF16 [T*top_k, H]");
    TORCH_CHECK(out_token_map && out_m_offsets && out_token_map->is_cuda() &&
                    out_token_map->device() == dev && out_token_map->is_contiguous() &&
                    out_token_map->scalar_type() == torch::kInt32 && out_token_map->dim() == 1 &&
                    out_token_map->size(0) == M_cap,
                "out_token_map must be contiguous int32 [T*top_k]");
    TORCH_CHECK(out_m_offsets->is_cuda() && out_m_offsets->device() == dev &&
                    out_m_offsets->is_contiguous() && out_m_offsets->scalar_type() == torch::kInt32 &&
                    out_m_offsets->dim() == 1 && out_m_offsets->size(0) == E_local + 1,
                "out_m_offsets must be contiguous int32 [E_local+1]");
    check_out_aligned_and_disjoint(
        out, torch::kBFloat16,
        {&hidden_states, &w1, &w2, &w1_scale, &w2_scale, &topk_ids, &topk_weights, a1s_tensor,
         out_token_map, out_m_offsets});
    check_out_aligned_and_disjoint(
        *out_token_map, torch::kInt32,
        {&hidden_states, &w1, &w2, &w1_scale, &w2_scale, &topk_ids, &topk_weights, a1s_tensor,
         &out, out_m_offsets});
    check_out_aligned_and_disjoint(
        *out_m_offsets, torch::kInt32,
        {&hidden_states, &w1, &w2, &w1_scale, &w2_scale, &topk_ids, &topk_weights, a1s_tensor,
         &out, out_token_map});
  }

  c10::cuda::CUDAGuard guard(dev);
  bool need_fp32_scratch =
      do_finalize && !deterministic && (rmode == ReductionMode::Auto || rmode == ReductionMode::Fp32Atomic);
  size_t need_ws = moe_workspace_bytes(T, E_local, top_k, H, I, need_fp32_scratch, is_fp8);
  torch::Tensor ws_tmp;
  void* ws_ptr = nullptr;
  size_t ws_bytes = 0;
  if (ws_opt.has_value()) {
    auto& w = ws_opt.value();
    TORCH_CHECK(w.is_cuda() && w.device() == dev && w.is_contiguous() && w.nbytes() >= need_ws,
                "workspace too small or wrong device: need ", need_ws, " bytes");
    check_workspace_aligned_and_disjoint(
        w, {&hidden_states, &w1, &w2, &w1_scale, &w2_scale, &topk_ids, &topk_weights, a1s_tensor,
            &out, out_token_map, out_m_offsets});
    ws_ptr = w.data_ptr();
    ws_bytes = w.nbytes();
  } else if (T > 0 && E_local > 0) {
    ws_tmp = torch::empty({static_cast<int64_t>(need_ws)}, hidden_states.options().dtype(torch::kUInt8));
    ws_ptr = ws_tmp.data_ptr();
    ws_bytes = need_ws;
  }

  FusedMoEParams p{};
  p.hidden_states = hidden_states.data_ptr();
  p.input_is_fp8 = is_fp8;
  p.a1_scale = a1s_ptr;
  p.a1s_stride_m = asi.stride_m;
  p.a1s_stride_k = asi.stride_k;
  p.a1s_mn_major = asi.mn_major;
  p.w1 = w1.data_ptr();
  p.w2 = w2.data_ptr();
  p.w1_scale = w1_scale.data_ptr<float>();
  p.w2_scale = w2_scale.data_ptr<float>();
  p.w_scale_layout = wlay;
  p.w1_order = w1ord;
  p.topk_ids = topk_ids.data_ptr<int32_t>();
  p.topk_weights = topk_weights.data_ptr<float>();
  p.T = T;
  p.E_local = E_local;
  p.top_k = top_k;
  p.H = H;
  p.I = I;
  p.local_expert_offset = local_expert_offset;
  p.a_scale_eps = static_cast<float>(a_scale_eps);
  p.apply_router_weight_on_input = apply_router_weight_on_input;
  p.do_finalize = do_finalize;
  p.deterministic = deterministic;
  p.reduction_mode = rmode;
  p.tile_policy = pol;
  p.out = out.data_ptr();
  p.out_token_map = out_token_map ? out_token_map->data_ptr<int32_t>() : nullptr;
  p.out_m_offsets = out_m_offsets ? out_m_offsets->data_ptr<int32_t>() : nullptr;
  p.workspace = ws_ptr;
  p.workspace_bytes = ws_bytes;

  check_status(fused_moe_fp8(p, at::cuda::getCurrentCUDAStream()), "fused_moe_fp8");
}

torch::Tensor fused_moe_fp8_op(
    const torch::Tensor& hidden_states, const torch::Tensor& w1, const torch::Tensor& w2,
    const torch::Tensor& w1_scale, const torch::Tensor& w2_scale, const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights, c10::optional<torch::Tensor> a1_scale,
    const std::string& a1_scale_layout, const std::string& w_scale_layout,
    const std::string& w1_order, double a_scale_eps, bool apply_router_weight_on_input,
    int64_t local_expert_offset, bool deterministic, const std::string& reduction_mode,
    const std::string& tile_policy, c10::optional<torch::Tensor> workspace) {
  TORCH_CHECK(hidden_states.is_cuda() && hidden_states.dim() == 2,
              "hidden_states must be a 2D CUDA tensor");
  c10::cuda::CUDAGuard guard(hidden_states.device());
  auto out = torch::empty({hidden_states.size(0), hidden_states.size(1)},
                          hidden_states.options().dtype(torch::kBFloat16));
  run_fused_moe_checked(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights, a1_scale,
                        a1_scale_layout, w_scale_layout, w1_order, a_scale_eps,
                        apply_router_weight_on_input, local_expert_offset, true, deterministic,
                        reduction_mode, tile_policy, workspace, out, nullptr, nullptr);
  return out;
}

torch::Tensor fused_moe_fp8_out_op(
    const torch::Tensor& hidden_states, const torch::Tensor& w1, const torch::Tensor& w2,
    const torch::Tensor& w1_scale, const torch::Tensor& w2_scale, const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights, torch::Tensor out, c10::optional<torch::Tensor> a1_scale,
    const std::string& a1_scale_layout, const std::string& w_scale_layout,
    const std::string& w1_order, double a_scale_eps, bool apply_router_weight_on_input,
    int64_t local_expert_offset, bool deterministic, const std::string& reduction_mode,
    const std::string& tile_policy, c10::optional<torch::Tensor> workspace) {
  run_fused_moe_checked(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights, a1_scale,
                        a1_scale_layout, w_scale_layout, w1_order, a_scale_eps,
                        apply_router_weight_on_input, local_expert_offset, true, deterministic,
                        reduction_mode, tile_policy, workspace, out, nullptr, nullptr);
  return out;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_moe_fp8_unfinalized_op(
    const torch::Tensor& hidden_states, const torch::Tensor& w1, const torch::Tensor& w2,
    const torch::Tensor& w1_scale, const torch::Tensor& w2_scale, const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights, c10::optional<torch::Tensor> a1_scale,
    const std::string& a1_scale_layout, const std::string& w_scale_layout,
    const std::string& w1_order, double a_scale_eps, bool apply_router_weight_on_input,
    int64_t local_expert_offset, const std::string& tile_policy,
    c10::optional<torch::Tensor> workspace) {
  TORCH_CHECK(hidden_states.is_cuda() && hidden_states.dim() == 2 && topk_ids.dim() == 2 &&
                  w1.dim() == 3,
              "hidden_states/topk_ids must be 2D and w1 must be 3D CUDA tensors");
  c10::cuda::CUDAGuard guard(hidden_states.device());
  int64_t M_cap = hidden_states.size(0) * topk_ids.size(1);
  auto fc2 = torch::empty({M_cap, hidden_states.size(1)},
                          hidden_states.options().dtype(torch::kBFloat16));
  auto tmap = torch::empty({M_cap}, hidden_states.options().dtype(torch::kInt32));
  auto moff = torch::empty({w1.size(0) + 1}, hidden_states.options().dtype(torch::kInt32));
  run_fused_moe_checked(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights, a1_scale,
                        a1_scale_layout, w_scale_layout, w1_order, a_scale_eps,
                        apply_router_weight_on_input, local_expert_offset, false, true, "auto",
                        tile_policy, workspace, fc2, &tmap, &moff);
  return {fc2, tmap, moff};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fused_moe_fp8_unfinalized_out_op(
    const torch::Tensor& hidden_states, const torch::Tensor& w1, const torch::Tensor& w2,
    const torch::Tensor& w1_scale, const torch::Tensor& w2_scale, const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights, torch::Tensor fc2, torch::Tensor tmap, torch::Tensor moff,
    c10::optional<torch::Tensor> a1_scale, const std::string& a1_scale_layout,
    const std::string& w_scale_layout, const std::string& w1_order, double a_scale_eps,
    bool apply_router_weight_on_input, int64_t local_expert_offset, const std::string& tile_policy,
    c10::optional<torch::Tensor> workspace) {
  run_fused_moe_checked(hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights, a1_scale,
                        a1_scale_layout, w_scale_layout, w1_order, a_scale_eps,
                        apply_router_weight_on_input, local_expert_offset, false, true, "auto",
                        tile_policy, workspace, fc2, &tmap, &moff);
  return {fc2, tmap, moff};
}

#ifdef HYPERGEMM_BUILD_TESTS
torch::Tensor fp8_gemm_nt_legacy_ref_op(const torch::Tensor& a, const torch::Tensor& b,
                                        const torch::Tensor& a_scale, const torch::Tensor& b_scale,
                                        const std::string& a_scale_layout,
                                        const std::string& b_scale_layout) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "a and b must be CUDA tensors");
  TORCH_CHECK(b.device() == a.device() && a_scale.device() == a.device() &&
                  b_scale.device() == a.device(),
              "All input tensors must be on the same CUDA device");
  TORCH_CHECK(a.scalar_type() == torch::kFloat8_e4m3fn && b.scalar_type() == torch::kFloat8_e4m3fn,
              "a and b must be float8_e4m3fn");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "a and b must be contiguous");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be 2D");
  int64_t M = a.size(0), K = a.size(1), N = b.size(0);
  TORCH_CHECK(b.size(1) == K, "K mismatch");
  TORCH_CHECK(K % 128 == 0 && N % 128 == 0, "Require N%128==0 and K%128==0");
  auto asi = resolve_a_scale_2d(a_scale, M, K / 128, a_scale_layout);
  auto blay = parse_b_layout(b_scale_layout);
  check_b_scale_2d(b_scale, N / 128, K / 128, blay);
  c10::cuda::CUDAGuard guard(a.device());
  auto out = torch::empty({M, N}, a.options().dtype(torch::kFloat32));
  auto s = fp8_gemm_nt_legacy_ref(a.data_ptr(), b.data_ptr(), a_scale.data_ptr<float>(),
                                  asi.stride_m, asi.stride_k, b_scale.data_ptr<float>(), blay,
                                  out.data_ptr<float>(), M, N, K,
                                  at::cuda::getCurrentCUDAStream());
  check_status(s, "fp8_gemm_nt_legacy_ref");
  return out;
}
#endif

}  // namespace

TORCH_LIBRARY(hypergemm, m) {
  m.def("device_info(int device=-1) -> int[]");
  m.def("grouped_gemm_workspace_bytes(int E, int M_cap, int N, int K) -> int");
  m.def("moe_workspace_bytes(int T, int E_local, int top_k, int H, int I, bool need_fp32_scratch, bool prequant_input) -> int");
  m.def("fp8_gemm_nt(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, str a_scale_layout='auto', str b_scale_layout='NK', ScalarType? out_dtype=None, int variant_override=-1) -> Tensor");
  m.def("fp8_gemm_nt_out(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, Tensor(a!) out, str a_scale_layout='auto', str b_scale_layout='NK', int variant_override=-1) -> Tensor(a!)");
  m.def("fp8_grouped_gemm_nt_contiguous(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, Tensor m_offsets, str a_scale_layout='auto', str b_scale_layout='NK', ScalarType? out_dtype=None, Tensor(b!)? workspace=None, str tile_policy='auto') -> Tensor");
  m.def("fp8_grouped_gemm_nt_contiguous_out(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, Tensor m_offsets, Tensor(a!) out, str a_scale_layout='auto', str b_scale_layout='NK', Tensor(b!)? workspace=None, str tile_policy='auto') -> Tensor(a!)");
  m.def("fp8_grouped_gemm_nt_masked(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, Tensor masked_m, str a_scale_layout='auto', str b_scale_layout='NK', ScalarType? out_dtype=None) -> Tensor");
  m.def("fp8_grouped_gemm_nt_masked_out(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, Tensor masked_m, Tensor(a!) out, str a_scale_layout='auto', str b_scale_layout='NK') -> Tensor(a!)");
  m.def("fused_moe_fp8(Tensor hidden_states, Tensor w1, Tensor w2, Tensor w1_scale, Tensor w2_scale, Tensor topk_ids, Tensor topk_weights, Tensor? a1_scale=None, str a1_scale_layout='auto', str w_scale_layout='NK', str w1_order='gate_up', float a_scale_eps=1e-12, bool apply_router_weight_on_input=False, int local_expert_offset=0, bool deterministic=True, str reduction_mode='auto', str tile_policy='auto', Tensor(b!)? workspace=None) -> Tensor");
  m.def("fused_moe_fp8_out(Tensor hidden_states, Tensor w1, Tensor w2, Tensor w1_scale, Tensor w2_scale, Tensor topk_ids, Tensor topk_weights, Tensor(a!) out, Tensor? a1_scale=None, str a1_scale_layout='auto', str w_scale_layout='NK', str w1_order='gate_up', float a_scale_eps=1e-12, bool apply_router_weight_on_input=False, int local_expert_offset=0, bool deterministic=True, str reduction_mode='auto', str tile_policy='auto', Tensor(b!)? workspace=None) -> Tensor(a!)");
  m.def("fused_moe_fp8_unfinalized(Tensor hidden_states, Tensor w1, Tensor w2, Tensor w1_scale, Tensor w2_scale, Tensor topk_ids, Tensor topk_weights, Tensor? a1_scale=None, str a1_scale_layout='auto', str w_scale_layout='NK', str w1_order='gate_up', float a_scale_eps=1e-12, bool apply_router_weight_on_input=False, int local_expert_offset=0, str tile_policy='auto', Tensor(b!)? workspace=None) -> (Tensor, Tensor, Tensor)");
  m.def("fused_moe_fp8_unfinalized_out(Tensor hidden_states, Tensor w1, Tensor w2, Tensor w1_scale, Tensor w2_scale, Tensor topk_ids, Tensor topk_weights, Tensor(a!) out_fc2, Tensor(c!) out_token_map, Tensor(d!) out_m_offsets, Tensor? a1_scale=None, str a1_scale_layout='auto', str w_scale_layout='NK', str w1_order='gate_up', float a_scale_eps=1e-12, bool apply_router_weight_on_input=False, int local_expert_offset=0, str tile_policy='auto', Tensor(b!)? workspace=None) -> (Tensor(a!), Tensor(c!), Tensor(d!))");
#ifdef HYPERGEMM_BUILD_TESTS
  m.def("fp8_gemm_nt_legacy_ref(Tensor a, Tensor b, Tensor a_scale, Tensor b_scale, str a_scale_layout='auto', str b_scale_layout='NK') -> Tensor");
#endif
}

TORCH_LIBRARY_IMPL(hypergemm, CompositeImplicitAutograd, m) {
  m.impl("device_info", device_info);
  m.impl("grouped_gemm_workspace_bytes", grouped_gemm_workspace_bytes_op);
  m.impl("moe_workspace_bytes", moe_workspace_bytes_op);
}

TORCH_LIBRARY_IMPL(hypergemm, CUDA, m) {
  m.impl("fp8_gemm_nt", fp8_gemm_nt_op);
  m.impl("fp8_gemm_nt_out", fp8_gemm_nt_out_op);
  m.impl("fp8_grouped_gemm_nt_contiguous", fp8_grouped_gemm_nt_contiguous_op);
  m.impl("fp8_grouped_gemm_nt_contiguous_out", fp8_grouped_gemm_nt_contiguous_out_op);
  m.impl("fp8_grouped_gemm_nt_masked", fp8_grouped_gemm_nt_masked_op);
  m.impl("fp8_grouped_gemm_nt_masked_out", fp8_grouped_gemm_nt_masked_out_op);
  m.impl("fused_moe_fp8", fused_moe_fp8_op);
  m.impl("fused_moe_fp8_out", fused_moe_fp8_out_op);
  m.impl("fused_moe_fp8_unfinalized", fused_moe_fp8_unfinalized_op);
  m.impl("fused_moe_fp8_unfinalized_out", fused_moe_fp8_unfinalized_out_op);
#ifdef HYPERGEMM_BUILD_TESTS
  m.impl("fp8_gemm_nt_legacy_ref", fp8_gemm_nt_legacy_ref_op);
#endif
}

}  // namespace hypergemm_py

// Minimal CPython module init so `import hypergemm._C` registers TORCH_LIBRARY cleanly.
static PyModuleDef g_hypergemm_module = {
    PyModuleDef_HEAD_INIT, "_C",    "HyperGEMM SM120 FP8 CUDA operators",
    -1,                    nullptr, nullptr,
    nullptr,               nullptr, nullptr};

PyMODINIT_FUNC PyInit__C(void) { return PyModule_Create(&g_hypergemm_module); }
