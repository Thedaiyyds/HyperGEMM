#pragma once
#include <cstddef>
#include <cstdint>

namespace hypergemm {

enum class Status : int32_t {
  Ok = 0,
  InvalidArgument = 1,
  InvalidAlignment = 2,
  InvalidLayout = 3,
  UnsupportedArch = 4,
  UnsupportedPolicy = 5,
  InsufficientWorkspace = 6,
  CudaError = 7,
  NotImplemented = 8,
};

enum class DType : int32_t {
  BF16 = 0,
  FP32 = 1,
};

enum class AScaleLayout : int32_t {
  Auto = 0,
  MK = 1,  // [M, K/128] row-major (K-contiguous)
  KM = 2,  // [K/128, M] row-major or [M, K/128] with stride (1, M_pad)
};

enum class BScaleLayout : int32_t {
  NK = 0,  // [N/128, K/128] (vLLM default)
  KN = 1,  // [K/128, N/128] (FlashInfer SM12xFp8 compat)
};

enum class TilePolicy : int32_t {
  Auto = 0,
  Static128 = 1,
  Static64 = 2,
  Static32 = 3,
  Static16 = 4,
  RampRt = 5,
  TwoBucket = 6,
  HeteroL2 = 7,
};

enum class ReductionMode : int32_t {
  Auto = 0,
  Fp32Det = 1,
  Fp32Atomic = 2,
  Bf16Atomic = 3,
};

enum class W1Order : int32_t {
  GateUp = 0,  // [gate (0..I-1), up (I..2I-1)] (vLLM default)
  UpGate = 1,  // [up (0..I-1), gate (I..2I-1)] (FlashInfer canonical)
};

struct DeviceProps {
  int device_id = -1;
  int cc_major = 0;
  int cc_minor = 0;
  int sm_count = 0;
  int l2_bytes = 0;
  int smem_per_block_optin = 0;
};

struct TaskDesc {
  int32_t expert_id;
  int32_t row_start;
  int32_t row_count;
  int32_t n_block;
  uint32_t mode;  // tile mode tag
};

inline const char* status_to_string(Status s) {
  switch (s) {
    case Status::Ok: return "Ok";
    case Status::InvalidArgument: return "InvalidArgument";
    case Status::InvalidAlignment: return "InvalidAlignment";
    case Status::InvalidLayout: return "InvalidLayout";
    case Status::UnsupportedArch: return "UnsupportedArch";
    case Status::UnsupportedPolicy: return "UnsupportedPolicy";
    case Status::InsufficientWorkspace: return "InsufficientWorkspace";
    case Status::CudaError: return "CudaError";
    case Status::NotImplemented: return "NotImplemented";
    default: return "Unknown";
  }
}

}  // namespace hypergemm
