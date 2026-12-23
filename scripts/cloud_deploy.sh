#!/usr/bin/env bash
# One-click fresh cloud environment deployment for HyperGEMM Blackwell SM120 E2E verification (M6.1).
#
# Creates TWO isolated virtual environments via `uv venv --seed` + `python -m pip` (no bare `pip`):
#   1. $WORKDIR/venv_native    : UNPATCHED native vllm==0.35.0 (Group A baseline; zero hypergemm installed)
#   2. $WORKDIR/venv_hypergemm : vllm==0.35.0 + non-editable hypergemm .whl + patches/vllm_register.diff
#                                (Groups B, C, optional bf16_atomic, and NCU profiling)
#
# Usage:
#   REPO_DIR=/path/to/HyperGEMM WORKDIR=$HOME/hypergemm_cloud bash scripts/cloud_deploy.sh
# Optional env vars:
#   MODEL=Qwen/Qwen3-30B-A3B-FP8   MODEL_REVISION=""   SKIP_MODEL_DOWNLOAD=0
#   VLLM_VERSION=0.35.0            SKIP_LOCAL_SMOKE=0
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
WORKDIR="${WORKDIR:-$HOME/hypergemm_cloud}"
VLLM_VERSION="${VLLM_VERSION:-0.35.0}"
MODEL="${MODEL:-Qwen/Qwen3-30B-A3B-FP8}"
MODEL_REVISION="${MODEL_REVISION:-}"
SKIP_MODEL_DOWNLOAD="${SKIP_MODEL_DOWNLOAD:-0}"
SKIP_LOCAL_SMOKE="${SKIP_LOCAL_SMOKE:-0}"

mkdir -p "$WORKDIR/results" "$WORKDIR/wheelhouse"
DEPLOY_LOG="$WORKDIR/results/deploy.log"
exec > >(tee -a "$DEPLOY_LOG") 2>&1

echo "=== [1/6] Hardware, CUDA, Disk & Profiler Preflight ==="
nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap,power.limit --format=csv
df -h / /tmp "$WORKDIR"

if ! command -v nvcc >/dev/null 2>&1; then
  if [ -x /usr/local/cuda/bin/nvcc ]; then
    export PATH="/usr/local/cuda/bin:$PATH"
  else
    echo "ERROR: nvcc not found in PATH or /usr/local/cuda/bin" >&2
    exit 1
  fi
fi
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version

# Auto-detect SM120 target arch (120f requires CUDA >= 13.1; fall back to 120a on CUDA 13.0).
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n 1)"
if [ -z "${HYPERGEMM_CUDA_ARCHS:-}" ]; then
  if awk "BEGIN {exit !($CUDA_VER >= 13.1)}"; then
    export HYPERGEMM_CUDA_ARCHS="120f"
  else
    export HYPERGEMM_CUDA_ARCHS="120a"
  fi
fi
echo "CUDA_HOME=$CUDA_HOME | CUDA_VER=$CUDA_VER | HYPERGEMM_CUDA_ARCHS=$HYPERGEMM_CUDA_ARCHS"

# Ensure system build tools (cmake, ninja, g++, patch, curl, git)
if ! command -v ninja >/dev/null 2>&1 || ! command -v patch >/dev/null 2>&1 || ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
  if [ "$(id -u)" -eq 0 ] && command -v apt-get >/dev/null 2>&1; then
    apt-get update && apt-get install -y --no-install-recommends cmake ninja-build build-essential patch curl git
  else
    echo "WARN: Missing one of cmake/ninja/g++/patch/curl/git and not root; install them before continuing." >&2
  fi
fi

# Ensure uv
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo ""
echo "=== [2/6] Create Isolated Virtual Environments (uv venv --seed) ==="
VENV_NATIVE="$WORKDIR/venv_native"
VENV_HG="$WORKDIR/venv_hypergemm"

if [ ! -x "$VENV_NATIVE/bin/python" ]; then
  uv venv --seed --python 3.12 "$VENV_NATIVE"
fi
uv pip install --python "$VENV_NATIVE/bin/python" \
  "vllm==${VLLM_VERSION}" "lm-eval>=0.4.8" "hf_transfer" "huggingface_hub"

if [ ! -x "$VENV_HG/bin/python" ]; then
  uv venv --seed --python 3.12 "$VENV_HG"
fi
uv pip install --python "$VENV_HG/bin/python" \
  "vllm==${VLLM_VERSION}" "lm-eval>=0.4.8" "pytest>=8.0" "hf_transfer" "huggingface_hub" \
  "setuptools>=68" "wheel" "cmake>=3.26" "ninja"

echo ""
echo "=== [3/6] Fetch Pinned CUTLASS, Build Non-Editable Wheel & Patch vLLM ==="
bash "$REPO_DIR/scripts/fetch_cutlass.sh"

# Build wheel strictly via venv's `python -m pip` (never bare `pip`) from clean temp copy
rm -f "$WORKDIR/wheelhouse/"hypergemm-*.whl
"$VENV_HG/bin/python" -m pip wheel --no-build-isolation --no-deps "$REPO_DIR" -w "$WORKDIR/wheelhouse/"
"$VENV_HG/bin/python" -m pip install --no-deps --force-reinstall "$WORKDIR/wheelhouse/"hypergemm-*.whl

# Verify installed wheel paths & portable RUNPATH (zero host RPATH)
(cd /tmp && "$VENV_HG/bin/python" - <<'PY'
import glob, os, subprocess, sys, hypergemm
c_file = getattr(getattr(hypergemm, "_C", None), "__file__", "")
print("python:", sys.executable)
print("hypergemm.__file__:", hypergemm.__file__)
print("hypergemm._C.__file__:", c_file)
assert "site-packages" in hypergemm.__file__, f"Not imported from site-packages: {hypergemm.__file__}"
assert os.path.exists(c_file), f"Missing _C extension: {c_file}"
out = subprocess.check_output(["readelf", "-d", c_file], text=True)
for line in out.splitlines():
    if "RPATH" in line or "RUNPATH" in line:
        print("ELF:", line.strip())
        assert "$ORIGIN/../torch/lib" in line, f"Unexpected RUNPATH: {line}"
PY
)

# Patch ONLY venv_hypergemm (leave venv_native 100% UNPATCHED for Group A!)
VLLM_HG_ROOT="$("$VENV_HG/bin/python" -c 'import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))')"
if patch -d "$VLLM_HG_ROOT" -p1 --reverse --dry-run --force < "$REPO_DIR/patches/vllm_register.diff" >/dev/null 2>&1; then
  echo "vllm_register.diff already applied in venv_hypergemm."
else
  patch -d "$VLLM_HG_ROOT" -p1 --dry-run < "$REPO_DIR/patches/vllm_register.diff"
  patch -d "$VLLM_HG_ROOT" -p1 < "$REPO_DIR/patches/vllm_register.diff"
  echo "Applied vllm_register.diff to venv_hypergemm cleanly."
fi

# Verify venv_native is genuinely UNPATCHED
"$VENV_NATIVE/bin/python" - <<'PY'
from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
assert not hasattr(Fp8MoeBackend, "HYPERGEMM"), "ERROR: venv_native MUST remain unpatched!"
print("Verified venv_native is 100% unpatched native vLLM.")
PY

echo ""
echo "=== [4/6] Record Environment & NCU Permission Probe ==="
set +e
bash "$REPO_DIR/benchmarks/profile_ncu.sh" --probe "$WORKDIR/results/ncu_probe_deploy.json" "$VENV_HG/bin/python"
NCU_PROBE_RC=$?
set -e
echo "NCU probe exit code: $NCU_PROBE_RC (0=OK, 3=BLOCKED_BY_HOST_PERMISSION, 4=MISSING_NCU)"

"$VENV_HG/bin/python" - "$WORKDIR" "$REPO_DIR" "$VENV_NATIVE" "$VENV_HG" "$MODEL" "$MODEL_REVISION" "$NCU_PROBE_RC" <<'PY'
import json, os, subprocess, sys, torch, vllm, hypergemm
workdir, repo_dir, vn, vh, model, rev, ncu_rc = sys.argv[1:8]
def _sha(d):
    try:
        return subprocess.check_output(["git", "-C", d, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "archive"
rec = {
    "repo_commit": _sha(repo_dir),
    "model": model,
    "model_revision_requested": rev or "default",
    "venv_native_python": os.path.join(vn, "bin/python"),
    "venv_hypergemm_python": os.path.join(vh, "bin/python"),
    "torch_version": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "vllm_version": vllm.__version__,
    "hypergemm_version": hypergemm.__version__,
    "hypergemm_file": hypergemm.__file__,
    "hypergemm_c_file": getattr(getattr(hypergemm, "_C", None), "__file__", ""),
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_cc": list(torch.cuda.get_device_capability(0)),
    "ncu_probe_rc": int(ncu_rc),
}
out = os.path.join(workdir, "results", "deploy_env.json")
with open(out, "w", encoding="utf-8") as f:
    json.dump(rec, f, indent=2)
print("Wrote", out)
PY

echo ""
echo "=== [5/6] Fast Single-Layer Qwen3-30B-A3B Smoke Gate (Before 30GB Download) ==="
if [ "$SKIP_LOCAL_SMOKE" != "1" ]; then
  (cd /tmp && "$VENV_NATIVE/bin/python" "$REPO_DIR/benchmarks/verify_local_vllm.py" \
    --shape qwen3_30b --group A_auto --out-json "$WORKDIR/results/smoke_native_qwen3_A.json")
  (cd /tmp && "$VENV_HG/bin/python" "$REPO_DIR/benchmarks/verify_local_vllm.py" \
    --shape qwen3_30b --group all --out-json "$WORKDIR/results/smoke_patched_qwen3_ABC.json")
  "$VENV_HG/bin/python" - "$WORKDIR/results/smoke_native_qwen3_A.json" "$WORKDIR/results/smoke_patched_qwen3_ABC.json" <<'PY'
import json, sys
nat = json.load(open(sys.argv[1]))["groups"]["A_auto"]
pat = json.load(open(sys.argv[2]))["groups"]["A_auto"]
assert nat["actual_fp8_backend"] == pat["actual_fp8_backend"], (
    f"Patch changed auto backend! native={nat['actual_fp8_backend']} vs patched={pat['actual_fp8_backend']}"
)
print(f"Verified Group A backend parity: native={nat['actual_fp8_backend']} ({nat['actual_fused_experts_cls']}) == patched")
PY
fi

echo ""
echo "=== [6/6] Pre-Download Model Snapshot & Pin Resolved Revision ==="
if [ "$SKIP_MODEL_DOWNLOAD" != "1" ]; then
  export HF_HUB_ENABLE_HF_TRANSFER=1
  "$VENV_HG/bin/python" - "$MODEL" "$MODEL_REVISION" "$WORKDIR/results/model_snapshot.json" <<'PY'
import json, os, sys
from huggingface_hub import HfApi, snapshot_download
model, rev, out_p = sys.argv[1:4]
kwargs = {"revision": rev} if rev else {}
local_path = snapshot_download(model, **kwargs)
resolved_sha = "unknown"
try:
    info = HfApi().model_info(model, **kwargs)
    resolved_sha = info.sha or "unknown"
except Exception:
    pass
rec = {"model": model, "requested_revision": rev or "default", "resolved_sha": resolved_sha, "local_path": local_path}
with open(out_p, "w", encoding="utf-8") as f:
    json.dump(rec, f, indent=2)
print(json.dumps(rec, indent=2))
PY
fi

echo ""
echo "=================================================================="
echo "CLOUD DEPLOYMENT COMPLETE!"
echo "  venv_native    : $VENV_NATIVE (unpatched vLLM $VLLM_VERSION for Group A)"
echo "  venv_hypergemm : $VENV_HG (patched vLLM $VLLM_VERSION + HyperGEMM wheel)"
echo "Next step: run phased E2E suite:"
echo "  WORKDIR=$WORKDIR MODEL=$MODEL TP=1 bash $REPO_DIR/benchmarks/e2e_vllm_qwen3.sh"
echo "=================================================================="
