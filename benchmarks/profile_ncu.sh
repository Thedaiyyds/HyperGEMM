#!/usr/bin/env bash
set -euo pipefail
# Hardened Nsight Compute (ncu) helper for HyperGEMM (M6.1).
#
# Modes:
#   1. Preflight permission & metric probe (never modifies system permissions):
#        bash benchmarks/profile_ncu.sh --probe [out_json]
#      Exits 0 if GPU counters are accessible, 3 if blocked by ERR_NVGPUCTRPERM, 4 if ncu missing.
#
#   2. Targeted single-shape profiling using cudaProfilerStart/Stop (--profile-from-start off):
#        NCU_SET=roofline NCU_OUT=out_prefix NCU_PROFILE_FROM_START=off \
#        NCU_KERNEL_NAME="regex:fc1_.*|fc2_.*" \
#        bash benchmarks/profile_ncu.sh python3 benchmarks/profile_ncu_targets.py --target moe_qwen3_t4096
#
#   3. Full verified target suite (Dense 4096^3, Qwen3-30B T=4096, Qwen3-30B T=16 eager & CG):
#        bash benchmarks/profile_ncu.sh --run-targets <out_dir> [python_bin]
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NCU="${NCU:-$(command -v ncu || echo /usr/local/cuda/bin/ncu)}"

if [ "${1:-}" = "--probe" ]; then
  OUT_JSON="${2:-}"
  PY_BIN="${3:-python3}"
  if ! command -v "$NCU" >/dev/null 2>&1 && [ ! -x "$NCU" ]; then
    STATUS="MISSING_NCU"
    MSG="ncu binary not found at $NCU"
    RC=4
  else
    NCU_VER="$("$NCU" --version 2>&1 | tr '\n' ' ' | sed 's/  */ /g')"
    PROBE_OUT="$("$NCU" --launch-count 1 --metrics gpu__time_duration.sum \
      "$PY_BIN" -c "import torch; x=torch.randn(16,16,device='cuda'); (x@x).sum(); torch.cuda.synchronize()" 2>&1)" && PROBE_RC=0 || PROBE_RC=$?
    if [ "$PROBE_RC" -eq 0 ]; then
      STATUS="OK"
      MSG="GPU performance counters accessible"
      RC=0
    elif echo "$PROBE_OUT" | grep -q "ERR_NVGPUCTRPERM"; then
      STATUS="BLOCKED_BY_HOST_PERMISSION"
      MSG="ERR_NVGPUCTRPERM (RmProfilingAdminOnly=1 or container lacks CAP_SYS_ADMIN)"
      RC=3
    else
      STATUS="PROBE_FAILED"
      MSG="$(echo "$PROBE_OUT" | tail -n 5 | tr '\n' ' ')"
      RC=1
    fi
  fi
  "$PY_BIN" - "$STATUS" "$MSG" "${NCU_VER:-unknown}" "$OUT_JSON" <<'PY'
import json, sys
status, msg, ver, out = sys.argv[1:5]
rec = {"status": status, "message": msg, "ncu_version": ver}
txt = json.dumps(rec, indent=2)
print(txt)
if out:
    with open(out, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
PY
  exit "$RC"
fi

if [ "${1:-}" = "--run-targets" ]; then
  OUT_DIR="${2:?Usage: $0 --run-targets <out_dir> [python_bin]}"
  PY_BIN="${3:-python3}"
  mkdir -p "$OUT_DIR"

  # 1. Probe permissions first; gracefully record BLOCKED status instead of corrupting E2E runs.
  set +e
  bash "$0" --probe "$OUT_DIR/ncu_probe.json" "$PY_BIN"
  PRC=$?
  set -e
  if [ "$PRC" -eq 3 ] || [ "$PRC" -eq 4 ]; then
    echo "WARN: ncu profiling unavailable (probe exit=$PRC); see $OUT_DIR/ncu_probe.json" >&2
    exit "$PRC"
  elif [ "$PRC" -ne 0 ]; then
    echo "ERROR: ncu probe failed unexpectedly (exit=$PRC); see $OUT_DIR/ncu_probe.json" >&2
    exit "$PRC"
  fi

  for tgt in dense_4096 moe_qwen3_t4096 moe_qwen3_t16_eager moe_qwen3_t16_cg; do
    echo "=== NCU Roofline target: $tgt ==="
    SPEC_JSON="$("$PY_BIN" "$SCRIPT_DIR/profile_ncu_targets.py" --target "$tgt" --print-filter-json)"
    KFILTER="$("$PY_BIN" -c 'import json,sys; print(json.loads(sys.argv[1])["ncu_filter"])' "$SPEC_JSON")"
    REQ_ARGS=()
    while IFS= read -r pat; do
      [ -n "$pat" ] && REQ_ARGS+=(--require-pattern "$pat")
    done < <("$PY_BIN" -c 'import json,sys; print("\n".join(json.loads(sys.argv[1])["required_patterns"]))' "$SPEC_JSON")

    REP_PREFIX="$OUT_DIR/ncu_${tgt}"
    NCU_SET=roofline NCU_OUT="$REP_PREFIX" NCU_PROFILE_FROM_START=off NCU_KERNEL_NAME="$KFILTER" \
      bash "$0" "$PY_BIN" "$SCRIPT_DIR/profile_ncu_targets.py" --target "$tgt"

    "$NCU" --import "${REP_PREFIX}.ncu-rep" --csv --page raw > "${REP_PREFIX}.raw.csv"
    "$NCU" --import "${REP_PREFIX}.ncu-rep" --csv --page details > "${REP_PREFIX}.details.csv"
    "$PY_BIN" "$SCRIPT_DIR/verify_ncu_export.py" \
      --csv "${REP_PREFIX}.details.csv" "${REQ_ARGS[@]}" \
      --out "${REP_PREFIX}.verify.json"
  done
  echo "ALL NCU TARGETS CAPTURED AND VERIFIED -> $OUT_DIR"
  exit 0
fi

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 [--probe [out_json] [py_bin] | --run-targets <out_dir> [py_bin] | <command...>]"
  exit 2
fi

EXTRA_ARGS=()
if [ "${NCU_PROFILE_FROM_START:-on}" = "off" ]; then
  EXTRA_ARGS+=(--profile-from-start off)
else
  EXTRA_ARGS+=(--launch-skip "${NCU_LAUNCH_SKIP:-3}" --launch-count "${NCU_LAUNCH_COUNT:-2}")
fi
if [ -n "${NCU_KERNEL_NAME:-}" ]; then
  EXTRA_ARGS+=(--kernel-name "$NCU_KERNEL_NAME")
fi
if [ -n "${NCU_OUT:-}" ]; then
  EXTRA_ARGS+=(-o "$NCU_OUT" -f)
fi

if [ "${NCU_SET:-metrics}" = "roofline" ]; then
  exec "$NCU" --target-processes all --graph-profiling node "${EXTRA_ARGS[@]}" \
    --set roofline --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section WarpStateStats --section Occupancy "$@"
fi

METRICS=(
  sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active
  lts__t_sector_hit_rate.pct
  lts__t_bytes.sum
  dram__bytes_read.sum
  dram__bytes_write.sum
  dram__throughput.avg.pct_of_peak_sustained_elapsed
  smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct
  smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct
  smsp__warp_issue_stalled_barrier_per_warp_active.pct
  smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct
  launch__registers_per_thread
  launch__shared_mem_per_block_allocated
  sm__warps_active.avg.pct_of_peak_sustained_active
  gpu__time_duration.sum
)
IFS=,; MSTR="${METRICS[*]}"; unset IFS
exec "$NCU" --target-processes all --graph-profiling node "${EXTRA_ARGS[@]}" --metrics "$MSTR" "$@"
