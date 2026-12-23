#!/usr/bin/env bash
# Phased, resumable cloud E2E verification suite for Qwen/Qwen3-30B-A3B-FP8 on Blackwell SM120 (M6.1).
#
# Comparison Groups (all sharing identical model, revision, request manifest, seed, prefix-cache=OFF):
#   Group A (`A_native_auto`)       : Unpatched native vLLM default (`venv_native`, omits --moe-backend)
#   Group C (`C_hypergemm_fp32_det`): Forced `--moe-backend hypergemm` (strict FP32 deterministic default)
#   Group B (`B_triton`)            : Forced `--moe-backend triton`
#   Optional (`C_bf16_atomic`)      : Opt-in `bf16_atomic` validated separately in Stage 3
#
# Execution Order & Budget Stop-Gate (Review §1 & §5):
#   stage0_smoke       : Short + 1 long (4096) smoke on A & C FIRST -> stop early if broken
#   stage1_quality_ac  : Greedy + fixed-input teacher-forcing + WikiText-2 PPL for A & C (unique dirs!)
#   stage2_quality_b   : Greedy + fixed-input teacher-forcing + WikiText-2 PPL for B (Triton)
#   stage3_quality_bf16: Separate optional quality gate for `bf16_atomic`
#   stage4_serve_bench : Interleaved multi-round online serving (conc 1 & 16, in 1024/4096/8192, out 128)
#   stage5_trace_proof : Separate `nsys` GPU kernel timeline for A, B, C (strictly separate from Stage 4!)
#   stage6_ncu_profile : Preflight NCU permission probe -> verified single-shape Roofline capture
#   stage7_archive     : Final manifest, tar.gz archive, and SHA-256 checksum
#
# Resumability:
#   Every completed stage writes `$RUN_DIR/checkpoints/<stage>.done`.
#   To resume after interruption, re-run with the SAME `RUN_ID=<id>`!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
VERIFIER="$SCRIPT_DIR/e2e_vllm_verify.py"

WORKDIR="${WORKDIR:-$HOME/hypergemm_cloud}"
MODEL="${MODEL:-Qwen/Qwen3-30B-A3B-FP8}"
MODEL_REVISION="${MODEL_REVISION:-}"
TP="${TP:-1}"
RUN_ID="${RUN_ID:-run_$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-$WORKDIR/results}"
RUN_DIR="$OUT_ROOT/$RUN_ID"
STAGES="${STAGES:-stage0_smoke,stage1_quality_ac,stage2_quality_b,stage3_quality_bf16,stage4_serve_bench,stage5_trace_proof,stage6_ncu_profile,stage7_archive}"

SERVE_PORT="${SERVE_PORT:-8123}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-9216}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
SEED="${SEED:-0}"
GREEDY_MAX_TOKENS="${GREEDY_MAX_TOKENS:-128}"
WARMUP_PROMPTS="${WARMUP_PROMPTS:-4}"
SERVE_ROUNDS="${SERVE_ROUNDS:-2}"
SERVE_INPUT_LENS="${SERVE_INPUT_LENS:-1024 4096 8192}"
SERVE_CONCURRENCIES="${SERVE_CONCURRENCIES:-1 16}"
SERVE_OUTPUT_LEN="${SERVE_OUTPUT_LEN:-128}"
SERVE_PROMPTS_C1="${SERVE_PROMPTS_C1:-16}"
SERVE_PROMPTS_C16="${SERVE_PROMPTS_C16:-64}"
SKIP_LM_EVAL="${SKIP_LM_EVAL:-0}"
WIKITEXT_LIMIT="${WIKITEXT_LIMIT:-64}"

# Environment binary paths (overridable for local mock-CLI rehearsal)
VLLM_NATIVE_PY="${VLLM_NATIVE_PY:-$WORKDIR/venv_native/bin/python}"
VLLM_HG_PY="${VLLM_HG_PY:-$WORKDIR/venv_hypergemm/bin/python}"
VLLM_NATIVE_BIN="${VLLM_NATIVE_BIN:-$WORKDIR/venv_native/bin/vllm}"
VLLM_HG_BIN="${VLLM_HG_BIN:-$WORKDIR/venv_hypergemm/bin/vllm}"
LM_EVAL_NATIVE_BIN="${LM_EVAL_NATIVE_BIN:-$WORKDIR/venv_native/bin/lm_eval}"
LM_EVAL_HG_BIN="${LM_EVAL_HG_BIN:-$WORKDIR/venv_hypergemm/bin/lm_eval}"
NSYS_BIN="${NSYS_BIN:-$(command -v nsys || echo nsys)}"

# Fallback to PATH python/vllm if custom paths not created (e.g., single-env mock rehearsal)
[ -x "$VLLM_NATIVE_PY" ] || VLLM_NATIVE_PY="$(command -v python3)"
[ -x "$VLLM_HG_PY" ] || VLLM_HG_PY="$(command -v python3)"

mkdir -p "$RUN_DIR/checkpoints" "$RUN_DIR/quality" "$RUN_DIR/ppl" "$RUN_DIR/serve" "$RUN_DIR/traces" "$RUN_DIR/ncu" "$RUN_DIR/hits" "$RUN_DIR/meta"

stage_enabled() {
  echo ",$STAGES," | grep -q ",$1,"
}

stage_done() {
  [ -f "$RUN_DIR/checkpoints/$1.done" ]
}

mark_done() {
  date -u +"%Y-%m-%dT%H:%M:%SZ" > "$RUN_DIR/checkpoints/$1.done"
  echo ">>> [CHECKPOINT] Completed stage: $1"
}

REV_ARGS=()
if [ -n "$MODEL_REVISION" ]; then
  REV_ARGS=(--revision "$MODEL_REVISION")
fi

# Create fixed shared request manifest for Stages 0-3 (identical across A / B / C)
MANIFEST_FILE="$RUN_DIR/prompts_quality.json"
if [ ! -f "$MANIFEST_FILE" ]; then
  "$VLLM_HG_PY" - "$MANIFEST_FILE" <<'PY'
import json, sys
prompts = [
    "Explain the roofline model for GPU matrix multiplication in three sentences.",
    "Write a concise Python function implementing binary search on a sorted list.",
    "What is the difference between UE8M0 block scaling and FP32 block scaling in FP8 GEMM?",
    "Summarize the role of shared memory swizzling in avoiding Tensor Core bank conflicts.",
]
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump({"prompts": prompts, "max_tokens": 128, "seed": 0}, f, indent=2)
PY
fi

# Helper: find exactly one non-empty lm_eval results JSON inside a UNIQUE directory
find_unique_ppl_json() {
  local dir="$1"
  local found
  found="$(find "$dir" -type f -name 'results_*.json' -size +0c 2>/dev/null | sort | tail -n 1)"
  if [ -z "$found" ] || [ ! -s "$found" ]; then
    echo "ERROR: Expected non-empty lm_eval results_*.json in unique dir $dir, found none!" >&2
    return 1
  fi
  echo "$found"
}

run_lm_eval_group() {
  local grp="$1"
  local bin="$2"
  local backend="$3"
  local rmode="$4"
  local det="$5"
  local stage_name="$6"
  local out_dir="$RUN_DIR/ppl/${grp}"
  local hit_log="$RUN_DIR/hits/${stage_name}_${grp}.jsonl"
  rm -rf "$out_dir" "$hit_log"
  mkdir -p "$out_dir"

  local margs="pretrained=${MODEL},tensor_parallel_size=${TP},max_model_len=4096,gpu_memory_utilization=${GPU_MEM_UTIL},enable_prefix_caching=False,seed=${SEED}"
  if [ -n "$MODEL_REVISION" ]; then
    margs="${margs},revision=${MODEL_REVISION}"
  fi
  if [ "$backend" != "auto" ]; then
    margs="${margs},moe_backend=${backend}"
  fi

  HYPERGEMM_VLLM_REDUCTION_MODE="$rmode" \
  HYPERGEMM_VLLM_DETERMINISTIC="$det" \
  HYPERGEMM_VLLM_RUN_ID="$RUN_ID" \
  HYPERGEMM_VLLM_STAGE="${stage_name}_${grp}" \
  HYPERGEMM_VLLM_HIT_LOG="$hit_log" \
    "$bin" --model vllm \
      --model_args "$margs" \
      --tasks wikitext --limit "$WIKITEXT_LIMIT" \
      --output_path "$out_dir"

  if [ "$backend" = "hypergemm" ]; then
    "$VLLM_HG_PY" "$VERIFIER" verify --label "${stage_name}_${grp}_hits" \
      --hit-log "$hit_log" \
      --expected-reduction-mode "$rmode" \
      --expected-deterministic "$( [ "$det" = "1" ] && echo true || echo false )" \
      --expected-run-id "$RUN_ID" \
      --expected-stage "${stage_name}_${grp}"
  else
    "$VLLM_HG_PY" "$VERIFIER" verify --label "${stage_name}_${grp}_zero_hits" \
      --hit-log "$hit_log" --expect-zero-hits
  fi
}

# Helper: start vllm serve for a group, run specified serve bench items, stop cleanly, verify hits
run_serve_session() {
  local grp="$1"
  local vllm_bin="$2"
  local backend="$3"
  local rmode="$4"
  local det="$5"
  local rnd="$6"
  local ilens_str="$7"
  local concs_str="$8"
  local stage_tag="${9:-stage4_serve_r${rnd}}"

  local hit_log="$RUN_DIR/hits/${stage_tag}_${grp}.jsonl"
  local srv_log="$RUN_DIR/serve/server_${grp}_r${rnd}.log"
  rm -f "$hit_log"

  local srv_pid=""
  cleanup_srv() {
    if [ -n "${srv_pid:-}" ] && kill -0 "$srv_pid" 2>/dev/null; then
      kill "$srv_pid" 2>/dev/null || true
      wait "$srv_pid" 2>/dev/null || true
    fi
  }
  trap cleanup_srv RETURN

  local backend_args=()
  if [ "$backend" != "auto" ]; then
    backend_args=(--moe-backend "$backend")
  fi

  HYPERGEMM_VLLM_REDUCTION_MODE="$rmode" \
  HYPERGEMM_VLLM_DETERMINISTIC="$det" \
  HYPERGEMM_VLLM_RUN_ID="$RUN_ID" \
  HYPERGEMM_VLLM_STAGE="${stage_tag}_${grp}" \
  HYPERGEMM_VLLM_HIT_LOG="$hit_log" \
    "$vllm_bin" serve "$MODEL" \
      "${REV_ARGS[@]}" \
      --tensor-parallel-size "$TP" \
      --max-model-len "$MAX_MODEL_LEN" \
      --gpu-memory-utilization "$GPU_MEM_UTIL" \
      --max-num-seqs "$MAX_NUM_SEQS" \
      --no-enable-prefix-caching \
      --seed "$SEED" \
      "${backend_args[@]}" \
      --port "$SERVE_PORT" >"$srv_log" 2>&1 &
  srv_pid=$!

  local ready=0
  for _ in $(seq 1 240); do
    if ! kill -0 "$srv_pid" 2>/dev/null; then
      echo "ERROR: vllm serve ($grp r=$rnd) exited prematurely; see $srv_log" >&2
      return 1
    fi
    if curl -sf "http://127.0.0.1:${SERVE_PORT}/health" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  if [ "$ready" != "1" ]; then
    echo "ERROR: vllm serve ($grp r=$rnd) timed out waiting for /health" >&2
    return 1
  fi

  # Extract actual MoE backend line from server startup log for auditability
  grep -iE "moe|fp8|deep_gemm|triton|hypergemm|backend" "$srv_log" | head -n 40 \
    > "$RUN_DIR/meta/server_backend_lines_${grp}_r${rnd}.txt" || true

  # Warmup before timed serving sweeps
  "$vllm_bin" bench serve \
    --backend vllm \
    --base-url "http://127.0.0.1:${SERVE_PORT}" \
    --model "$MODEL" \
    --dataset-name random \
    --random-input-len 256 \
    --random-output-len 32 \
    --ignore-eos \
    --seed "$SEED" \
    --max-concurrency 2 \
    --num-prompts "$WARMUP_PROMPTS" >/dev/null

  for conc in $concs_str; do
    local np="$SERVE_PROMPTS_C1"
    if [ "$conc" -gt 1 ]; then
      np="$SERVE_PROMPTS_C16"
    fi
    for ilen in $ilens_str; do
      local fname="serve_${grp}_in${ilen}_c${conc}_r${rnd}.json"
      local fpath="$RUN_DIR/serve/$fname"
      rm -f "$fpath"
      echo "--- [${stage_tag}] grp=$grp in=$ilen out=$SERVE_OUTPUT_LEN conc=$conc prompts=$np round=$rnd ---"
      "$vllm_bin" bench serve \
        --backend vllm \
        --base-url "http://127.0.0.1:${SERVE_PORT}" \
        --model "$MODEL" \
        --dataset-name random \
        --random-input-len "$ilen" \
        --random-output-len "$SERVE_OUTPUT_LEN" \
        --ignore-eos \
        --seed "$SEED" \
        --max-concurrency "$conc" \
        --num-prompts "$np" \
        --save-result \
        --result-dir "$RUN_DIR/serve" \
        --result-filename "$fname"

      "$VLLM_HG_PY" "$VERIFIER" verify --label "${stage_tag}_${grp}_in${ilen}_c${conc}" \
        --serve-json "$fpath" \
        --expected-num-prompts "$np" \
        --max-failed-requests 0
    done
  done

  cleanup_srv
  trap - RETURN

  if [ "$backend" = "hypergemm" ]; then
    "$VLLM_HG_PY" "$VERIFIER" verify --label "${stage_tag}_${grp}_hits" \
      --hit-log "$hit_log" \
      --expected-reduction-mode "$rmode" \
      --expected-deterministic "$( [ "$det" = "1" ] && echo true || echo false )" \
      --expected-run-id "$RUN_ID" \
      --expected-stage "${stage_tag}_${grp}"
  else
    "$VLLM_HG_PY" "$VERIFIER" verify --label "${stage_tag}_${grp}_zero_hits" \
      --hit-log "$hit_log" --expect-zero-hits
  fi
}

echo "=================================================================="
echo "HyperGEMM M6.1 Phased Cloud E2E Suite | RUN_ID=$RUN_ID"
echo "  RUN_DIR=$RUN_DIR | MODEL=$MODEL | TP=$TP | STAGES=$STAGES"
echo "=================================================================="

# ==============================================================================
# STAGE 0: Fast Budget Stop-Gate (Native A vs Default C: short + 1 long 4096)
# ==============================================================================
if stage_enabled "stage0_smoke" && ! stage_done "stage0_smoke"; then
  echo ""
  echo "=== STAGE 0: Budget Stop-Gate (Group A Native Auto vs Group C HyperGEMM fp32_det) ==="
  SMOKE_PROMPTS="$RUN_DIR/prompts_smoke.json"
  "$VLLM_HG_PY" - "$SMOKE_PROMPTS" <<'PY'
import json, sys
json.dump({"prompts": ["Explain the roofline model for GPU matrix multiplication in two sentences."]}, open(sys.argv[1], "w"))
PY
  rm -f "$RUN_DIR/hits/stage0_A.jsonl" "$RUN_DIR/hits/stage0_C.jsonl"

  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage0_A.jsonl" \
    "$VLLM_NATIVE_PY" "$VERIFIER" run-greedy --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend auto --prompts-file "$SMOKE_PROMPTS" --max-tokens 32 --max-model-len "$MAX_MODEL_LEN" \
      --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/smoke_greedy_A.json" --meta-out "$RUN_DIR/meta/smoke_meta_A.json"

  HYPERGEMM_VLLM_REDUCTION_MODE=fp32_det HYPERGEMM_VLLM_DETERMINISTIC=1 \
  HYPERGEMM_VLLM_RUN_ID="$RUN_ID" HYPERGEMM_VLLM_STAGE="stage0_C" \
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage0_C.jsonl" \
    "$VLLM_HG_PY" "$VERIFIER" run-greedy --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend hypergemm --prompts-file "$SMOKE_PROMPTS" --max-tokens 32 --max-model-len "$MAX_MODEL_LEN" \
      --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/smoke_greedy_C.json" --meta-out "$RUN_DIR/meta/smoke_meta_C.json"

  "$VLLM_HG_PY" "$VERIFIER" verify --label stage0_A_zero_hits \
    --hit-log "$RUN_DIR/hits/stage0_A.jsonl" --expect-zero-hits
  "$VLLM_HG_PY" "$VERIFIER" verify --label stage0_C_hits \
    --hit-log "$RUN_DIR/hits/stage0_C.jsonl" \
    --expected-reduction-mode fp32_det --expected-deterministic true \
    --expected-run-id "$RUN_ID" --expected-stage "stage0_C"

  # 1 long-input (4096) single-concurrency timing sanity check on A and C
  OLD_C1="$SERVE_PROMPTS_C1"
  SERVE_PROMPTS_C1="${SMOKE_SERVE_PROMPTS:-2}"
  run_serve_session "A_native_auto" "$VLLM_NATIVE_BIN" "auto" "auto" "1" "0" "4096" "1" "stage0_smoke"
  run_serve_session "C_hypergemm_fp32_det" "$VLLM_HG_BIN" "hypergemm" "fp32_det" "1" "0" "4096" "1" "stage0_smoke"
  SERVE_PROMPTS_C1="$OLD_C1"
  mark_done "stage0_smoke"
fi

# ==============================================================================
# STAGE 1: Quality Gate — Group A (Native Auto) & Group C (HyperGEMM fp32_det)
# ==============================================================================
if stage_enabled "stage1_quality_ac" && ! stage_done "stage1_quality_ac"; then
  echo ""
  echo "=== STAGE 1: Quality Gate (Group A Native Auto vs Group C HyperGEMM fp32_det) ==="
  rm -f "$RUN_DIR/hits/stage1_A_greedy.jsonl" "$RUN_DIR/hits/stage1_A_tf.jsonl" \
        "$RUN_DIR/hits/stage1_C_greedy.jsonl" "$RUN_DIR/hits/stage1_C_tf.jsonl"

  # Group A (native unpatched vLLM)
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage1_A_greedy.jsonl" \
    "$VLLM_NATIVE_PY" "$VERIFIER" run-greedy --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend auto --prompts-file "$MANIFEST_FILE" --max-tokens "$GREEDY_MAX_TOKENS" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/greedy_A_native_auto.json" --meta-out "$RUN_DIR/meta/quality_meta_A_native_auto.json"
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage1_A_tf.jsonl" \
    "$VLLM_NATIVE_PY" "$VERIFIER" run-teacher-forcing --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend auto --ref-greedy "$RUN_DIR/quality/greedy_A_native_auto.json" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/tf_A_native_auto.json"

  # Group C (forced HyperGEMM fp32_det)
  HYPERGEMM_VLLM_REDUCTION_MODE=fp32_det HYPERGEMM_VLLM_DETERMINISTIC=1 \
  HYPERGEMM_VLLM_RUN_ID="$RUN_ID" HYPERGEMM_VLLM_STAGE="stage1_C_greedy" \
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage1_C_greedy.jsonl" \
    "$VLLM_HG_PY" "$VERIFIER" run-greedy --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend hypergemm --prompts-file "$MANIFEST_FILE" --max-tokens "$GREEDY_MAX_TOKENS" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/greedy_C_fp32_det.json" --meta-out "$RUN_DIR/meta/quality_meta_C_fp32_det.json"
  HYPERGEMM_VLLM_REDUCTION_MODE=fp32_det HYPERGEMM_VLLM_DETERMINISTIC=1 \
  HYPERGEMM_VLLM_RUN_ID="$RUN_ID" HYPERGEMM_VLLM_STAGE="stage1_C_tf" \
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage1_C_tf.jsonl" \
    "$VLLM_HG_PY" "$VERIFIER" run-teacher-forcing --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend hypergemm --ref-greedy "$RUN_DIR/quality/greedy_A_native_auto.json" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/tf_C_fp32_det_vs_A.json"

  PPL_FLAGS_AC=()
  if [ "$SKIP_LM_EVAL" != "1" ]; then
    run_lm_eval_group "A_native_auto" "$LM_EVAL_NATIVE_BIN" "auto" "auto" "1" "stage1_ppl"
    run_lm_eval_group "C_fp32_det" "$LM_EVAL_HG_BIN" "hypergemm" "fp32_det" "1" "stage1_ppl"
    WT_A="$(find_unique_ppl_json "$RUN_DIR/ppl/A_native_auto")"
    WT_C="$(find_unique_ppl_json "$RUN_DIR/ppl/C_fp32_det")"
    PPL_FLAGS_AC=(--ref-ppl "$WT_A" --cand-ppl "$WT_C" --require-ppl)
  fi

  # Verify per-stage hit logs separately (never merge across stages!)
  "$VLLM_HG_PY" "$VERIFIER" verify --label stage1_A_zero_hits_greedy --hit-log "$RUN_DIR/hits/stage1_A_greedy.jsonl" --expect-zero-hits
  "$VLLM_HG_PY" "$VERIFIER" verify --label stage1_A_zero_hits_tf --hit-log "$RUN_DIR/hits/stage1_A_tf.jsonl" --expect-zero-hits
  "$VLLM_HG_PY" "$VERIFIER" verify --label stage1_C_hits_greedy \
    --hit-log "$RUN_DIR/hits/stage1_C_greedy.jsonl" --expected-reduction-mode fp32_det --expected-deterministic true \
    --expected-run-id "$RUN_ID" --expected-stage "stage1_C_greedy"
  "$VLLM_HG_PY" "$VERIFIER" verify --label stage1_C_vs_A_parity \
    --prompts-file "$MANIFEST_FILE" \
    --ref-greedy "$RUN_DIR/quality/greedy_A_native_auto.json" \
    --cand-greedy "$RUN_DIR/quality/greedy_C_fp32_det.json" \
    --ref-tf "$RUN_DIR/quality/tf_A_native_auto.json" \
    --cand-tf "$RUN_DIR/quality/tf_C_fp32_det_vs_A.json" \
    --hit-log "$RUN_DIR/hits/stage1_C_tf.jsonl" \
    --expected-reduction-mode fp32_det --expected-deterministic true \
    --expected-run-id "$RUN_ID" --expected-stage "stage1_C_tf" \
    "${PPL_FLAGS_AC[@]}" \
    --out "$RUN_DIR/quality/parity_C_vs_A.json"
  mark_done "stage1_quality_ac"
fi

# ==============================================================================
# STAGE 2: Quality Gate — Group B (Forced Triton) & C vs B Exact Parity
# ==============================================================================
if stage_enabled "stage2_quality_b" && ! stage_done "stage2_quality_b"; then
  echo ""
  echo "=== STAGE 2: Quality Gate (Group B Forced Triton & Group C vs B Parity) ==="
  rm -f "$RUN_DIR/hits/stage2_B_greedy.jsonl" "$RUN_DIR/hits/stage2_B_tf.jsonl" "$RUN_DIR/hits/stage2_C_tf_vs_B.jsonl"

  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage2_B_greedy.jsonl" \
    "$VLLM_HG_PY" "$VERIFIER" run-greedy --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend triton --prompts-file "$MANIFEST_FILE" --max-tokens "$GREEDY_MAX_TOKENS" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/greedy_B_triton.json" --meta-out "$RUN_DIR/meta/quality_meta_B_triton.json"
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage2_B_tf.jsonl" \
    "$VLLM_HG_PY" "$VERIFIER" run-teacher-forcing --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend triton --ref-greedy "$RUN_DIR/quality/greedy_B_triton.json" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/tf_B_triton.json"
  HYPERGEMM_VLLM_REDUCTION_MODE=fp32_det HYPERGEMM_VLLM_DETERMINISTIC=1 \
  HYPERGEMM_VLLM_RUN_ID="$RUN_ID" HYPERGEMM_VLLM_STAGE="stage2_C_tf_vs_B" \
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage2_C_tf_vs_B.jsonl" \
    "$VLLM_HG_PY" "$VERIFIER" run-teacher-forcing --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend hypergemm --ref-greedy "$RUN_DIR/quality/greedy_B_triton.json" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/tf_C_fp32_det_vs_B.json"

  PPL_FLAGS_BC=()
  if [ "$SKIP_LM_EVAL" != "1" ]; then
    run_lm_eval_group "B_triton" "$LM_EVAL_HG_BIN" "triton" "auto" "1" "stage2_ppl"
    WT_B="$(find_unique_ppl_json "$RUN_DIR/ppl/B_triton")"
    WT_C="$(find_unique_ppl_json "$RUN_DIR/ppl/C_fp32_det")"
    PPL_FLAGS_BC=(--ref-ppl "$WT_B" --cand-ppl "$WT_C" --require-ppl)
  fi

  "$VLLM_HG_PY" "$VERIFIER" verify --label stage2_B_zero_hits_greedy --hit-log "$RUN_DIR/hits/stage2_B_greedy.jsonl" --expect-zero-hits
  "$VLLM_HG_PY" "$VERIFIER" verify --label stage2_B_zero_hits_tf --hit-log "$RUN_DIR/hits/stage2_B_tf.jsonl" --expect-zero-hits
  "$VLLM_HG_PY" "$VERIFIER" verify --label stage2_C_vs_B_parity \
    --prompts-file "$MANIFEST_FILE" \
    --ref-greedy "$RUN_DIR/quality/greedy_B_triton.json" \
    --cand-greedy "$RUN_DIR/quality/greedy_C_fp32_det.json" \
    --ref-tf "$RUN_DIR/quality/tf_B_triton.json" \
    --cand-tf "$RUN_DIR/quality/tf_C_fp32_det_vs_B.json" \
    --hit-log "$RUN_DIR/hits/stage2_C_tf_vs_B.jsonl" \
    --expected-reduction-mode fp32_det --expected-deterministic true \
    --expected-run-id "$RUN_ID" --expected-stage "stage2_C_tf_vs_B" \
    "${PPL_FLAGS_BC[@]}" \
    --out "$RUN_DIR/quality/parity_C_vs_B.json"
  mark_done "stage2_quality_b"
fi

# ==============================================================================
# STAGE 3: Optional Mode Quality Gate — HyperGEMM bf16_atomic (Isolated)
# ==============================================================================
if stage_enabled "stage3_quality_bf16" && ! stage_done "stage3_quality_bf16"; then
  echo ""
  echo "=== STAGE 3: Separate Optional Mode Quality Gate (HyperGEMM bf16_atomic) ==="
  rm -f "$RUN_DIR/hits/stage3_bf16_greedy.jsonl" "$RUN_DIR/hits/stage3_bf16_tf.jsonl"

  HYPERGEMM_VLLM_REDUCTION_MODE=bf16_atomic HYPERGEMM_VLLM_DETERMINISTIC=0 \
  HYPERGEMM_VLLM_RUN_ID="$RUN_ID" HYPERGEMM_VLLM_STAGE="stage3_bf16_greedy" \
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage3_bf16_greedy.jsonl" \
    "$VLLM_HG_PY" "$VERIFIER" run-greedy --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend hypergemm --prompts-file "$MANIFEST_FILE" --max-tokens "$GREEDY_MAX_TOKENS" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/greedy_C_bf16_atomic.json" --meta-out "$RUN_DIR/meta/quality_meta_C_bf16_atomic.json"

  REF_G="$RUN_DIR/quality/greedy_B_triton.json"
  REF_TF="$RUN_DIR/quality/tf_B_triton.json"
  REF_PPL_DIR="$RUN_DIR/ppl/B_triton"
  if [ ! -f "$REF_G" ]; then
    REF_G="$RUN_DIR/quality/greedy_A_native_auto.json"
    REF_TF="$RUN_DIR/quality/tf_A_native_auto.json"
    REF_PPL_DIR="$RUN_DIR/ppl/A_native_auto"
  fi

  HYPERGEMM_VLLM_REDUCTION_MODE=bf16_atomic HYPERGEMM_VLLM_DETERMINISTIC=0 \
  HYPERGEMM_VLLM_RUN_ID="$RUN_ID" HYPERGEMM_VLLM_STAGE="stage3_bf16_tf" \
  HYPERGEMM_VLLM_HIT_LOG="$RUN_DIR/hits/stage3_bf16_tf.jsonl" \
    "$VLLM_HG_PY" "$VERIFIER" run-teacher-forcing --model "$MODEL" "${REV_ARGS[@]}" --tp "$TP" \
      --backend hypergemm --ref-greedy "$REF_G" \
      --max-model-len "$MAX_MODEL_LEN" --gpu-mem-util "$GPU_MEM_UTIL" --seed "$SEED" \
      --out "$RUN_DIR/quality/tf_C_bf16_atomic.json"

  PPL_FLAGS_BF16=()
  if [ "$SKIP_LM_EVAL" != "1" ]; then
    run_lm_eval_group "C_bf16_atomic" "$LM_EVAL_HG_BIN" "hypergemm" "bf16_atomic" "0" "stage3_ppl"
    WT_REF="$(find_unique_ppl_json "$REF_PPL_DIR")"
    WT_BF16="$(find_unique_ppl_json "$RUN_DIR/ppl/C_bf16_atomic")"
    PPL_FLAGS_BF16=(--ref-ppl "$WT_REF" --cand-ppl "$WT_BF16" --require-ppl)
  fi

  "$VLLM_HG_PY" "$VERIFIER" verify --label stage3_bf16_hits_greedy \
    --hit-log "$RUN_DIR/hits/stage3_bf16_greedy.jsonl" --expected-reduction-mode bf16_atomic --expected-deterministic false \
    --expected-run-id "$RUN_ID" --expected-stage "stage3_bf16_greedy"
  "$VLLM_HG_PY" "$VERIFIER" verify --label stage3_bf16_parity \
    --prompts-file "$MANIFEST_FILE" \
    --ref-greedy "$REF_G" \
    --cand-greedy "$RUN_DIR/quality/greedy_C_bf16_atomic.json" \
    --ref-tf "$REF_TF" \
    --cand-tf "$RUN_DIR/quality/tf_C_bf16_atomic.json" \
    --hit-log "$RUN_DIR/hits/stage3_bf16_tf.jsonl" \
    --expected-reduction-mode bf16_atomic --expected-deterministic false \
    --expected-run-id "$RUN_ID" --expected-stage "stage3_bf16_tf" \
    "${PPL_FLAGS_BF16[@]}" \
    --out "$RUN_DIR/quality/parity_C_bf16_atomic.json"
  mark_done "stage3_quality_bf16"
fi

# ==============================================================================
# STAGE 4: Interleaved Multi-Round Online Serving Benchmark (A, C, B)
# ==============================================================================
if stage_enabled "stage4_serve_bench" && ! stage_done "stage4_serve_bench"; then
  echo ""
  echo "=== STAGE 4: Interleaved Online Serving Benchmark (A_native_auto, C_hypergemm_fp32_det, B_triton) ==="
  SUM_INPUTS=()
  for rnd in $(seq 1 "$SERVE_ROUNDS"); do
    if [ $((rnd % 2)) -eq 1 ]; then
      ORDER=("A_native_auto" "C_hypergemm_fp32_det" "B_triton")
    else
      ORDER=("B_triton" "C_hypergemm_fp32_det" "A_native_auto")
    fi
    for grp in "${ORDER[@]}"; do
      if ! stage_done "stage4_${grp}_r${rnd}"; then
        if [ "$grp" = "A_native_auto" ]; then
          run_serve_session "$grp" "$VLLM_NATIVE_BIN" "auto" "auto" "1" "$rnd" "$SERVE_INPUT_LENS" "$SERVE_CONCURRENCIES" "stage4_r${rnd}"
        elif [ "$grp" = "C_hypergemm_fp32_det" ]; then
          run_serve_session "$grp" "$VLLM_HG_BIN" "hypergemm" "fp32_det" "1" "$rnd" "$SERVE_INPUT_LENS" "$SERVE_CONCURRENCIES" "stage4_r${rnd}"
        else
          run_serve_session "$grp" "$VLLM_HG_BIN" "triton" "auto" "1" "$rnd" "$SERVE_INPUT_LENS" "$SERVE_CONCURRENCIES" "stage4_r${rnd}"
        fi
        mark_done "stage4_${grp}_r${rnd}"
      fi
      for conc in $SERVE_CONCURRENCIES; do
        for ilen in $SERVE_INPUT_LENS; do
          SUM_INPUTS+=("${grp}:${ilen}:${conc}:${rnd}:$RUN_DIR/serve/serve_${grp}_in${ilen}_c${conc}_r${rnd}.json")
        done
      done
    done
  done

  "$VLLM_HG_PY" "$VERIFIER" summarize-serve \
    --inputs "${SUM_INPUTS[@]}" \
    --expected-num-prompts "$SERVE_PROMPTS_C1" \
    --max-failed-requests 0 \
    --out "$RUN_DIR/serve/serve_summary.json"
  mark_done "stage4_serve_bench"
fi

# ==============================================================================
# STAGE 5: Separate GPU Kernel Timeline Proof (nsys, strictly separate from timing!)
# ==============================================================================
if stage_enabled "stage5_trace_proof" && ! stage_done "stage5_trace_proof"; then
  echo ""
  echo "=== STAGE 5: Separate GPU Kernel Timeline Proof (nsys on Qwen3-30B-A3B Layer A / B / C) ==="
  if command -v "$NSYS_BIN" >/dev/null 2>&1; then
    for cfg in "A_auto:$VLLM_NATIVE_PY:A_auto" "B_triton:$VLLM_HG_PY:B_triton" "C_hypergemm:$VLLM_HG_PY:C_hypergemm"; do
      IFS=: read -r tag pybin grp <<< "$cfg"
      rep="$RUN_DIR/traces/nsys_qwen3_${tag}"
      "$NSYS_BIN" profile --capture-range=cudaProfilerApi --capture-range-end=stop \
        --trace=cuda --force-overwrite=true -o "$rep" \
        "$pybin" "$SCRIPT_DIR/verify_local_vllm.py" --shape qwen3_30b --group "$grp" --profile-request \
        --out-json "$RUN_DIR/traces/trace_meta_${tag}.json"
      "$NSYS_BIN" stats --report cuda_gpu_kern_sum --format csv "${rep}.nsys-rep" \
        > "$RUN_DIR/traces/nsys_qwen3_${tag}_kernels.csv"
    done
    "$VLLM_HG_PY" "$SCRIPT_DIR/verify_ncu_export.py" \
      --csv "$RUN_DIR/traces/nsys_qwen3_C_hypergemm_kernels.csv" \
      --require-pattern "fc1_.*swiglu_quant_kernel" \
      --require-pattern "fc2_grouped_finalize_kernel" \
      --out "$RUN_DIR/traces/trace_verify_C.json"
  else
    echo "WARN: nsys not available; skipping GPU kernel timeline proof (marked UNVERIFIED)." >&2
    echo '{"status":"MISSING_NSYS"}' > "$RUN_DIR/traces/trace_status.json"
  fi
  mark_done "stage5_trace_proof"
fi

# ==============================================================================
# STAGE 6: Verified Single-Shape NCU Roofline Profiling (Graceful on Permission Block)
# ==============================================================================
if stage_enabled "stage6_ncu_profile" && ! stage_done "stage6_ncu_profile"; then
  echo ""
  echo "=== STAGE 6: Nsight Compute Single-Shape Roofline Profiling ==="
  set +e
  bash "$SCRIPT_DIR/profile_ncu.sh" --run-targets "$RUN_DIR/ncu" "$VLLM_HG_PY"
  NCU_RC=$?
  set -e
  if [ "$NCU_RC" -eq 0 ]; then
    echo '{"status":"VERIFIED"}' > "$RUN_DIR/ncu/stage6_status.json"
  elif [ "$NCU_RC" -eq 3 ] || [ "$NCU_RC" -eq 4 ]; then
    echo "WARN: NCU counters unavailable on this host (rc=$NCU_RC); preserving all Stages 0-5 results." >&2
    echo "{\"status\":\"UNAVAILABLE_ON_HOST\",\"rc\":$NCU_RC}" > "$RUN_DIR/ncu/stage6_status.json"
  else
    echo "ERROR: NCU profiling failed unexpectedly (rc=$NCU_RC)" >&2
    exit "$NCU_RC"
  fi
  mark_done "stage6_ncu_profile"
fi

# ==============================================================================
# STAGE 7: Archive All Results with SHA-256 Checksum
# ==============================================================================
if stage_enabled "stage7_archive" && ! stage_done "stage7_archive"; then
  echo ""
  echo "=== STAGE 7: Archive All Results ==="
  ARCHIVE_PATH="$OUT_ROOT/hypergemm-cloud-${RUN_ID}.tar.gz"
  tar -czf "$ARCHIVE_PATH" -C "$OUT_ROOT" "$RUN_ID"
  sha256sum "$ARCHIVE_PATH" > "${ARCHIVE_PATH}.sha256"
  ls -lh "$ARCHIVE_PATH"
  cat "${ARCHIVE_PATH}.sha256"
  mark_done "stage7_archive"
fi

echo ""
echo "ALL REQUESTED M6.1 CLOUD STAGES COMPLETED CLEANLY -> $RUN_DIR"
