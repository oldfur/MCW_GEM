#!/usr/bin/env bash
# Sample Raw, SMACT, and SMACT + Soft-ZBL from the verified EGNN epoch 259.
# Each arm has 10,240 attempts in total, sharded across two GPUs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SCRIPT="$ROOT/scripts/$(basename "${BASH_SOURCE[0]}")"
PY=/home/mcw/miniconda3/envs/mpgem/bin/python
CKPT=/data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap/checkpoint_epoch259.pt
LATTICE=/data1/mcw/mcw/MCW_GEM/outputs/lattice_cond_n/diffusion_L/generative_model_ema_epoch220.npy
GPUS=4,5
SEED=42
OUT=/data1/mcw/mcw/MCW_GEM/outputs/egnn_three_stage_10k_$(date +%Y%m%d_%H%M%S)
FOREGROUND=0
DRY_RUN=0

usage() {
  echo "Usage: bash scripts/run_egnn_three_stage_10k.sh [--gpus 4,5] [--seed 42] [--output-dir PATH] [--dry-run] [--foreground]"
}
die() { echo "ERROR: $*" >&2; exit 2; }

while (($#)); do
  case "$1" in
    --gpus|--seed|--output-dir)
      (($# >= 2)) || die "Missing value for $1"
      case "$1" in
        --gpus) GPUS=$2 ;;
        --seed) SEED=$2 ;;
        --output-dir) OUT=$2 ;;
      esac
      shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --foreground) FOREGROUND=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown argument: $1" ;;
  esac
done

[[ "$GPUS" =~ ^[0-9]+,[0-9]+$ ]] || die '--gpus must contain exactly two GPU IDs, e.g. 4,5'
IFS=, read -r GPU_A GPU_B <<< "$GPUS"
[[ "$GPU_A" != "$GPU_B" ]] || die 'GPU IDs must differ'
[[ "$SEED" =~ ^[0-9]+$ ]] || die '--seed must be a nonnegative integer'
[[ "$OUT" = /* ]] || OUT="$(pwd -P)/$OUT"

if (( ! DRY_RUN )); then
  for file in "$PY" "$CKPT" "$LATTICE" \
      "$ROOT/scripts/sample_multi_gpu.py" "$ROOT/main_LF_sample.py" \
      "$ROOT/configs/lattice_train_cond_n.yaml" "$ROOT/mp20/raw/all.csv"; do
    [[ -f "$file" ]] || die "Required file missing: $file"
  done
fi

if (( ! FOREGROUND && ! DRY_RUN )); then
  [[ ! -e "$OUT" ]] || die "Output directory exists: $OUT"
  mkdir -p "$OUT"
  nohup bash "$SCRIPT" --foreground --gpus "$GPUS" --seed "$SEED" \
      --output-dir "$OUT" > "$OUT/launcher.log" 2>&1 < /dev/null &
  echo "Started PID=$!; output=$OUT"
  echo "Progress: tail -f '$OUT/launcher.log'"
  exit 0
fi

export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled
cd "$ROOT"
for arm in A_raw B_smact D_smact_softzbl; do
  case "$arm" in
    A_raw)           correction=False; mode=default;                decode=raw_argmax ;;
    B_smact)         correction=False; mode=default;                decode=constrained_search ;;
    D_smact_softzbl) correction=True;  mode=interleaved_zbl_softZ; decode=constrained_search ;;
  esac
  variant_dir="$OUT/$arm"
  if (( ! DRY_RUN )); then
    [[ ! -e "$variant_dir" ]] || die "Refusing to overwrite: $variant_dir"
  fi
  command=(
    "$PY" -u "$ROOT/scripts/sample_multi_gpu.py"
    --gpus "$GPUS" --num-rounds 320 --sample-seed "$SEED"
    --save-dir "$variant_dir" --main-script "$ROOT/main_LF_sample.py" --
    --device cuda --dp True --num_workers 0 --no_wandb
    --model DGAP --backbone egnn --nf 256 --n_layers 9 --inv_sublayers 1
    --atom_type_pred 1 --include_charges False
    --lambda_l 1.0 --lambda_a 1.0 --lambda_type 0.1
    --n_corrector_steps 1 --lambda_sym 0.0
    --compute_novelty 0 --compute_novelty_epoch 0 --visualize True
    --sample_batch_size 32 --diffusion_steps 1000
    --probabilistic_model diffusion_LF_wrap --sde_type ve
    --coord-noise-metric fractional --coord-score-parameterization sigma_score_f
    --sampling-length-scale none
    --datadir "$ROOT/mp20" --dataset_folder_path "$ROOT/mp20/raw"
    --LatticeGenModel diffusion_L --pretrained_Lattice_model "$LATTICE"
    --condition-lattice-on-n True --pretrained_model "$CKPT"
    --sampling-config-path "$ROOT/configs/lattice_train_cond_n.yaml"
    --component-config-name "$arm"
    --geometry-correction "$correction" --geometry-correction-mode "$mode"
    --interleaved-zbl-steps 10 --interleaved-zbl-step-size 1e-3
    --interleaved-zbl-r-cut 0.8 --interleaved-zbl-force-clip 100.0
    --interleaved-zbl-max-step 0.02
    --atom-decode-mode "$decode"
    --diagnose-geometry-before-correction True --debug-atom-types True
  )
  if (( DRY_RUN )); then
    printf '%s: ' "$arm"
    printf '%q ' "${command[@]}"
    printf '\n'
    continue
  fi
  echo "$(date '+%F %T') starting $arm: 10240 attempts, 5120 per GPU ($GPUS)"
  "${command[@]}" > "$OUT/$arm.log" 2>&1
  "$PY" - "$variant_dir/metrics.json" <<'PY'
import json, sys
with open(sys.argv[1]) as handle:
    metrics = json.load(handle)
for key in ("num_requested", "num_generated"):
    if metrics.get(key) != 10240:
        raise SystemExit(f"{sys.argv[1]}: {key}={metrics.get(key)}, expected 10240")
print(f"verified: generated={metrics['num_generated']} finalized_cifs={metrics.get('num_finalized_cifs')}")
PY
  echo "$(date '+%F %T') finished $arm; log=$OUT/$arm.log"
done
if (( DRY_RUN )); then
  echo 'Dry run complete; no sampling started.'
else
  echo "All three arms finished: $OUT"
fi
