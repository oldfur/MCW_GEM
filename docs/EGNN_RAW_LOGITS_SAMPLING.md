# EGNN raw-geometry/raw-logit 1,024-attempt sampling

The lattice model returns physical lengths and angles. LF_wrap sampling now
normalizes these values before calling the shared `phi()` path, which restores
physical units for either backbone exactly as in training. The cell filter,
output CIF lattice, and `c_L` still use the original physical values. This
repairs the double-unnormalization that could turn a filtered valid lattice
into a singular internal matrix. The singular-solve pseudoinverse from commit
`92ac017` remains a last-resort safeguard for any singular cell that survives
the existing filter (including its unchecked final clamping fallback).

Historical EquiformerV2 samples were produced before this shared sampling
correction. Their model conditioning may differ from the corrected EGNN run;
do not claim an exact backbone-only comparison against those stored samples
without a matched EquiformerV2 resampling run. No training or resampling is
performed by this code change.

This reproduces the historical `raw_geometry_raw_logits` component setting with
the new EGNN backbone. `--geometry-correction False` disables the post-generation
geometry interventions, while `--atom-decode-mode raw_argmax` uses the atom
logits without constrained composition search or the all-H rescue. The one
Langevin corrector step remains part of the original reverse diffusion sampler;
it is not a post-generation geometry correction.

The commands below pin `checkpoint_epoch259.pt`, the highest saved checkpoint
reported by the server on 2026-12-03. The launcher loads its **EMA** state
strictly and rejects a mismatched backbone or incomplete checkpoint. Omit
`--checkpoint` to choose the highest readable checkpoint at launch time instead.
The conditional lattice `p(L|n)` checkpoint at epoch
220 is the one recorded in the historical component-ablation run configuration.
The path is verified by the launcher before starting either worker.

Total requested attempts: `32 rounds × 32 samples = 1,024`. The existing
`sample_multi_gpu.py` splits this into 16 rounds on physical GPU 4 and 16 on
physical GPU 7, giving 512 attempts per worker. Worker seeds are 2026 and 2042.
The output directory must be new; the launcher refuses to reuse one. Ensure
the training process has released GPUs 4 and 7 before starting sampling.

## Dry run on the server

After syncing the new code to `/home/mcw/mcw/MCW_GEM`, inspect the selected
checkpoint and complete worker command without starting inference:

```bash
cd /data1/mcw/mcw/MCW_GEM
conda run --no-capture-output -n mpgem python -u \
  /home/mcw/mcw/MCW_GEM/scripts/sample_egnn_raw_logits_1024.py \
  --checkpoint-dir /data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap \
  --checkpoint /data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap/checkpoint_epoch259.pt \
  --lattice-checkpoint /home/mcw/data1/mcw/MCW_GEM/outputs/lattice_cond_n/diffusion_L/generative_model_ema_epoch220.npy \
  --output-dir /data1/mcw/mcw/MCW_GEM/outputs/sample_egnn_epoch259_raw_logits_1024 \
  --work-dir /data1/mcw/mcw/MCW_GEM \
  --datadir /home/mcw/mcw/MCW_GEM/mp20 \
  --dataset-folder-path /home/mcw/mcw/MCW_GEM/mp20/raw \
  --dry-run
```

## Run in the background

```bash
set -euo pipefail
cd /data1/mcw/mcw/MCW_GEM
OUT=/data1/mcw/mcw/MCW_GEM/outputs/sample_egnn_epoch259_raw_logits_1024
LOG=/data1/mcw/mcw/MCW_GEM/outputs/sample_egnn_epoch259_raw_logits_1024.log
test ! -e "$OUT"
test -s /data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap/checkpoint_epoch259.pt
test -s /home/mcw/data1/mcw/MCW_GEM/outputs/lattice_cond_n/diffusion_L/generative_model_ema_epoch220.npy
touch "$LOG"
nohup env PYTHONUNBUFFERED=1 WANDB_MODE=disabled \
  conda run --no-capture-output -n mpgem python -u \
  /home/mcw/mcw/MCW_GEM/scripts/sample_egnn_raw_logits_1024.py \
  --checkpoint-dir /data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap \
  --checkpoint /data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap/checkpoint_epoch259.pt \
  --lattice-checkpoint /home/mcw/data1/mcw/MCW_GEM/outputs/lattice_cond_n/diffusion_L/generative_model_ema_epoch220.npy \
  --output-dir "$OUT" \
  --work-dir /data1/mcw/mcw/MCW_GEM \
  --datadir /home/mcw/mcw/MCW_GEM/mp20 \
  --dataset-folder-path /home/mcw/mcw/MCW_GEM/mp20/raw \
  >> "$LOG" 2>&1 < /dev/null &
echo "Sampling PID: $!"
tail -n 50 -f "$LOG"
```

The launcher prints the exact selected coordinate checkpoint before sampling.
After completion, inspect `multi_gpu_manifest.json`, `multi_gpu_summary.json`,
`metrics.json`, and `worker_00/metrics.json`, `worker_01/metrics.json` under the
new output directory. The launcher requires `num_requested=num_generated=512`
and raw/no-correction mode in each worker metrics file. The number of finalized
CIFs can be lower if individual structures cannot be written or parsed; report
that count separately from generation attempts. This run does not rerun MACE.

The development environment cannot authenticate to the GPU server. The dry run
and launch above must be executed from a server session after code sync.

## Recovery after the first failed run

The first 1,024-attempt run exited before generating any CIFs. Both workers
encountered singular sampled lattices in the EGNN Cartesian-to-fractional
coordinate conversion. This is the first worker exception; the outer
`CalledProcessError` only relayed the worker exits. The EGNN adapter now uses
the original exact solve for ordinary cells and a pseudoinverse only for a
singular cell. It logs the affected batch index once per worker. It does not
change the lattice, apply geometry correction, or turn an invalid lattice into
a valid sample. Existing lattice rejection and retry behavior is unchanged.

After syncing the corrected sampling code, run one 32-attempt round per GPU with
`--smoke` and a **new** output directory, for example
`sample_egnn_epoch259_raw_logits_smoke_v2`. If both workers complete and their
metrics each show 32 generated attempts, rerun the launcher without `--smoke`
using another **new** directory such as
`sample_egnn_epoch259_raw_logits_1024_v2`. Keep all other arguments from the
command above; the pinned checkpoint and sampling mode stay identical. The
smoke test checks the interface but cannot guarantee that no other invalid
lattice will be encountered in 1,024 attempts.
