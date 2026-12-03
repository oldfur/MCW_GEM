# LF_wrap EGNN backbone ablation preparation

## Historical basis and scope

- `README.md` (server layout and the 2026-05-21 successful training CLI, lines 239–249) records source `/home/mcw/mcw/MCW_GEM`, MP-20 `/home/mcw/mcw/MCW_GEM/mp20`, and the **working/output** directory `/home/mcw/data1/mcw/MCW_GEM`. The old run used `CUDA_VISIBLE_DEVICES=3,4,5,6`, `DataParallel`, batch 128, AdamW at `1e-4`, LF_wrap/VE with 1000 diffusion steps, `atom_type_pred=1`, `lambda_type=0.1`, and 1000 epochs.
- `outputs/sample_LF_condL_epoch220_10240_interleaved_zbl_softZ/run_config.json` records the existing Equiformer coordinate checkpoint at `/home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_mp20_emptygraph_atomtypefix_20260521/diffusion_LF_wrap/generative_model_ema_epoch100.npy`. This is historical provenance, **not** an EGNN resume checkpoint.
- The original `main_LF_train.py` uses `DataParallel`, not DDP. `utils.save_model` writes relative to the working directory. Its `--resume` branch requests filenames different from its actual save names. The new DDP entry point has its own consistent checkpoint format and resume path.
- Git history retains the early EGNN trunk in `egnn/egnn_new.py` (for example `c7685f9`) and the later LF_wrap/Equiformer implementation (`581e6f7`). The ablation uses those EGNN message and coordinate update blocks with a periodic lattice adapter. The LF_wrap loss, sigma-scaled wrapped-score target, final-window atom-type loss, and sampler (including `c_L`) are untouched.
- The coordinate network receives observed lattice lengths and angles in both variants. The separately pretrained lattice generator in the historical CLI was used by periodic evaluation/sampling; it is not loaded by this training-only DDP entry point.

The adapter uses the same 128-dimensional time and lattice feature modules as LF_wrap Equiformer, and a 12 Å / 12-neighbor periodic envelope. It retains the nearest periodic image of each distinct atom pair. Equiformer and EGNN still differ in their edge construction and readout details; outcome differences after training cannot be attributed to backbone capacity alone without that caveat.

## Local checks (2026-12-03, `mpgem`)

The local machine exposes one RTX 3060 Laptop GPU (6 GiB), **not** server GPUs 4 and 7. `ssh mcw0` failed public-key authentication and `ssh mcw1` closed the connection. Thus no remote two-GPU NCCL smoke or server memory test was run.

- Model construction and LF_wrap forward/backward succeeded for both backbones on one actual MP-20 crystal (6 atoms).
- EGNN score output and atom logits were finite; a unit fractional shift of one atom left outputs exactly unchanged, and input-coordinate gradients were finite for an anisotropic, nonorthogonal cell.
- Two-process CPU/Gloo DDP completed a one-step LF_wrap loss/optimizer smoke; maximum cross-rank parameter difference was `0.000e+00`. A separate two-step tiny run wrote `checkpoint_epoch0.pt`, and resume loaded it and wrote `checkpoint_epoch1.pt`. These are local smoke artifacts under `/home/mcw/MCW_GEM/outputs/egnn_backbone_smoke_v2/`, not formal training.
- `python -m py_compile` and `git diff --check` passed.

| Backbone | Parameters | Peak allocated MiB | Warm step median (s) | Network forward median (s) |
|---|---:|---:|---:|---:|
| EGNN | 5,572,203 | 276.7 | 0.0349 | 0.0118 |
| EquiformerV2 | 34,274,317 | 1,910.4 | 0.2129 | 0.0757 |

Cost probe: local RTX 3060, batch 1, the same 6-atom MP-20 crystal, 4 optimizer steps (first as warmup), 3 network-only forward calls; medians of the remaining measurements. This does **not** estimate memory or throughput for global batch 128 on server GPUs. The network forward is a latency probe, not generation sampling. Reproduce with `scripts/benchmark_backbones.py` and the same LF_wrap/MP-20 CLI options.

The required server-side NCCL smoke remains pending. After this commit is available on the server, run the following **before** the full command to test the intended 64-per-rank batch and both physical GPUs. `--smoke-steps 1` stops after one optimizer step and saves no checkpoint:

```bash
cd /home/mcw/data1/mcw/MCW_GEM
CUDA_VISIBLE_DEVICES=4,7 OMP_NUM_THREADS=1 conda run --no-capture-output -n mpgem \
  torchrun --standalone --nproc_per_node=2 \
  /home/mcw/mcw/MCW_GEM/scripts/train_backbone_ddp.py \
  --device cuda --backbone egnn --smoke-steps 1 \
  --exp_name train_LF_wrap_egnn_backbone_20261203_smoke \
  --probabilistic_model diffusion_LF_wrap --model DGAP \
  --datadir /home/mcw/mcw/MCW_GEM/mp20 \
  --dataset_folder_path /home/mcw/mcw/MCW_GEM/mp20/raw \
  --atom_type_pred 1 --include_charges False \
  --coord-noise-metric fractional --coord-score-parameterization sigma_score_f \
  --sde_type ve --diffusion_steps 1000 --batch_size 64 --num_workers 0 \
  --nf 256 --n_layers 9 --inv_sublayers 1 --lr 1e-4 \
  --lambda_l 1 --lambda_a 1 --lambda_type 0.1 --no_wandb
```

## Server pretraining command (prepared; **do not auto-run**)

The paths below are taken from the historical README/run config and the new script's `Path.cwd()/outputs/...` save rule. They could not be verified live on the remote host. Before running, the `test` commands must pass and the new commit must be present in the server source checkout.

```bash
set -euo pipefail
test -d /home/mcw/data1/mcw/MCW_GEM
test -d /home/mcw/mcw/MCW_GEM/mp20/raw
test -f /home/mcw/mcw/MCW_GEM/scripts/train_backbone_ddp.py
cd /home/mcw/data1/mcw/MCW_GEM
mkdir -p outputs/train_LF_wrap_egnn_backbone_20261203
touch /home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203.log
nohup env CUDA_VISIBLE_DEVICES=4,7 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled \
  conda run --no-capture-output -n mpgem \
  torchrun --standalone --nproc_per_node=2 \
  /home/mcw/mcw/MCW_GEM/scripts/train_backbone_ddp.py \
  --device cuda --backbone egnn \
  --exp_name train_LF_wrap_egnn_backbone_20261203 \
  --probabilistic_model diffusion_LF_wrap --model DGAP \
  --datadir /home/mcw/mcw/MCW_GEM/mp20 \
  --dataset_folder_path /home/mcw/mcw/MCW_GEM/mp20/raw \
  --num_train 27138 --num_val 9046 --num_test -1 \
  --atom_type_pred 1 --include_charges False \
  --coord-noise-metric fractional --coord-score-parameterization sigma_score_f \
  --sde_type ve --diffusion_steps 1000 \
  --lr 1e-4 --n_epochs 1000 --batch_size 64 --num_workers 0 \
  --nf 256 --n_layers 9 --inv_sublayers 1 \
  --lambda_l 1 --lambda_a 1 --lambda_type 0.1 \
  --ema_decay 0.9999 --clip_grad True --checkpoint-every 10 \
  --n_report_steps 16 --no_wandb \
  >> /home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203.log 2>&1 < /dev/null &
echo "Training PID: $!"
tail -n 50 -f /home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203.log
```

`nohup` keeps training running after the terminal disconnects; `PYTHONUNBUFFERED=1` and `--no-capture-output` make progress visible promptly with `tail -f`. Pressing Ctrl-C in `tail` only stops log viewing. `WANDB_MODE=disabled` and `--no_wandb` prevent wandb network activity; this DDP entry point does not initialize wandb. `CUDA_VISIBLE_DEVICES=4,7` maps physical GPUs 4/7 to DDP local ranks 0/1. Per-rank batch 64 gives effective global batch 128, matching the historical DataParallel command. The MP-20 split uses its original seeded index permutation. DDP shuffles the two rank shards each epoch with a shared deterministic seed. EMA and optimizer states are saved on rank 0 every 10 epochs; all ranks synchronously participate in gradient reduction. No validation sampling or MACE runs in this entry point.

The updated entry point prints `epoch=<E> train_loss=<mean> train_x_error=<mean> steps=<global optimizer steps> elapsed_s=<seconds>` after reducing the batch means across both ranks. An already running Python process retains the code it loaded at startup; it will continue to print only step loss until restarted from a checkpoint. Its existing step lines can still be aggregated by epoch without interrupting training.

To plot the exact epoch means from the resumed run without touching the model or checkpoints, run this CPU command whenever needed:

```bash
conda run --no-capture-output -n mpgem python /home/mcw/mcw/MCW_GEM/scripts/plot_egnn_loss.py \
  --log /data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203_resume.log \
  --output-prefix /data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/loss_trend \
  --window 10 --recent 50
```

The script writes PNG and PDF figures for the full run and, once available, the latest 50 epochs. It reads only `train_loss=` epoch summaries; the earlier interleaved step-only log cannot supply exact epoch means. The curve measures training convergence, not validation performance.

Derived checkpoint directory (created by the command): `/home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap/`. It is separate from the Equiformer directory above. The actual checkpoint filename is printed when saved, in the form `checkpoint_epoch<E>.pt`. Log path is `/home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203.log`.

## Resume command

After a checkpoint exists, this full command selects the newest actual file in the independent EGNN directory:

```bash
set -euo pipefail
cd /home/mcw/data1/mcw/MCW_GEM
EGNN_CKPT=$(ls -t /home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap/checkpoint_epoch*.pt | head -1)
test -f "$EGNN_CKPT"
touch /home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203.log
nohup env CUDA_VISIBLE_DEVICES=4,7 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 WANDB_MODE=disabled \
  conda run --no-capture-output -n mpgem \
  torchrun --standalone --nproc_per_node=2 \
  /home/mcw/mcw/MCW_GEM/scripts/train_backbone_ddp.py \
  --device cuda --backbone egnn \
  --exp_name train_LF_wrap_egnn_backbone_20261203 \
  --probabilistic_model diffusion_LF_wrap --model DGAP \
  --datadir /home/mcw/mcw/MCW_GEM/mp20 \
  --dataset_folder_path /home/mcw/mcw/MCW_GEM/mp20/raw \
  --num_train 27138 --num_val 9046 --num_test -1 \
  --atom_type_pred 1 --include_charges False \
  --coord-noise-metric fractional --coord-score-parameterization sigma_score_f \
  --sde_type ve --diffusion_steps 1000 \
  --lr 1e-4 --n_epochs 1000 --batch_size 64 --num_workers 0 \
  --nf 256 --n_layers 9 --inv_sublayers 1 \
  --lambda_l 1 --lambda_a 1 --lambda_type 0.1 \
  --ema_decay 0.9999 --clip_grad True --checkpoint-every 10 \
  --n_report_steps 16 --no_wandb --resume "$EGNN_CKPT" \
  >> /home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203.log 2>&1 < /dev/null &
echo "Training PID: $!"
tail -n 50 -f /home/mcw/data1/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203.log
```

The loader checks the saved backbone and global batch, restores model, EMA, optimizer, adaptive gradient clipping queue, and advances to the next epoch. Randomized diffusion noise and distributed sampler order are deterministic from seed, rank, and epoch. Do not use the old Equiformer `.npy` checkpoint for this new architecture.
