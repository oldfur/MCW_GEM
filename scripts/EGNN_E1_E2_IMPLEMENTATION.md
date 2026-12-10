# EGNN E1/E2 implementation and local preflight

The implementation uses the existing EGNN epoch 259 sampling configuration recorded in
`outputs/egnn_stage_constraints_1k/A_raw/run_config.json`. The launcher verifies that
checkpoint and the conditional lattice checkpoint before any GPU work. It forces
`--sampling-length-scale none`, raw argmax decoding, and no geometry correction while
capturing one common pool of fractional coordinates, physical cells and final-window
atom-type logits. The capture wrapper only observes the existing sampler; it does not
change diffusion, lattice sampling, or the trained model.

E1 decodes each captured attempt four ways. The three SMACT strategies receive the
same feasible candidate set enumerated using the existing staged top-k, entropy-site,
two-edit and SMACT rules. The search stops at the first level containing a valid
non-all-H candidate, as in the existing search. E2 uses the same captured attempts
for rejection, random quota assignment, and maximum-log-probability quota assignment.
Random and probability policies use the same SMACT-feasible quota vectors. Element
system `allowed` permits any subset; `required` requires every listed element.
Stoichiometry requires an exact integer formula multiple at the sampled atom count.

The six E2 targets in `configs/egnn_e2_targets_mp20_train.json` were counted in the
processed MP-20 training split (seed 1, first 27,138 shuffled entries): Li–O–Ni
exact system 30, Li–F–V exact system 50, LiNiO2 12, LiVF4 13, LiFeF3 12. The
launcher recounts these before sampling. The support count for an `allowed` target
is the exact-system count, a conservative subset of all allowed compositions.

## Local preflight and smoke

- The local ablation CIFs and MP-20 raw/processed files are present.
- No per-atom raw logits were saved in the synchronized ablation tree.
- The EGNN checkpoint recorded at
  `/data1/mcw/mcw/MCW_GEM/outputs/train_LF_wrap_egnn_backbone_20261203/diffusion_LF_wrap/checkpoint_epoch259.pt`
  is absent locally. The recorded lattice checkpoint under
  `/data1/mcw/mcw/MCW_GEM/outputs/lattice_cond_n/diffusion_L/generative_model_ema_epoch220.npy`
  is also absent at that absolute path; a copy exists under this checkout's `outputs`.
- An eight-structure **decoder-only** smoke used existing CIF geometry and explicitly
  synthetic logits under `/tmp/egnn_e1e2_decoder_smoke`. E1 wrote 32 CIFs (4 policies
  × 8 attempts); E2 wrote 50 target CIFs across its 18 target/policy arms. The existing
  validity evaluator processed the E1 Raw smoke CIFs. A separate eight-case check
  reproduced the existing probability-guided SMACT decoder choices. These results
  are software checks, **not** scientific experiment results.
- A real 8–16 attempt GPU sampling smoke remains blocked locally by the missing
  checkpoint and the single 6 GB local GPU. No formal 1K run was started.

## Output and restart rules

Each formal experiment writes a `raw_sampling/` pool (unless `--raw-dir` points to a
complete existing pool) and `decoded/` variants with `decoding_per_sample.csv`,
`summary.csv`, `EXPERIMENT_REPORT.md`, `comparison.pdf/png`, and existing offline
validity/Unique/Novel evaluator outputs. E1 also writes
`chemical_distribution_distances.csv` and `candidate_regime_summary.csv`. Every
variant has the same original-attempt denominator; a target failure or CIF write
failure remains a failed attempt. `--resume` reuses a complete capture and redoes
deterministic decoding/evaluation. A partial capture is rejected for inspection
instead of silently overwriting it.

Use `--skip-evaluation` only for a small sampling/decoder smoke. Formal CLI should
omit it. This implementation does not itself start any GPU task until the CLI is run.
