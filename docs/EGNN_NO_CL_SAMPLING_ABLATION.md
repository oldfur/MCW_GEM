# EGNN sampling ablation without the reverse-score 1/c_L factor

This is a sampling-only ablation using the existing epoch-259 EGNN EMA
checkpoint. The original run uses `--sampling-length-scale cell` (the default),
where `c_L=(V/N)^(1/3)` and the model's sigma-scaled score is divided by
`sigma(t)*c_L` in the reverse predictor and corrector. The ablation uses
`--sampling-length-scale none`, replacing only the sampling denominator
`c_L` by 1. This also changes the corrector's adaptive Langevin step because
its gradient norm is computed from the resulting score.

The checkpoint, training target, training loss's `(V/N)^(2/3)` weight,
conditional lattice sampling, `phi()` lattice conditioning, atom decoding,
geometry correction setting, noise schedule, and score parameterization are
unchanged. Therefore this is **not** a model trained without every appearance
of `c_L`; such a study would require a separate training run.

Use `scripts/sample_egnn_raw_logits_1024.py` with the same arguments as the
corrected epoch-259 raw-logit run, plus `--sampling-length-scale none` and a
new output directory. The launcher supports `--smoke` for one 32-attempt round
per GPU and records the selected scale mode in each worker's `run_config.json`
and `metrics.json`. A full run uses 16 rounds on GPU 4 and 16 on GPU 7, with
32 attempts per round and base seed 2026 (worker seeds 2026 and 2042).

Compare attempt-denominator metrics, not only written CIF counts. The existing
epoch-259 corrected-lattice raw-logit run with `c_L` is the paired reference;
the new output must be kept separate. No sampling is launched by this change.
