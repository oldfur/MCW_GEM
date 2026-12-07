"""Sample the fixed-lattice EquiformerV2 raw+logits no-c_L ablation.

The coordinate checkpoint and lattice checkpoint are supplied explicitly so
this launcher cannot silently switch the historical model or conditioning.
The only sampling change from the corrected 1024-attempt run is
--sampling-length-scale none.
"""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

import torch

from sample_egnn_raw_logits_1024 import verify_conditional_lattice_checkpoint
from sample_multi_gpu import parse_gpu_list


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--lattice-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--datadir', type=Path, required=True)
    parser.add_argument('--dataset-folder-path', type=Path, required=True)
    parser.add_argument('--sample-seed', type=int, default=2026)
    parser.add_argument('--gpus', type=parse_gpu_list, default=parse_gpu_list('4,7'),
                        help='Two physical GPU IDs, e.g. 0,2 (default: 4,7)')
    parser.add_argument('--smoke', action='store_true',
                        help='One 32-attempt round per GPU')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if len(args.gpus) != 2 or len(set(args.gpus)) != 2:
        parser.error('--gpus requires two distinct GPU IDs')

    source_dir = Path(__file__).resolve().parents[1]
    multi_script = source_dir / 'scripts' / 'sample_multi_gpu.py'
    main_script = source_dir / 'main_LF_sample.py'
    for path in (args.checkpoint, args.lattice_checkpoint, args.work_dir,
                 args.datadir, args.dataset_folder_path, multi_script, main_script):
        if not path.exists():
            parser.error(f'Required path does not exist: {path}')
    if not (args.dataset_folder_path / 'all.csv').is_file():
        parser.error('MP-20 all.csv is required for the historical evaluator')
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        parser.error(f'Refusing to reuse existing output directory: {output_dir}')

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if not (isinstance(checkpoint, dict) and any(
            key.startswith('dynamics.') and torch.is_tensor(value)
            for key, value in checkpoint.items())):
        parser.error(f'Expected legacy EquiformerV2 coordinate state dict: {args.checkpoint}')
    verify_conditional_lattice_checkpoint(args.lattice_checkpoint)

    rounds = 2 if args.smoke else 32
    per_worker = rounds // 2 * 32
    command = [
        sys.executable, '-u', str(multi_script),
        '--gpus', ','.join(args.gpus), '--num-rounds', str(rounds),
        '--sample-seed', str(args.sample_seed),
        '--save-dir', str(output_dir),
        '--main-script', str(main_script), '--',
        '--device', 'cuda', '--dp', 'True', '--num_workers', '0', '--no_wandb',
        '--model', 'DGAP', '--backbone', 'equiformerv2',
        '--nf', '256', '--n_layers', '9', '--inv_sublayers', '1',
        '--atom_type_pred', '1', '--include_charges', 'False',
        '--lambda_l', '1.0', '--lambda_a', '1.0', '--lambda_type', '0.1',
        '--n_corrector_steps', '1', '--lambda_sym', '0.0',
        '--compute_novelty', '0', '--compute_novelty_epoch', '0',
        '--visualize', 'True', '--sample_batch_size', '32',
        '--diffusion_steps', '1000', '--probabilistic_model', 'diffusion_LF_wrap',
        '--sde_type', 've', '--coord-noise-metric', 'fractional',
        '--coord-score-parameterization', 'sigma_score_f',
        '--sampling-length-scale', 'none',
        '--datadir', str(args.datadir.resolve()),
        '--dataset_folder_path', str(args.dataset_folder_path.resolve()),
        '--LatticeGenModel', 'diffusion_L',
        '--pretrained_Lattice_model', str(args.lattice_checkpoint.resolve()),
        '--condition-lattice-on-n', 'True',
        '--pretrained_model', str(args.checkpoint.resolve()),
        '--component-config-name', 'raw_geometry_raw_logits',
        '--geometry-correction', 'False', '--atom-decode-mode', 'raw_argmax',
        '--diagnose-geometry-before-correction', 'True', '--debug-atom-types', 'True',
    ]
    print(f'EquiformerV2 coordinate checkpoint: {args.checkpoint.resolve()}', flush=True)
    print(f'Conditional lattice checkpoint: {args.lattice_checkpoint.resolve()}', flush=True)
    print(f'Sampling: GPU {args.gpus[0]} = {per_worker}; '
          f'GPU {args.gpus[1]} = {per_worker}', flush=True)
    print(f'Command: {shlex.join(command)}', flush=True)
    if args.dry_run:
        return

    output_dir.mkdir(parents=True, exist_ok=False)
    subprocess.run(command, cwd=args.work_dir.resolve(), check=True)
    for index in (0, 1):
        metrics_path = output_dir / f'worker_{index:02d}' / 'metrics.json'
        metrics = json.loads(metrics_path.read_text())
        if (metrics.get('num_requested') != per_worker
                or metrics.get('num_generated') != per_worker
                or metrics.get('geometry_correction') is not False
                or metrics.get('atom_decode_mode') != 'raw_argmax'
                or (metrics.get('run_config') or {}).get('sampling_length_scale') != 'none'):
            raise RuntimeError(f'Unexpected worker metrics in {metrics_path}: {metrics}')
        print(f'worker_{index:02d}: generated={per_worker}, finalized_cifs='
              f'{metrics.get("num_finalized_cifs")}', flush=True)


if __name__ == '__main__':
    main()
