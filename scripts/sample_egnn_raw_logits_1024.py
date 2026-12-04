"""Run 1,024 EGNN LF_wrap raw-geometry/raw-logit attempts on GPUs 4 and 7.

Each worker gets 16 rounds of 32 attempts.  The existing multi-GPU sampler
handles sharding and aggregation.  This launcher validates the checkpoint,
the conditional lattice model, and the mode before starting either worker.
"""

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

import torch


def verify_egnn_checkpoint(path):
    match = re.fullmatch(r'checkpoint_epoch(\d+)\.pt', path.name)
    if match is None:
        raise ValueError(f'Unexpected EGNN checkpoint filename: {path}')
    epoch = int(match.group(1))
    state = torch.load(path, map_location='cpu', weights_only=True)
    if not (isinstance(state, dict)
            and state.get('epoch') == epoch and state.get('backbone') == 'egnn'
            and state.get('global_batch') == 128
            and isinstance(state.get('ema'), dict)
            and 'dynamics.egnn.embedding.weight' in state['ema']):
        raise ValueError(f'Incomplete or incompatible EGNN checkpoint: {path}')
    return path.resolve(), epoch


def newest_egnn_checkpoint(directory):
    candidates = []
    for path in directory.glob('checkpoint_epoch*.pt'):
        match = re.fullmatch(r'checkpoint_epoch(\d+)\.pt', path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    for epoch, path in sorted(candidates, reverse=True):
        try:
            return verify_egnn_checkpoint(path)
        except (OSError, RuntimeError, ValueError, EOFError) as exc:
            print(f'Skipping unreadable checkpoint {path}: {exc}', file=sys.stderr)
    raise SystemExit(f'No complete EGNN DDP checkpoint in {directory}')


def verify_conditional_lattice_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    for key in ('state_dict', 'model_state_dict'):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    if not isinstance(state, dict) or not any(
            key.endswith('num_atom_embedding.weight') for key in state):
        raise SystemExit(f'Expected conditional p(L|n) lattice checkpoint: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path,
                        help='Pin an exact EGNN checkpoint instead of choosing the latest')
    parser.add_argument('--lattice-checkpoint', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--datadir', type=Path, required=True)
    parser.add_argument('--dataset-folder-path', type=Path, required=True)
    parser.add_argument('--sample-seed', type=int, default=2026)
    parser.add_argument('--sampling-length-scale', choices=('cell', 'none'),
                        default='cell', help='cell: historical 1/c_L; none: sampling-only ablation')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--smoke', action='store_true',
                        help='One 32-attempt round per GPU for interface validation')
    args = parser.parse_args()

    source_dir = Path(__file__).resolve().parents[1]
    multi_script = source_dir / 'scripts' / 'sample_multi_gpu.py'
    main_script = source_dir / 'main_LF_sample.py'
    for path in (args.checkpoint_dir, args.work_dir, args.datadir,
                 args.dataset_folder_path, multi_script, main_script):
        if not path.exists():
            parser.error(f'Required path does not exist: {path}')
    if not args.lattice_checkpoint.is_file():
        parser.error(f'Lattice checkpoint does not exist: {args.lattice_checkpoint}')
    if not (args.dataset_folder_path / 'all.csv').is_file():
        parser.error('MP-20 all.csv is required for the historical evaluator')
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        parser.error(f'Refusing to reuse existing output directory: {output_dir}')

    if args.checkpoint is not None:
        if not args.checkpoint.is_file():
            parser.error(f'Checkpoint does not exist: {args.checkpoint}')
        if args.checkpoint.parent.resolve() != args.checkpoint_dir.resolve():
            parser.error('--checkpoint must be inside --checkpoint-dir')
        checkpoint, epoch = verify_egnn_checkpoint(args.checkpoint)
    else:
        checkpoint, epoch = newest_egnn_checkpoint(args.checkpoint_dir)
    verify_conditional_lattice_checkpoint(args.lattice_checkpoint)
    rounds = 2 if args.smoke else 32
    per_worker = rounds // 2 * 32
    command = [
        sys.executable, '-u', str(multi_script),
        '--gpus', '4,7', '--num-rounds', str(rounds),
        '--sample-seed', str(args.sample_seed),
        '--save-dir', str(output_dir),
        '--main-script', str(main_script),
        '--',
        '--device', 'cuda', '--dp', 'True', '--num_workers', '0',
        '--no_wandb', '--model', 'DGAP',
        '--backbone', 'egnn', '--nf', '256', '--n_layers', '9',
        '--inv_sublayers', '1',
        '--atom_type_pred', '1', '--include_charges', 'False',
        '--lambda_l', '1.0', '--lambda_a', '1.0', '--lambda_type', '0.1',
        '--n_corrector_steps', '1', '--lambda_sym', '0.0',
        '--compute_novelty', '0', '--compute_novelty_epoch', '0',
        '--visualize', 'True', '--sample_batch_size', '32',
        '--diffusion_steps', '1000', '--probabilistic_model', 'diffusion_LF_wrap',
        '--sde_type', 've', '--coord-noise-metric', 'fractional',
        '--coord-score-parameterization', 'sigma_score_f',
        '--sampling-length-scale', args.sampling_length_scale,
        '--datadir', str(args.datadir.resolve()),
        '--dataset_folder_path', str(args.dataset_folder_path.resolve()),
        '--LatticeGenModel', 'diffusion_L',
        '--pretrained_Lattice_model', str(args.lattice_checkpoint.resolve()),
        '--condition-lattice-on-n', 'True',
        '--pretrained_model', str(checkpoint),
        '--component-config-name', 'raw_geometry_raw_logits',
        '--geometry-correction', 'False',
        '--atom-decode-mode', 'raw_argmax',
        '--diagnose-geometry-before-correction', 'True',
        '--debug-atom-types', 'True',
    ]
    print(f'EGNN EMA checkpoint: {checkpoint} (epoch {epoch})', flush=True)
    print(f'Conditional lattice checkpoint: {args.lattice_checkpoint.resolve()}', flush=True)
    print(f'Sampling: GPU 4 = {rounds // 2} x 32 = {per_worker}; '
          f'GPU 7 = {rounds // 2} x 32 = {per_worker}', flush=True)
    print(f'Mode: geometry_correction=False, atom_decode_mode=raw_argmax, '
          f'sampling_length_scale={args.sampling_length_scale}', flush=True)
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
                or (metrics.get('run_config') or {}).get('sampling_length_scale')
                    != args.sampling_length_scale):
            raise RuntimeError(f'Unexpected worker metrics in {metrics_path}: {metrics}')
        print(f'worker_{index:02d}: generated={per_worker}, finalized_cifs='
              f'{metrics.get("num_finalized_cifs")}', flush=True)


if __name__ == '__main__':
    main()
