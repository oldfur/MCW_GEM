"""Run five EGNN constraint arms with the existing LF_wrap multi-GPU sampler."""

import argparse
import csv
import json
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

import torch

from sample_egnn_raw_logits_1024 import verify_conditional_lattice_checkpoint, verify_egnn_checkpoint
from sample_multi_gpu import parse_gpu_list


ROOT = Path(__file__).resolve().parents[1]
# The successful EGNN sampling run recorded checkpoints under this separate
# data-volume checkout, while this script can be invoked from the home checkout.
HISTORICAL_OUTPUTS = Path('/data1/mcw/mcw/MCW_GEM/outputs')
ARMS = {
    'A_raw': (False, False, False),
    'B_smact': (True, False, False),
    'C_softzbl': (False, True, False),
    'D_smact_softzbl': (True, True, False),
    'E_full_hard': (True, True, True),
}
CONTRASTS = [('B_smact', 'A_raw'), ('C_softzbl', 'A_raw'),
             ('D_smact_softzbl', 'B_smact'), ('E_full_hard', 'D_smact_softzbl')]


def output_roots():
    roots = [ROOT / 'outputs', HISTORICAL_OUTPUTS]
    return list(dict.fromkeys(path.resolve() for path in roots if path.is_dir()))


def discover_checkpoint():
    roots = output_roots()
    candidates = list(dict.fromkeys(
        path.resolve() for root in roots
        for path in root.glob('*/diffusion_LF_wrap/checkpoint_epoch259.pt')
    ))
    verified, rejected = [], []
    for path in candidates:
        try:
            verified.append(verify_egnn_checkpoint(path)[0])
        except (OSError, RuntimeError, ValueError, EOFError) as exc:
            rejected.append(f'{path}: {exc}')
    if len(verified) != 1:
        raise RuntimeError(
            f'Expected one verified EGNN epoch 259 checkpoint; searched {roots}; '
            f'candidates={candidates}; verified={verified}; rejected={rejected}'
        )
    checkpoint = verified[0]
    saved_args = load_json(checkpoint.parent / 'args.json')
    if saved_args:
        expected = {'backbone': 'egnn', 'n_layers': 9, 'nf': 256,
                    'atom_type_pred': 1, 'sde_type': 've'}
        mismatches = {key: (saved_args.get(key), value) for key, value in expected.items()
                      if saved_args.get(key) != value}
        if mismatches:
            raise RuntimeError(f'EGNN checkpoint args do not match sampling configuration: {mismatches}')
    return checkpoint


def discover_lattice_checkpoint():
    roots = output_roots()
    candidates = list(dict.fromkeys(
        path.resolve() for root in roots
        for path in root.glob('*/diffusion_L/generative_model_ema_epoch220.npy')
    ))
    verified, rejected = [], []
    for path in candidates:
        try:
            verify_conditional_lattice_checkpoint(path)
            verified.append(path.resolve())
        except (OSError, RuntimeError, ValueError, EOFError, SystemExit) as exc:
            rejected.append(f'{path}: {exc}')
    if len(verified) != 1:
        raise RuntimeError(
            f'Expected one verified conditional lattice epoch 220 checkpoint; searched {roots}; '
            f'candidates={candidates}; verified={verified}; rejected={rejected}'
        )
    return verified[0]


def batch_plan(num_samples, num_gpus):
    for batch in range(min(32, num_samples), 0, -1):
        if num_samples % batch == 0 and (num_samples // batch) % num_gpus == 0:
            return batch, num_samples // batch
    raise ValueError('Cannot partition samples into equal batches across these GPUs')


def json_lines(paths):
    for path in paths:
        if path.is_file():
            with path.open() as handle:
                for line in handle:
                    if line.strip():
                        yield json.loads(line)


def diagnostics(variant_dir):
    debug_dirs = sorted(variant_dir.glob('worker_*/atom_type_debug'))
    changed_structures = changed_atoms = 0
    for row in json_lines([p / 'atom_type_batches.jsonl' for p in debug_dirs]):
        if row.get('event') != 'atom_type_sample_summary':
            continue
        raw = row.get('raw_decoded_class_ids') or []
        final = row.get('decoded_class_ids') or []
        changed = sum(a != b for a, b in zip(raw, final))
        changed_atoms += changed
        changed_structures += int(changed > 0)
    displacements = []
    moved_atoms = corrected_structures = 0
    for batch in json_lines([p / 'geometry_correction_displacement.jsonl' for p in debug_dirs]):
        for sample in batch.get('samples', []):
            displacements.extend(sample.get('displacements') or [])
            moved_atoms += int(sample.get('num_atoms_moved') or 0)
            corrected_structures += int(sample.get('any_correction') or False)
    return {
        'smact_changed_structures': changed_structures,
        'smact_changed_atoms': changed_atoms,
        'geometry_corrected_structures': corrected_structures,
        'geometry_moved_atoms': moved_atoms,
        'geometry_displacement_mean_angstrom': statistics.mean(displacements) if displacements else None,
        'geometry_displacement_p95_angstrom': sorted(displacements)[math.ceil(.95 * len(displacements)) - 1] if displacements else None,
        'geometry_displacement_max_angstrom': max(displacements) if displacements else None,
    }


def load_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def write_report(output_dir, num_samples, checkpoint, lattice, gpus):
    rows = []
    for name, (smact, soft, hard) in ARMS.items():
        variant_dir = output_dir / name
        metrics = load_json(variant_dir / 'metrics.json') or {}
        offline = load_json(variant_dir / 'offline_metrics' / 'all_metrics_summary.json') or {}
        row = {
            'variant': name, 'smact': smact, 'soft_zbl': soft, 'hard': hard,
            'attempts': num_samples, 'generated': metrics.get('num_generated'),
            'cif_count': metrics.get('num_finalized_cifs'),
            'structural_valid': metrics.get('structural_valid_count'),
            'compositional_valid': metrics.get('composition_valid_count'),
            'total_valid': metrics.get('total_valid_count'),
            'unique_valid': offline.get('unique_count'),
            'novel_unique_valid': offline.get('novel_count'),
            'all_h': metrics.get('all_H_count'),
            'single_element': metrics.get('single_element_count'),
            'close_contact_fail': metrics.get('close_contact_fail_count'),
            'invalid_lattice': metrics.get('invalid_lattice_count'),
            'search_failure': metrics.get('search_failure_count'),
            'cif_parse_failure': offline.get('parse_failure_count'),
            'offline_validity_agrees': (
                offline.get('total_valid_count') == metrics.get('total_valid_count')
                if offline else None
            ),
        }
        if row['offline_validity_agrees'] is False:
            row['unique_valid'] = None
            row['novel_unique_valid'] = None
        row.update(diagnostics(variant_dir))
        for key in ('structural_valid', 'compositional_valid', 'total_valid'):
            row[key + '_rate'] = (row[key] / num_samples) if row[key] is not None else None
        row['uniqueness_rate'] = (
            row['unique_valid'] / row['total_valid']
            if row['unique_valid'] is not None and row['total_valid'] else None
        )
        row['novelty_rate'] = (
            row['novel_unique_valid'] / row['unique_valid']
            if row['novel_unique_valid'] is not None and row['unique_valid'] else None
        )
        rows.append(row)
    csv_path = output_dir / 'ablation_summary.csv'
    with csv_path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_name = {row['variant']: row for row in rows}
    lines = [
        '# EGNN Stage-Decoupled Constraint Ablation', '',
        f'- Attempts per arm: {num_samples}; GPUs: {gpus}; denominator for all validity rates: {num_samples}.',
        f'- EGNN EMA checkpoint: `{checkpoint}`',
        f'- Conditional lattice checkpoint: `{lattice}`',
        '- Sampling config provenance: `configs/lattice_train_cond_n.yaml` (recorded by the sampling CLI; the entrypoint does not load YAML values).',
        '- Sampling uses corrected lattice normalization and `--sampling-length-scale none`.',
        '- SMACT uses existing constrained search after reverse diffusion; Soft-ZBL runs in the last reverse steps.',
        '- E applies the existing hard local repulsion after each Soft-ZBL step; E and D have otherwise identical settings.',
        '- Identical seeds and GPU shards pair initial draws. Global sample ID is `(round_offset × batch_size) + worker-local index` from `multi_gpu_manifest.json`.',
        '- In-loop corrections change later trajectories, so final structures are not a shared raw-sample set.',
        '- Unique denominator: total-valid; Novel denominator: unique-valid. Novelty reference: MP-20 all.csv.',
        '- Unique and Novel are evaluated across all workers with the existing offline CIF evaluator; absent values mean evaluation is pending.',
        '', '## Results', '',
        '| Variant | Struct | Comp | Total | Unique | Novel | All-H | Single element | CIF | SMACT structures/atoms | Geometry moved atoms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in rows:
        show = lambda key: str(row[key]) if row[key] is not None else 'pending'
        lines.append('| ' + ' | '.join([
            row['variant'], show('structural_valid'), show('compositional_valid'),
            show('total_valid'), show('unique_valid'), show('novel_unique_valid'),
            show('all_h'), show('single_element'), show('cif_count'),
            f"{show('smact_changed_structures')}/{show('smact_changed_atoms')}",
            show('geometry_moved_atoms'),
        ]) + ' |')
    lines += ['', '## Contrasts', '']
    for left, right in CONTRASTS:
        a, b = by_name[left], by_name[right]
        changes = []
        for key in ('structural_valid', 'compositional_valid', 'total_valid',
                    'single_element', 'smact_changed_structures', 'geometry_moved_atoms'):
            if a[key] is not None and b[key] is not None:
                changes.append(f'{key}: {a[key] - b[key]:+d}')
        for key in ('uniqueness_rate', 'novelty_rate'):
            if a[key] is not None and b[key] is not None:
                changes.append(f'{key}: {100 * (a[key] - b[key]):+.2f} pp')
        lines.append(f'- {left} − {right}: ' + (', '.join(changes) or 'pending'))
    lines += ['', '## Diagnostic coverage', '',
              'CIF failures = attempts − finalized CIFs. `close_contact_fail`, `invalid_lattice`, '
              '`search_failure`, and CIF parse failures are separate recorded reasons and may overlap. '
              'Geometry displacement is reported in Å from the existing debug trace.', '']
    for row in rows:
        missing = (num_samples - row['cif_count']) if row['cif_count'] is not None else None
        lines.append(f"- {row['variant']}: missing CIF={missing}; close contact={row['close_contact_fail']}; "
                     f"invalid lattice={row['invalid_lattice']}; search failure={row['search_failure']}; "
                     f"parse failure={row['cif_parse_failure']}; offline validity agrees={row['offline_validity_agrees']}; "
                     f"geometry mean/p95/max Å={row['geometry_displacement_mean_angstrom']}/"
                     f"{row['geometry_displacement_p95_angstrom']}/{row['geometry_displacement_max_angstrom']}")
    (output_dir / 'ABLATION_REPORT.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=parse_gpu_list, default=parse_gpu_list('0,1,2,3'))
    parser.add_argument('--num-samples', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/egnn_stage_constraints_1k')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.num_samples <= 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error('Positive --num-samples and distinct GPU IDs are required')
    batch, rounds = batch_plan(args.num_samples, len(args.gpus))
    try:
        checkpoint = discover_checkpoint()
        lattice = discover_lattice_checkpoint()
    except RuntimeError as exc:
        parser.error(str(exc))
    sampling_config = ROOT / 'configs/lattice_train_cond_n.yaml'
    if not sampling_config.is_file():
        parser.error(f'Historical conditional-lattice sampling config missing: {sampling_config}')
    raw = ROOT / 'mp20/raw'
    if not (raw / 'all.csv').is_file():
        parser.error(f'MP-20 reference missing: {raw / "all.csv"}')
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and not (args.resume or args.dry_run):
        parser.error(f'Output exists; use --resume after inspecting it: {output_dir}')

    for name, (smact, soft, hard) in ARMS.items():
        variant_dir = output_dir / name
        mode = ('interleaved_zbl_softz_hard' if hard else
                'interleaved_zbl_softZ' if soft else 'default')
        command = [
            sys.executable, '-u', str(ROOT / 'scripts/sample_multi_gpu.py'),
            '--gpus', ','.join(args.gpus), '--num-rounds', str(rounds),
            '--sample-seed', str(args.seed), '--save-dir', str(variant_dir),
            '--main-script', str(ROOT / 'main_LF_sample.py'), '--',
            '--device', 'cuda', '--dp', 'True', '--num_workers', '0', '--no_wandb',
            '--model', 'DGAP', '--backbone', 'egnn', '--nf', '256',
            '--n_layers', '9', '--inv_sublayers', '1',
            '--atom_type_pred', '1', '--include_charges', 'False',
            '--lambda_l', '1.0', '--lambda_a', '1.0', '--lambda_type', '0.1',
            '--n_corrector_steps', '1', '--lambda_sym', '0.0',
            '--compute_novelty', '0', '--compute_novelty_epoch', '0',
            '--visualize', 'True', '--sample_batch_size', str(batch),
            '--diffusion_steps', '1000', '--probabilistic_model', 'diffusion_LF_wrap',
            '--sde_type', 've', '--coord-noise-metric', 'fractional',
            '--coord-score-parameterization', 'sigma_score_f',
            '--sampling-length-scale', 'none',
            '--datadir', str(ROOT / 'mp20'), '--dataset_folder_path', str(raw),
            '--LatticeGenModel', 'diffusion_L',
            '--pretrained_Lattice_model', str(lattice),
            '--condition-lattice-on-n', 'True', '--pretrained_model', str(checkpoint),
            '--sampling-config-path', str(sampling_config),
            '--component-config-name', name, '--geometry-correction', str(soft or hard),
            '--geometry-correction-mode', mode,
            '--interleaved-zbl-steps', '10',
            '--interleaved-zbl-step-size', '1e-3',
            '--interleaved-zbl-r-cut', '0.8',
            '--interleaved-zbl-force-clip', '100.0',
            '--interleaved-zbl-max-step', '0.02',
            '--atom-decode-mode', 'constrained_search' if smact else 'raw_argmax',
            '--diagnose-geometry-before-correction', 'True',
            '--debug-atom-types', 'True',
        ]
        print(f'{name}: SMACT={smact} Soft-ZBL={soft} Hard={hard}; '
              f'{args.num_samples // len(args.gpus)} attempts/GPU; batch={batch}')
        print(shlex.join(command))
        if args.dry_run:
            continue
        prior = load_json(variant_dir / 'metrics.json')
        if args.resume and prior is not None:
            config = prior.get('run_config') or {}
            if (prior.get('num_requested') == args.num_samples
                    and prior.get('num_generated') == args.num_samples
                    and config.get('checkpoint_path') == str(checkpoint)
                    and config.get('lattice_checkpoint_path') == str(lattice)
                    and config.get('num_samples') == args.num_samples
                    and (load_json(variant_dir / 'multi_gpu_manifest.json') or {}).get('gpus') == args.gpus
                    and (load_json(variant_dir / 'multi_gpu_manifest.json') or {}).get('sample_seed') == args.seed
                    and config.get('geometry_correction_mode', '').lower() == mode.lower()
                    and config.get('atom_decode_mode') == ('constrained_search' if smact else 'raw_argmax')
                    and config.get('sampling_length_scale') == 'none'):
                print(f'{name}: existing complete sampling; skipping')
            else:
                raise RuntimeError(f'{variant_dir} has incompatible/partial metrics; preserve it and choose a new output directory')
        elif variant_dir.exists():
            raise RuntimeError(f'{variant_dir} exists without complete metrics; refusing to overwrite')
        else:
            variant_dir.mkdir(parents=True)
            with (variant_dir / 'sampling.log').open('w') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        write_report(output_dir, args.num_samples, checkpoint, lattice, args.gpus)
        if args.num_samples >= 1024 and not (variant_dir / 'offline_metrics/all_metrics_summary.json').exists():
            eval_dir = variant_dir / 'offline_metrics'
            eval_dir.mkdir(exist_ok=True)
            eval_command = [sys.executable, '-u', str(ROOT / 'scripts/evaluate_all_metrics_from_cifs.py'),
                            '--sample-dir', str(variant_dir), '--mp20-root', str(ROOT / 'mp20'),
                            '--output-dir', str(eval_dir), '--num-workers', '4',
                            '--reference-split', 'all', '--valid-only', 'True',
                            '--compute-novelty', 'True', '--save-un-samples', 'False']
            with (eval_dir / 'evaluation.log').open('w') as log:
                subprocess.run(eval_command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            write_report(output_dir, args.num_samples, checkpoint, lattice, args.gpus)
    if not args.dry_run:
        write_report(output_dir, args.num_samples, checkpoint, lattice, args.gpus)
        print(f'Report: {output_dir / "ABLATION_REPORT.md"}')


if __name__ == '__main__':
    main()
