"""Prepare/run shared-raw EGNN E1/E2 experiments using verified historical inputs.

No formal run is started by importing this module. --dry-run prints commands.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from sample_egnn_raw_logits_1024 import (verify_conditional_lattice_checkpoint,
                                         verify_egnn_checkpoint)
from run_egnn_stage_constraints_1k import batch_plan
from sample_multi_gpu import parse_gpu_list

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
REFERENCE=ROOT/'outputs/egnn_stage_constraints_1k/A_raw/run_config.json'


def verified_inputs():
    if not REFERENCE.is_file():
        raise FileNotFoundError(f'Historical EGNN run configuration missing: {REFERENCE}')
    recorded=json.loads(REFERENCE.read_text())
    ckpt=Path(recorded['checkpoint_path'])
    lattice=Path(recorded['lattice_checkpoint_path'])
    missing=[str(p) for p in (ckpt,lattice) if not p.is_file()]
    if missing:
        raise FileNotFoundError('Historical checkpoints not present locally: '+', '.join(missing))
    verify_egnn_checkpoint(ckpt)
    verify_conditional_lattice_checkpoint(lattice)
    for key,value in (('sampling_length_scale','none'),('random_seed',42),
                      ('atom_decode_mode','raw_argmax')):
        if recorded.get(key)!=value:
            raise ValueError(f'Historical baseline {key}={recorded.get(key)!r}, expected {value!r}')
    return ckpt,lattice


def verify_targets_from_mp20(path):
    """Check declared support against the exact E3 training split before GPU use."""
    import numpy as np
    from pymatgen.core import Composition, Element
    from mp20.mp20 import MP20

    rows=json.loads(path.read_text())['targets']
    dataset=MP20(root=str(ROOT/'mp20'))
    if len(dataset)!=45229:raise ValueError(f'MP-20 size {len(dataset)} != 45229')
    indices=np.arange(len(dataset));np.random.RandomState(1).shuffle(indices)
    support={row['name']:0 for row in rows}
    for index in indices[:27138]:
        data=dataset[int(index)]
        atoms=[int(z) for z in data.atom_types]
        system=set(atoms)
        formula=Composition({Element.from_Z(z).symbol:atoms.count(z) for z in system}).reduced_composition
        for row in rows:
            if row['level']=='system':
                target={Element(s).Z for s in row['elements']}
                match=system==target
            else:
                match=formula==Composition(row['formula']).reduced_composition
            support[row['name']]+=int(match)
    mismatches={row['name']:(support[row['name']],row['mp20_train_support']) for row in rows
                if support[row['name']]!=row['mp20_train_support']}
    if mismatches:raise ValueError(f'E2 target support mismatch: {mismatches}')
    print('Verified MP-20 train target support:',support,flush=True)


def capture_complete(raw_dir,num_samples,seed):
    manifest=raw_dir/'multi_gpu_manifest.json'
    if not manifest.is_file():return False
    data=json.loads(manifest.read_text())
    if int(data.get('sample_seed',-1))!=seed:return False
    recorded=json.loads(REFERENCE.read_text())
    count=0
    for worker in data['workers']:
        expected=int(worker['assigned_rounds'])
        root=raw_dir/f"worker_{worker['worker_index']:02d}"
        config=root/'run_config.json'
        if not config.is_file():return False
        actual=json.loads(config.read_text())
        checks={'checkpoint_path':recorded['checkpoint_path'],
                'lattice_checkpoint_path':recorded['lattice_checkpoint_path'],
                'sampling_length_scale':'none','atom_decode_mode':'raw_argmax',
                'geometry_correction':False}
        if any(actual.get(k)!=v for k,v in checks.items()):return False
        if '--backbone egnn' not in actual.get('command_line',''):return False
        folder=root/'raw_capture'
        files=sorted(folder.glob('round_*.npz'))
        if len(files)!=expected:return False
        import numpy as np
        for file in files:
            with np.load(file) as capture:
                count+=len(capture['frac'])
    return count==num_samples


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=('e1','e2'),required=True)
    p.add_argument('--gpus',type=parse_gpu_list,default=parse_gpu_list('0,1,2,3'))
    p.add_argument('--num-samples',type=int,default=1024)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--targets',type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--raw-dir',type=Path,help='Reuse an existing complete raw capture, e.g. from E1')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--skip-evaluation',action='store_true',help='Decoder smoke test only')
    args=p.parse_args()
    if args.num_samples<1 or len(set(args.gpus))!=len(args.gpus):p.error('positive sample count and distinct GPU IDs required')
    batch,rounds=batch_plan(args.num_samples,len(args.gpus))
    out=(args.output_dir or ROOT/'outputs'/('egnn_probability_decoding_e1' if args.experiment=='e1'
                                           else 'egnn_composition_control_e2')).expanduser().resolve()
    raw=(args.raw_dir.expanduser().resolve() if args.raw_dir else out/'raw_sampling')
    if args.experiment=='e2':
        if args.targets is None:p.error('--targets is required for E2')
        targets=args.targets.expanduser().resolve()
        if not targets.is_file():p.error(f'target file missing: {targets}')
    else:targets=None
    reuse=capture_complete(raw,args.num_samples,args.seed)
    if raw.exists() and not reuse and args.resume:
        p.error(f'Partial raw capture at {raw}; inspect before retrying; no silent overwrite')
    if out.exists() and any(out.iterdir()) and not args.resume and not args.dry_run:
        p.error(f'Output exists: {out}; use --resume after inspection')
    if not (ROOT/'mp20/raw/all.csv').is_file() or not (ROOT/'mp20/processed/mp20.pt').is_file():
        p.error('MP-20 raw/all.csv or processed/mp20.pt missing')
    if targets:
        try:verify_targets_from_mp20(targets)
        except (OSError,ValueError,KeyError) as exc:p.error(str(exc))
    if not reuse:
        try:ckpt,lattice=verified_inputs()
        except (FileNotFoundError,RuntimeError,ValueError) as exc:p.error(str(exc))
        cmd=[sys.executable,'-u',str(ROOT/'scripts/sample_multi_gpu.py'),
             '--gpus',','.join(args.gpus),'--num-rounds',str(rounds),
             '--sample-seed',str(args.seed),'--save-dir',str(raw),
             '--main-script',str(ROOT/'scripts/capture_egnn_raw_for_decoding.py'),'--',
             '--device','cuda','--dp','True','--num_workers','0','--no_wandb',
             '--model','DGAP','--backbone','egnn','--nf','256','--n_layers','9',
             '--inv_sublayers','1','--atom_type_pred','1','--include_charges','False',
             '--lambda_l','1.0','--lambda_a','1.0','--lambda_type','0.1',
             '--n_corrector_steps','1','--lambda_sym','0.0',
             '--compute_novelty','0','--compute_novelty_epoch','0',
             '--visualize','True','--sample_batch_size',str(batch),
             '--diffusion_steps','1000','--probabilistic_model','diffusion_LF_wrap',
             '--sde_type','ve','--coord-noise-metric','fractional',
             '--coord-score-parameterization','sigma_score_f',
             '--sampling-length-scale','none',
             '--datadir',str(ROOT/'mp20'),'--dataset_folder_path',str(ROOT/'mp20/raw'),
             '--LatticeGenModel','diffusion_L','--pretrained_Lattice_model',str(lattice),
             '--condition-lattice-on-n','True','--pretrained_model',str(ckpt),
             '--sampling-config-path',str(ROOT/'configs/lattice_train_cond_n.yaml'),
             '--component-config-name','E1E2_shared_raw',
             '--geometry-correction','False','--geometry-correction-mode','default',
             '--atom-decode-mode','raw_argmax',
             '--diagnose-geometry-before-correction','False',
             '--debug-atom-types','False']
        print('Capture:',shlex.join(cmd),flush=True)
        if not args.dry_run:subprocess.run(cmd,cwd=ROOT,check=True)
    else:print(f'Reusing verified complete capture: {raw}',flush=True)
    decode=[sys.executable,'-u',str(ROOT/'scripts/egnn_e1e2_decode.py'),
            '--experiment',args.experiment,'--raw-dir',str(raw),
            '--output-dir',str(out/'decoded'),'--num-samples',str(args.num_samples),
            '--seed',str(args.seed),'--topk','4','--max-replace','2','--expanded-topk','4']
    if targets:decode+=['--targets',str(targets)]
    if args.resume:decode+=['--resume']
    if args.skip_evaluation:decode+=['--skip-evaluation']
    print('Decode/evaluate:',shlex.join(decode),flush=True)
    if not args.dry_run:subprocess.run(decode,cwd=ROOT,check=True)


if __name__=='__main__':main()
