"""Decode one captured EGNN raw pool for E1 or E2 without model inference."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import jensenshannon
from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from equivariant_diffusion.en_diffusion_LF_wrap import select_candidate_atoms  # noqa: E402
from mp20.crystal import smact_validity  # noqa: E402
from scripts.analyze_egnn_stage_distribution import load_train_structures  # noqa: E402

import torch  # noqa: E402
from pymatgen.core import Composition, Element, Lattice, Structure  # noqa: E402

E1_VARIANTS = ('Raw', 'SMACT-Random', 'SMACT-MinEdit', 'SMACT-Probability')


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def chemical_valid(assignment):
    counts = Counter(map(int, assignment))
    if not counts or any(z<1 or z>104 for z in counts):
        return False
    return bool(smact_validity(list(counts), list(counts.values())))


def candidates_e1(logits_np, topk=4, max_replace=2, expanded_topk=4):
    """Enumerate the same staged top-k/entropy search used by LF_wrap.

    The first level with a non-all-H SMACT-feasible assignment is the common
    candidate pool for all three constrained E1 policies.
    """
    logits = torch.as_tensor(logits_np, dtype=torch.float32).clone()
    logits[:, 0] = -1e9
    n, classes = logits.shape
    raw = tuple(int(x) for x in logits.argmax(-1).tolist())
    if chemical_valid(raw) and set(raw)!={1}:
        return raw, [raw], 0, 1
    k0 = min(max(1,topk),classes)
    k1 = min(max(k0,expanded_topk),classes)
    base_sites = min(6,n)
    expanded_sites = min(max(base_sites*2,8),n)
    levels=list(dict.fromkeys(((k0,base_sites),(k1,base_sites),(k1,expanded_sites))))
    seen=set(); evaluated=0
    mask=torch.ones(n,1,dtype=torch.bool)
    for level,(k,sites) in enumerate(levels):
        choices=logits.topk(k,dim=-1).indices.tolist()
        atoms=select_candidate_atoms(logits,mask,max_atoms=sites)
        feasible=[]
        for edits in range(1,max_replace+1):
            for subset in itertools.combinations(atoms,edits):
                for replacement in itertools.product(*(choices[a] for a in subset)):
                    trial=list(raw)
                    for site,z in zip(subset,replacement):trial[site]=int(z)
                    key=tuple(trial)
                    if key in seen:continue
                    seen.add(key);evaluated+=1
                    if set(key)!={1} and chemical_valid(key):feasible.append(key)
        if feasible:return raw,feasible,level,evaluated
    return raw,[],len(levels),evaluated


def choose_e1(raw, feasible, logits, variant, rng):
    if variant=='Raw' or not feasible:return raw
    if variant=='SMACT-Random':return feasible[int(rng.integers(len(feasible)))]
    if variant=='SMACT-MinEdit':
        return min(feasible,key=lambda a:(sum(x!=y for x,y in zip(a,raw)),a))
    lp=log_softmax(np.array(logits,dtype=float),axis=-1)
    lp[:,0]=-1e9
    return max(feasible,key=lambda a:(float(lp[np.arange(len(a)),a].sum()),tuple(-z for z in a)))


def target_spec(row):
    level=row['level']; name=row['name']
    if not re.fullmatch(r'[A-Za-z0-9_-]+',name):
        raise ValueError(f'Unsafe target name: {name!r}')
    if level=='system':
        symbols=tuple(row['elements'])
        if row['mode'] not in ('allowed','required') or not symbols:
            raise ValueError(f'{name}: system mode must be allowed or required')
        zs=tuple(Element(s).Z for s in symbols)
        if len(set(zs))!=len(zs):raise ValueError(f'{name}: duplicate target element')
        return dict(name=name,level=level,mode=row['mode'],zs=zs,
                    support=int(row['mp20_train_support']))
    if level=='stoichiometry':
        comp=Composition(row['formula']); amounts=comp.get_el_amt_dict()
        if any(float(x)!=int(x) for x in amounts.values()):
            raise ValueError(f'{name}: formula must have integer atom counts')
        counts={Element(s).Z:int(v) for s,v in amounts.items()}
        divisor=math.gcd(*counts.values())
        counts={z:v//divisor for z,v in counts.items()}
        return dict(name=name,level=level,mode='exact',zs=tuple(sorted(counts)),
                    ratio=counts,support=int(row['mp20_train_support']))
    raise ValueError(f'{name}: unknown level {level}')


def target_hit(assignment, spec):
    counts=Counter(assignment);present=set(counts);allowed=set(spec['zs'])
    if spec['level']=='system':
        return present<=allowed and (spec['mode']=='allowed' or present==allowed)
    ratio=spec['ratio'];total=sum(ratio.values());n=len(assignment)
    return n%total==0 and counts==Counter({z:c*(n//total) for z,c in ratio.items()})


def count_vectors(n, spec):
    zs=spec['zs']
    if spec['level']=='stoichiometry':
        total=sum(spec['ratio'].values())
        if n%total:return []
        scale=n//total
        return [tuple(spec['ratio'][z]*scale for z in zs)]
    min_count=1 if spec['mode']=='required' else 0
    if n<min_count*len(zs):return []
    def recurse(left, count):
        if len(count)==len(zs)-1:
            if left>=min_count:yield tuple(count+[left])
        else:
            for value in range(min_count,left-min_count*(len(zs)-len(count)-1)+1):
                yield from recurse(left-value,count+[value])
    return list(recurse(n,[]))


def solve_e2(logits, spec, policy, rng, cache):
    n=len(logits);zs=spec['zs'];feasible=[]
    for counts in count_vectors(n,spec):
        key=(zs,counts)
        if key not in cache:cache[key]=chemical_valid([z for z,c in zip(zs,counts) for _ in range(c)])
        if cache[key]:feasible.append(counts)
    if not feasible:return None,0
    if policy=='Constraint-Random':
        weights=np.array([math.lgamma(n+1)-sum(math.lgamma(c+1) for c in v)
                          for v in feasible],dtype=float)
        weights=np.exp(weights-weights.max());weights/=weights.sum()
        vector=feasible[int(rng.choice(len(feasible),p=weights))]
        assignment=np.array([z for z,c in zip(zs,vector) for _ in range(c)],dtype=int)
        rng.shuffle(assignment)
        return tuple(assignment.tolist()),len(feasible)
    lp=log_softmax(np.asarray(logits,dtype=float),axis=-1)
    best=None;best_score=-float('inf')
    for vector in feasible:
        slots=np.array([z for z,c in zip(zs,vector) for _ in range(c)],dtype=int)
        rows,cols=linear_sum_assignment(-lp[:,slots])
        score=float(lp[rows,slots[cols]].sum())
        if score>best_score:
            chosen=np.empty(n,dtype=int);chosen[rows]=slots[cols]
            best=tuple(chosen.tolist());best_score=score
    return best,len(feasible)


def iter_captured(raw_dir, expected):
    manifest=json.loads((raw_dir/'multi_gpu_manifest.json').read_text())
    seen=set();total=0
    for worker in manifest['workers']:
        directory=Path(worker['worker_save_dir'])/'raw_capture'
        if not directory.is_dir():
            directory=raw_dir/f"worker_{worker['worker_index']:02d}"/'raw_capture'
        nrounds=int(worker['assigned_rounds'])
        files=sorted(directory.glob('round_*.npz'))
        if len(files)!=nrounds:raise ValueError(f'{directory}: {len(files)} captures, expected {nrounds}')
        for round_idx in range(nrounds):
            with np.load(directory/f'round_{round_idx:06d}.npz') as data:
                frac,logits,mask,lengths,angles=(data[k].copy() for k in
                    ('frac','logits','node_mask','lengths','angles'))
            batch=len(frac)
            for i in range(batch):
                gid=(int(worker['round_offset'])+round_idx)*batch+i
                if gid in seen:raise ValueError(f'duplicate global ID {gid}')
                seen.add(gid);total+=1
                valid=mask[i,:,0].astype(bool)
                if not valid.any() or not np.isfinite(logits[i,valid]).all():
                    raise ValueError(f'invalid capture for ID {gid}')
                yield dict(sample_id=gid,frac=frac[i,valid],logits=logits[i,valid],
                           lengths=lengths[i],angles=angles[i],n=int(valid.sum()))
    if seen!=set(range(expected)):
        raise ValueError(f'Captured IDs {len(seen)} do not equal 0..{expected-1}')


def structure_from_assignment(sample, assignment):
    return Structure(Lattice.from_parameters(*map(float,sample['lengths']),
                                             *map(float,sample['angles'])),
                     list(assignment),sample['frac'],coords_are_cartesian=False)


def run_decode(args):
    raw_dir=args.raw_dir.resolve();out=args.output_dir.resolve()
    manifest=json.loads((raw_dir/'multi_gpu_manifest.json').read_text())
    if int(manifest.get('sample_seed',-1))!=args.seed:
        raise SystemExit(f'Raw capture seed {manifest.get("sample_seed")} != requested {args.seed}')
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise SystemExit(f'Output exists; inspect it and use --resume: {out}')
    out.mkdir(parents=True,exist_ok=True)
    specs=[]
    if args.experiment=='e2':
        if not args.targets:raise SystemExit('--targets is required for E2')
        specs=[target_spec(x) for x in json.loads(args.targets.read_text())['targets']]
        if not specs:raise SystemExit('E2 target list is empty')
    variants=(list(E1_VARIANTS) if args.experiment=='e1' else
              [f"{s['name']}/{policy}" for s in specs for policy in
               ('Unconditional-Rejection','Constraint-Random','Constraint-Probability')])
    for name in variants:(out/name/'cifs').mkdir(parents=True,exist_ok=True)
    rows=[];cache={};start=time.perf_counter()
    for sample in iter_captured(raw_dir,args.num_samples):
        gid=sample['sample_id'];n=sample['n'];logits=sample['logits']
        masked=np.asarray(logits).copy().astype(float)
        masked[:,0]=-1e9
        raw=tuple(masked.argmax(axis=-1).tolist())
        if args.experiment=='e1':
            raw,feasible,level,search_count=candidates_e1(logits,
                topk=args.topk,max_replace=args.max_replace,expanded_topk=args.expanded_topk)
            for variant in variants:
                t0=time.perf_counter();rng=np.random.default_rng(args.seed+gid*1009+variants.index(variant))
                chosen=choose_e1(raw,feasible,logits,variant,rng)
                elapsed=time.perf_counter()-t0
                rows.append(dict(sample_id=gid,variant=variant,n=n,raw_comp_valid=chemical_valid(raw),
                                 feasible_candidates=len(feasible),search_level=level,
                                 search_evaluated=search_count,search_success=bool(feasible),
                                 target_hit='',edits=sum(a!=b for a,b in zip(raw,chosen)),
                                 log_probability=float(log_softmax(logits,axis=-1)[np.arange(n),chosen].sum()),
                                 decode_seconds=elapsed,assignment=','.join(map(str,chosen)),
                                 cif_written=False,error=''))
        else:
            for spec in specs:
                for policy in ('Unconditional-Rejection','Constraint-Random','Constraint-Probability'):
                    variant=f"{spec['name']}/{policy}";rng=np.random.default_rng(args.seed+gid*1009+variants.index(variant))
                    t0=time.perf_counter()
                    if policy=='Unconditional-Rejection':
                        chosen=raw if target_hit(raw,spec) else None
                        choices=int(chosen is not None)
                    else:chosen,choices=solve_e2(logits,spec,policy,rng,cache)
                    elapsed=time.perf_counter()-t0
                    hit=chosen is not None and target_hit(chosen,spec)
                    rows.append(dict(sample_id=gid,variant=variant,n=n,raw_comp_valid=chemical_valid(raw),
                                     feasible_candidates=choices,search_level='',search_evaluated='',
                                     search_success=chosen is not None,target_hit=hit,
                                     edits=sum(a!=b for a,b in zip(raw,chosen)) if chosen else '',
                                     log_probability=float(log_softmax(logits,axis=-1)[np.arange(n),chosen].sum()) if chosen else '',
                                     decode_seconds=elapsed,assignment=','.join(map(str,chosen)) if chosen else '',
                                     cif_written=False,error=''))
        for row in rows[-len(variants):]:
            if not row['assignment']:continue
            dest=out/row['variant']/'cifs'/f'sample_{gid:06d}.cif'
            try:
                assignment=tuple(int(x) for x in row['assignment'].split(','))
                structure=structure_from_assignment(sample,assignment)
                if structure.volume<=.1:raise ValueError('cell volume <=0.1 Å³')
                if not dest.exists() or not args.resume:structure.to(filename=str(dest))
                row['cif_written']=True
            except Exception as exc:row['error']=f'{type(exc).__name__}: {exc}'
    fields=list(rows[0]) if rows else []
    write_csv(out/'decoding_per_sample.csv',rows,fields)
    (out/'run_metadata.json').write_text(json.dumps(dict(experiment=args.experiment,
        num_samples=args.num_samples,seed=args.seed,raw_dir=str(raw_dir),targets=str(args.targets) if args.targets else None,
        topk=args.topk,max_replace=args.max_replace,expanded_topk=args.expanded_topk,
        total_decode_seconds=time.perf_counter()-start),indent=2))
    if not args.skip_evaluation:
        for variant in variants:
            d=out/variant
            if not any((d/'cifs').glob('*.cif')):
                offline=d/'offline_metrics';offline.mkdir(parents=True,exist_ok=True)
                (offline/'all_metrics_summary.json').write_text(json.dumps({
                    'composition_valid_count':0,'structural_valid_count':0,
                    'total_valid_count':0,'unique_count':0,'novel_count':0,
                    'reason':'no target CIFs from the shared raw attempt pool'},indent=2))
                write_csv(offline/'all_metrics_per_sample.csv',[],
                          ['filename','comp_valid','struct_valid','valid'])
                continue
            cmd=[sys.executable,str(ROOT/'scripts/evaluate_all_metrics_from_cifs.py'),
                 '--sample-dir',str(d/'cifs'),'--mp20-root',str(ROOT/'mp20'),
                 '--processed-dir',str(ROOT/'mp20/processed'),'--output-dir',str(d/'offline_metrics'),
                 '--num-workers','1','--compute-novelty','True','--save-un-samples','False',
                 '--reference-split','all']
            subprocess.run(cmd,cwd=ROOT,check=True)
    write_report(args,rows,variants,specs)


def write_report(args,rows,variants,specs):
    out=args.output_dir.resolve();summaries=[]
    for variant in variants:
        rr=[r for r in rows if r['variant']==variant]
        summary_path=out/variant/'offline_metrics/all_metrics_summary.json'
        ev=json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        per_sample=out/variant/'offline_metrics/all_metrics_per_sample.csv'
        joint_valid=None
        if per_sample.is_file():
            with per_sample.open(newline='') as handle:
                checked=list(csv.DictReader(handle))
            joint_valid=sum(r['comp_valid'].lower()=='true' and r['struct_valid'].lower()=='true'
                            for r in checked)
        summary=dict(variant=variant,attempts=args.num_samples,
                     target_hits=sum(r['target_hit'] is True and r['cif_written'] is True for r in rr)
                         if args.experiment=='e2' else '',
                     search_success=sum(r['search_success'] is True for r in rr),
                     cif_count=sum(r['cif_written'] is True for r in rr),
                     composition_valid=ev.get('composition_valid_count'),
                     structural_valid=ev.get('structural_valid_count'),
                     target_struct_chem_valid=joint_valid if args.experiment=='e2' else '',
                     total_valid=ev.get('total_valid_count'),
                     unique_valid=ev.get('unique_count'),novel_valid=ev.get('novel_count'),
                     qualified_unique_per_1000=(1000*ev['unique_count']/args.num_samples)
                         if args.experiment=='e2' and 'unique_count' in ev else None,
                     mean_edits=float(np.mean([r['edits'] for r in rr if r['edits']!=''])) if any(r['edits']!='' for r in rr) else None,
                     mean_log_probability=float(np.mean([r['log_probability'] for r in rr if r['log_probability']!='']))
                         if any(r['log_probability']!='' for r in rr) else None,
                     decode_seconds=sum(r['decode_seconds'] for r in rr),
                     single_candidate=sum(r['feasible_candidates']==1 for r in rr),
                     multi_candidate=sum(r['feasible_candidates']>1 for r in rr))
        summary['target_satisfaction_rate'] = (
            summary['target_hits']/args.num_samples if args.experiment=='e2' else '')
        summaries.append(summary)
    write_csv(out/'summary.csv',summaries,list(summaries[0]))
    if args.experiment=='e1':
        write_e1_distribution(args,variants)
        strata=[]
        for variant in variants:
            eval_path=out/variant/'offline_metrics/all_metrics_per_sample.csv'
            evaluated={}
            if eval_path.is_file():
                with eval_path.open(newline='') as handle:
                    for item in csv.DictReader(handle):
                        match=re.search(r'sample_(\d+)\.cif$',item['filename'])
                        if match:evaluated[int(match.group(1))]=item
            for regime,predicate in (('none',lambda k:k==0),('single',lambda k:k==1),
                                     ('multiple',lambda k:k>1)):
                rr=[r for r in rows if r['variant']==variant and predicate(r['feasible_candidates'])]
                ee=[evaluated[r['sample_id']] for r in rr if r['sample_id'] in evaluated]
                strata.append(dict(variant=variant,candidate_regime=regime,attempts=len(rr),
                    cif_count=sum(r['cif_written'] is True for r in rr),
                    composition_valid=sum(x['comp_valid'].lower()=='true' for x in ee) if evaluated else '',
                    total_valid=sum(x['valid'].lower()=='true' for x in ee) if evaluated else '',
                    mean_edits=float(np.mean([r['edits'] for r in rr])) if rr else None))
        write_csv(out/'candidate_regime_summary.csv',strata,list(strata[0]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,3.5),layout='constrained')
    ax.bar(range(len(summaries)),[s['total_valid'] or 0 for s in summaries])
    ax.set_xticks(range(len(summaries)),[s['variant'] for s in summaries],rotation=35,ha='right',fontsize=7)
    ax.set_ylabel('Total-valid CIFs / attempts');ax.set_ylim(0,args.num_samples)
    fig.savefig(out/'comparison.pdf');fig.savefig(out/'comparison.png',dpi=220);plt.close(fig)
    lines=[f"# EGNN {args.experiment.upper()} decoding experiment",'',
           f"Raw pool: `{args.raw_dir}`; attempts: {args.num_samples}; seed: {args.seed}.",
           'All strategies decode the same captured fractional coordinates, cell and final-window logits.',
           'All rates use original generation attempts as denominator; missing CIFs remain failures.',
           'Novelty uses MP-20 raw/all.csv. Log-probability is a mechanism diagnostic, not quality proof.',
           '', '| Variant | Target hits | Search success | CIF | Comp | Struct | Target+Struct+Chem | Total | Unique | Novel | Qualified unique / 1000 | Mean edits |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in summaries:
        fmt=lambda k: str(s[k]) if s[k] is not None else 'pending'
        lines.append('| '+' | '.join(fmt(k) for k in ('variant','target_hits','search_success','cif_count',
            'composition_valid','structural_valid','target_struct_chem_valid','total_valid',
            'unique_valid','novel_valid','qualified_unique_per_1000','mean_edits'))+' |')
    if args.experiment=='e1':
        counts=Counter(r['feasible_candidates'] for r in rows if r['variant']=='SMACT-Probability')
        lines.extend(['','Candidate-set counts (one row per raw attempt): '+repr(dict(sorted(counts.items()))),
                      'Single/multiple-candidate validity and edit outcomes: `candidate_regime_summary.csv`.',
                      'MinEdit uses edit count then a fixed lexicographic tie break; Random is uniform over '
                      'the same first-feasible-level candidate set; Probability maximizes summed model log-probability.'])
    else:
        lines.extend(['','Targets: '+json.dumps(specs,ensure_ascii=False),
                      'System “allowed” means output elements are a subset; “required” means all listed elements occur. '
                      'Stoichiometry is an exact integer-ratio quota at the sampled atom count.',
                      'Random and Probability select from the same SMACT-feasible quota vectors; '
                      'both use the same captured logits and geometry. Rejection writes a CIF only when raw argmax hits the target.',
                      'Target hits count written CIFs satisfying the target; search success counts found assignments '
                      'even if CIF writing fails. The three policies require no additional model forward pass '
                      'after the one shared raw capture. Per-attempt decoding time is in `decoding_per_sample.csv`.',
                      'Qualified unique target yield per 1000 attempts is 1000 × unique-valid target CIFs / attempts; '
                      'read Unique jointly with Total above.'])
    if args.skip_evaluation:lines.append('Full validity/unique/novel evaluation was skipped for smoke testing.')
    (out/'EXPERIMENT_REPORT.md').write_text('\n'.join(lines)+'\n')


def write_e1_distribution(args,variants):
    # Exactly the E3 MP-20 training split; four requested chemical families.
    train,failures,size=load_train_structures(ROOT/'mp20',1,27138)
    if failures or size!=45229:raise RuntimeError('MP-20 train reference provenance mismatch')
    def counters(structures):
        d={k:Counter() for k in ('element_atom','element_structure','element_pair','anonymous_formula','num_elements')}
        for structure in structures:
            zs=[int(z) for z in structure.atomic_numbers];unique=sorted(set(zs))
            d['element_atom'].update(zs);d['element_structure'].update(unique)
            d['num_elements'].update([len(unique)])
            d['element_pair'].update(itertools.combinations(unique,2))
            d['anonymous_formula'].update([structure.composition.anonymized_formula])
        return d
    ref=counters(s for _,s in train);distance=[]
    for variant in variants:
        structures=[]
        for path in sorted((args.output_dir/variant/'cifs').glob('*.cif')):
            try:structures.append(Structure.from_file(path))
            except Exception:pass
        gen=counters(structures)
        for feature in ref:
            cats=set(ref[feature])|set(gen[feature]);a=np.array([ref[feature][c] for c in cats],float)
            b=np.array([gen[feature][c] for c in cats],float)
            if a.sum() and b.sum():
                a/=a.sum();b/=b.sum()
                distance.append(dict(variant=variant,feature=feature,js_bits=float(jensenshannon(a,b,base=2)**2),
                                     total_variation=float(np.abs(a-b).sum()/2),n_reference=len(train),n_generated=len(structures)))
    write_csv(args.output_dir/'chemical_distribution_distances.csv',distance,
              list(distance[0]) if distance else
              ['variant','feature','js_bits','total_variation','n_reference','n_generated'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=('e1','e2'),required=True)
    p.add_argument('--raw-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--targets',type=Path)
    p.add_argument('--num-samples',type=int,default=1024)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--topk',type=int,default=4)
    p.add_argument('--max-replace',type=int,default=2)
    p.add_argument('--expanded-topk',type=int,default=4)
    p.add_argument('--skip-evaluation',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args();run_decode(args)


if __name__=='__main__':main()
