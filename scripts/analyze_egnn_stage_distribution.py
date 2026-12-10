"""CPU-only E3 distribution analysis of existing EGNN 1K CIFs.

The script checks every input before loading MP-20. It never invokes sampling,
training, MACE, or a validity evaluator; valid flags come from the existing
offline all_metrics_per_sample.csv for each arm.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
ARMS = ('A_raw', 'B_smact', 'C_softzbl', 'D_smact_softzbl', 'E_full_hard')
CONTINUOUS = ('num_atoms', 'lattice_a', 'lattice_b', 'lattice_c',
              'lattice_alpha', 'lattice_beta', 'lattice_gamma',
              'volume', 'volume_per_atom', 'mass_density', 'min_pbc_distance')
DISCRETE = ('element_atom', 'element_structure', 'num_elements',
            'reduced_formula', 'anonymous_formula', 'element_pair',
            'single_element', 'all_h', 'spacegroup', 'primitive_multiplicity')
PRIMARY = {'element_atom', 'element_structure', 'num_elements',
           'reduced_formula', 'num_atoms', 'volume_per_atom',
           'mass_density', 'min_pbc_distance'}
CONTRASTS = (('B_smact', 'A_raw'), ('D_smact_softzbl', 'B_smact'),
             ('D_smact_softzbl', 'A_raw'), ('E_full_hard', 'D_smact_softzbl'))


def load_json(path):
    return json.loads(path.read_text())


def truth(value):
    return str(value).strip().lower() in {'true', '1', 'yes'}


def train_provenance(root, seed, num_train):
    processed = root / 'processed/mp20.pt'
    raw = root / 'raw/all.csv'
    if not processed.is_file() or not raw.is_file():
        raise FileNotFoundError(f'MP-20 processed train source or raw CSV missing: {processed}, {raw}')
    return processed, raw


def check_inputs(experiment_dir, mp20_root, seed, num_train):
    processed, raw = train_provenance(mp20_root, seed, num_train)
    problems = []
    rows_by_arm = {}
    counts = {}
    for arm in ARMS:
        directory = experiment_dir / arm
        summary_path = directory / 'offline_metrics/all_metrics_summary.json'
        samples_path = directory / 'offline_metrics/all_metrics_per_sample.csv'
        metrics_path = directory / 'metrics.json'
        missing = [str(p) for p in (summary_path, samples_path, metrics_path) if not p.is_file()]
        if missing:
            problems.extend(missing)
            continue
        summary, metrics = load_json(summary_path), load_json(metrics_path)
        with samples_path.open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        cifs = sorted(directory.glob('worker_*/epoch_0/**/*.cif'))
        expected = int(metrics['num_finalized_cifs'])
        if int(metrics['num_generated']) != 1024 or int(metrics['num_requested']) != 1024:
            problems.append(f'{arm}: expected 1024 attempts, got {metrics.get("num_generated")}')
        if len(cifs) != expected or len(rows) != expected or int(summary['total_cif_files_found']) != expected:
            problems.append(f'{arm}: CIF/CSV/summary counts {len(cifs)}/{len(rows)}/'
                            f'{summary.get("total_cif_files_found")} != {expected}')
        by_relative = {}
        for row in rows:
            rel = row.get('relative_path', '')
            if not rel or rel in by_relative:
                problems.append(f'{arm}: missing/duplicate relative_path: {rel}')
            by_relative[rel] = row
        for cif in cifs:
            rel = str(cif.relative_to(directory))
            if rel not in by_relative:
                problems.append(f'{arm}: CIF absent from existing per-sample evaluation: {rel}')
        for rel in by_relative:
            if not (directory / rel).is_file():
                problems.append(f'{arm}: evaluated CIF absent on disk: {rel}')
        rows_by_arm[arm] = by_relative
        counts[arm] = dict(attempts=1024, cifs=len(cifs),
                           parsed=sum(truth(r.get('parse_success')) for r in rows),
                           valid=sum(truth(r.get('valid')) for r in rows),
                           offline_summary=summary,
                           sampler_valid=int(metrics['total_valid_count']))
        if counts[arm]['parsed'] != int(summary['total_cif_files_parsed']):
            problems.append(f'{arm}: parsed count conflicts with offline summary')
        if counts[arm]['valid'] != int(summary['total_valid_count']):
            problems.append(f'{arm}: valid count conflicts with offline summary')
    return dict(processed=str(processed), raw=str(raw), problems=problems,
                rows_by_arm=rows_by_arm, counts=counts)


def load_train_structures(mp20_root, seed, num_train):
    from mp20.mp20 import MP20
    from pymatgen.core import Lattice, Structure

    dataset = MP20(root=str(mp20_root))
    if len(dataset) < num_train:
        raise ValueError(f'Processed MP-20 has only {len(dataset)} records; requested {num_train}')
    indices = np.arange(len(dataset))
    np.random.RandomState(seed).shuffle(indices)
    records = []
    failures = []
    for index in indices[:num_train]:
        data = dataset[int(index)]
        try:
            lengths = data.lengths.reshape(-1, 3)[0].cpu().numpy().astype(float)
            angles = data.angles.reshape(-1, 3)[0].cpu().numpy().astype(float)
            atoms = data.atom_types.cpu().numpy().astype(int)
            frac = data.frac_coords.cpu().numpy().astype(float)
            structure = Structure(Lattice.from_parameters(*lengths, *angles),
                                  atoms, frac, coords_are_cartesian=False)
            records.append((str(data.id), structure))
        except Exception as exc:
            failures.append(dict(index=int(index), reason=str(exc)))
    return records, failures, len(dataset)


def features(structure, spacegroup):
    from pymatgen.core import Element

    n = len(structure)
    if n < 1:
        raise ValueError('zero-atom structure')
    zs = [int(z) for z in structure.atomic_numbers]
    unique = sorted(set(zs))
    lengths = np.asarray(structure.lattice.abc, dtype=float)
    angles = np.asarray(structure.lattice.angles, dtype=float)
    volume = float(structure.volume)
    if not np.isfinite(volume) or volume <= 0:
        raise ValueError(f'invalid volume {volume}')
    upper = np.triu_indices(n, k=1)
    periodic_distances = np.asarray(structure.distance_matrix, dtype=float)[upper]
    minimum = float(periodic_distances.min()) if periodic_distances.size else np.nan
    group = None
    primitive_multiplicity = None
    if spacegroup:
        try:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
            analyzer = SpacegroupAnalyzer(structure, symprec=0.1)
            group = int(analyzer.get_space_group_number())
            primitive = analyzer.get_primitive_standard_structure()
            if primitive is not None and len(primitive)>0:
                primitive_multiplicity = round(n/len(primitive), 6)
        except Exception:
            group = None
    return dict(num_atoms=n, lattice_a=lengths[0], lattice_b=lengths[1],
                lattice_c=lengths[2], lattice_alpha=angles[0], lattice_beta=angles[1],
                lattice_gamma=angles[2], volume=volume, volume_per_atom=volume/n,
                mass_density=float(structure.density), min_pbc_distance=minimum,
                element_atom=Counter(Element.from_Z(z).symbol for z in zs),
                element_structure=Counter(Element.from_Z(z).symbol for z in unique),
                num_elements=len(unique),
                reduced_formula=structure.composition.reduced_formula,
                anonymous_formula=structure.composition.anonymized_formula,
                element_pair=Counter(f'{Element.from_Z(a).symbol}-{Element.from_Z(b).symbol}'
                                     for a,b in combinations(unique, 2)),
                single_element='yes' if len(unique)==1 else 'no',
                all_h='yes' if unique==[1] else 'no',
                spacegroup=group, primitive_multiplicity=primitive_multiplicity)


def collect_records(preflight, mp20_root, seed, num_train, spacegroup):
    from pymatgen.core import Structure

    train, train_failures, dataset_size = load_train_structures(mp20_root, seed, num_train)
    groups = {'MP20_train': {'all': []}}
    failure_log = [dict(group='MP20_train', sample_id=x['index'], reason=x['reason'])
                   for x in train_failures]
    for sample_id, structure in train:
        try:
            record=dict(sample_id=sample_id, **features(structure, spacegroup))
            groups['MP20_train']['all'].append(record)
            if spacegroup and (record['spacegroup'] is None or record['primitive_multiplicity'] is None):
                failure_log.append(dict(group='MP20_train',sample_id=sample_id,
                                        reason='spacegroup_or_primitive_unavailable'))
        except Exception as exc:
            failure_log.append(dict(group='MP20_train', sample_id=sample_id, reason=str(exc)))
    representation_changes = Counter()
    # Use the caller's experiment directory; sample_root in the old CSV may
    # point at a different checkout after synchronization.
    for arm, evaluated in preflight['rows_by_arm'].items():
        directory = preflight['experiment_dir'] / arm
        groups[arm] = {'all': [], 'valid': []}
        for rel, row in evaluated.items():
            if not truth(row.get('parse_success')):
                failure_log.append(dict(group=arm, sample_id=rel,
                                        reason='existing_evaluator_parse_failure: '+row.get('error_message','')))
                continue
            try:
                original = Structure.from_file(str(directory / rel))
                reduced = original.get_reduced_structure(reduction_algo='niggli')
                if len(reduced) != len(original) or reduced.composition != original.composition:
                    raise ValueError('Niggli reduction changed atom count or composition')
                if not np.allclose(original.lattice.matrix, reduced.lattice.matrix, atol=1e-5):
                    representation_changes[arm] += 1
                record = dict(sample_id=rel, **features(reduced, spacegroup))
                groups[arm]['all'].append(record)
                if truth(row.get('valid')):
                    groups[arm]['valid'].append(record)
                if spacegroup and (record['spacegroup'] is None or record['primitive_multiplicity'] is None):
                    failure_log.append(dict(group=arm,sample_id=rel,
                                            reason='spacegroup_or_primitive_unavailable'))
            except Exception as exc:
                failure_log.append(dict(group=arm, sample_id=rel, reason='feature_failure: '+str(exc)))
    return groups, failure_log, dataset_size, representation_changes


def continuous_values(records, key):
    values = np.asarray([r[key] for r in records], dtype=float)
    return values[np.isfinite(values)]


def discrete_counter(records, key):
    result = Counter()
    for record in records:
        value = record[key]
        if isinstance(value, Counter):
            result.update(value)
        elif value is not None:
            result[str(value)] += 1
    return result


def js_distance(reference, generated, categories):
    p = np.asarray([reference.get(c,0) for c in categories], dtype=float)
    q = np.asarray([generated.get(c,0) for c in categories], dtype=float)
    if not p.sum() or not q.sum():
        return np.nan
    return float(jensenshannon(p/p.sum(), q/q.sum(), base=2)**2)


def quantile_w1(reference_quantiles, generated, grid):
    ordered=np.sort(np.asarray(generated,dtype=float))
    position=grid*(len(ordered)-1)
    lo=np.floor(position).astype(int)
    hi=np.ceil(position).astype(int)
    q=ordered[lo]+(position-lo)*(ordered[hi]-ordered[lo])
    return float(np.mean(np.abs(reference_quantiles-q)))


def n_reweighted_w1(ref_records, gen_records, key):
    ref_counts = Counter(int(r['num_atoms']) for r in ref_records)
    gen_counts = Counter(int(r['num_atoms']) for r in gen_records)
    overlap = set(ref_counts) & set(gen_counts)
    ref = [r for r in ref_records if int(r['num_atoms']) in overlap and np.isfinite(r[key])]
    gen = [r for r in gen_records if int(r['num_atoms']) in overlap and np.isfinite(r[key])]
    if not ref or not gen:
        return np.nan, 0.0
    rw = np.asarray([1.0 for _ in ref])
    gw = np.asarray([ref_counts[int(r['num_atoms'])]/gen_counts[int(r['num_atoms'])]
                     for r in gen], dtype=float)
    return float(wasserstein_distance([r[key] for r in ref], [r[key] for r in gen],
                                      u_weights=rw, v_weights=gw)), sum(ref_counts[n] for n in overlap)/sum(ref_counts.values())


def distance_rows(groups, bootstrap, seed, spacegroup):
    ref = groups['MP20_train']['all']
    rng = np.random.default_rng(seed)
    categories = {key: sorted(set().union(*(set(discrete_counter(rows, key))
                    for name, subsets in groups.items() for rows in subsets.values())))
                  for key in DISCRETE if key not in ('spacegroup','primitive_multiplicity') or spacegroup}
    output = []
    boots = {}
    for arm in ARMS:
        for subset in ('all','valid'):
            gen = groups[arm][subset]
            for key in CONTINUOUS:
                r, g = continuous_values(ref,key), continuous_values(gen,key)
                if not len(r) or not len(g):
                    continue
                sd = float(np.std(r))
                value = float(wasserstein_distance(r,g))
                for metric, estimate in (('W1',value),('W1_MP20_std',value/sd if sd>0 else np.nan)):
                    output.append(dict(group=arm,subset=subset,feature=key,metric=metric,
                                       value=estimate,n_reference=len(r),n_generated=len(g),
                                       ci_low='',ci_high='',bootstrap_n=0,reference_support=''))
                if key in PRIMARY and bootstrap:
                    draws=np.empty(bootstrap)
                    grid=(np.arange(2048,dtype=float)+.5)/2048
                    ref_quantiles=np.quantile(r,grid)
                    base_approx=quantile_w1(ref_quantiles,g,grid)
                    for b in range(bootstrap):
                        sample=g[rng.integers(0,len(g),len(g))]
                        # Center the fast quantile-grid bootstrap on the exact
                        # full-reference W1 point estimate.
                        draws[b]=(value+quantile_w1(ref_quantiles,sample,grid)-base_approx)/(sd if sd>0 else 1)
                    boots[(arm,subset,key,'W1_MP20_std')]=draws
                    row=output[-1]; row.update(ci_low=float(np.quantile(draws,.025)),
                                                ci_high=float(np.quantile(draws,.975)),bootstrap_n=bootstrap)
            for key, cats in categories.items():
                rc, gc = discrete_counter(ref,key), discrete_counter(gen,key)
                value=js_distance(rc,gc,cats)
                contributing_ref=sum(bool(r[key]) if isinstance(r[key],Counter) else r[key] is not None
                                     for r in ref)
                contributing_gen=sum(bool(r[key]) if isinstance(r[key],Counter) else r[key] is not None
                                     for r in gen)
                row=dict(group=arm,subset=subset,feature=key,metric='JS_bits',value=value,
                         n_reference=contributing_ref,n_generated=contributing_gen,ci_low='',ci_high='',
                         bootstrap_n=0,reference_support='')
                output.append(row)
                if key in PRIMARY and gen and bootstrap:
                    draws=np.empty(bootstrap)
                    for b in range(bootstrap):
                        sampled=[gen[i] for i in rng.integers(0,len(gen),len(gen))]
                        draws[b]=js_distance(rc,discrete_counter(sampled,key),cats)
                    boots[(arm,subset,key,'JS_bits')]=draws
                    row.update(ci_low=float(np.quantile(draws,.025)),
                               ci_high=float(np.quantile(draws,.975)),bootstrap_n=bootstrap)
            for key in ('volume_per_atom','mass_density','min_pbc_distance'):
                value,support=n_reweighted_w1(ref,gen,key)
                output.append(dict(group=arm,subset=subset,feature=key,metric='W1_n_reweighted',
                                   value=value,n_reference=len(ref),n_generated=len(gen),
                                   ci_low='',ci_high='',bootstrap_n=0,reference_support=support))
            for lo,hi in ((1,4),(5,8),(9,12),(13,16),(17,20),(21,999)):
                rr=[x for x in ref if lo<=x['num_atoms']<=hi]
                gg=[x for x in gen if lo<=x['num_atoms']<=hi]
                for key in ('volume_per_atom','min_pbc_distance'):
                    rv,gv=continuous_values(rr,key),continuous_values(gg,key)
                    if len(rv)>=20 and len(gv)>=20:
                        output.append(dict(group=arm,subset=subset,
                                           feature=f'{key}|N={lo}-{hi}',metric='W1_n_stratum',
                                           value=float(wasserstein_distance(rv,gv)),
                                           n_reference=len(rv),n_generated=len(gv),
                                           ci_low='',ci_high='',bootstrap_n=0,reference_support=''))
    deltas=[]
    by_key={(x['group'],x['subset'],x['feature'],x['metric']):x for x in output}
    for left,right in CONTRASTS:
        for subset in ('all','valid'):
            for feature in PRIMARY:
                metric='JS_bits' if feature in DISCRETE else 'W1_MP20_std'
                lk,rk=(left,subset,feature,metric),(right,subset,feature,metric)
                if lk not in by_key or rk not in by_key:
                    continue
                value=by_key[lk]['value']-by_key[rk]['value']
                row=dict(group=f'{left}-{right}',subset=subset,feature=feature,
                         metric=f'delta_{metric}',value=value,
                         n_reference=len(ref),n_generated=min(len(groups[left][subset]),len(groups[right][subset])),
                         ci_low='',ci_high='',bootstrap_n=0,reference_support='')
                if lk in boots and rk in boots:
                    diff=boots[lk]-boots[rk]
                    row.update(ci_low=float(np.quantile(diff,.025)),ci_high=float(np.quantile(diff,.975)),
                               bootstrap_n=bootstrap)
                deltas.append(row)
    return output+deltas, categories


def metric_rows(groups, categories):
    rows=[]
    for group, subsets in groups.items():
        for subset, records in subsets.items():
            for feature in CONTINUOUS:
                values=continuous_values(records,feature)
                rows.append(dict(group=group,subset=subset,feature=feature,category='',
                                 n_structures=len(records),n_values=len(values),count='',denominator='',
                                 frequency='',structure_presence_rate='',
                                 mean=float(values.mean()) if len(values) else '',
                                 std=float(values.std()) if len(values) else '',
                                 q05=float(np.quantile(values,.05)) if len(values) else '',
                                 median=float(np.median(values)) if len(values) else '',
                                 q95=float(np.quantile(values,.95)) if len(values) else ''))
            for feature in categories:
                counter=discrete_counter(records,feature)
                denom=sum(counter.values())
                for category,count in sorted(counter.items()):
                    rows.append(dict(group=group,subset=subset,feature=feature,category=category,
                                     n_structures=len(records),n_values=denom,count=count,
                                     denominator=denom,frequency=count/denom if denom else '',
                                     structure_presence_rate=(count/len(records) if records and
                                                              feature in ('element_structure','element_pair') else ''),
                                     mean='',std='',q05='',median='',q95=''))
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_pdf(groups, distances, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors={'MP20_train':'#171717','A_raw':'#9e4d35','B_smact':'#408fa2',
            'C_softzbl':'#b38a32','D_smact_softzbl':'#4d7e55','E_full_hard':'#7c5aa1'}
    show=('MP20_train','A_raw','B_smact','D_smact_softzbl')
    fig,axes=plt.subplots(2,3,figsize=(16,9),layout='constrained')
    ax=axes[0,0]
    common=discrete_counter(groups['MP20_train']['all'],'element_atom')
    elems=[x for x,_ in common.most_common(12)]
    xpos=np.arange(len(elems))
    for j,name in enumerate(show):
        counts=discrete_counter(groups[name]['all'],'element_atom')
        denom=sum(counts.values())
        ax.bar(xpos+(j-1.5)*.2,[counts[x]/denom for x in elems],width=.19,
               color=colors[name],label=name)
    ax.set_xticks(xpos,elems,rotation=45)
    ax.set_ylabel('Atom-weighted share')
    ax.set_title('a  Element frequency')
    ax.legend(fontsize=8)

    ax=axes[0,1]
    bins=['1','2','3','4','5','6+']
    for j,name in enumerate(show):
        counts=Counter(min(int(x['num_elements']),6) for x in groups[name]['all'])
        denom=len(groups[name]['all'])
        ax.bar(np.arange(6)+(j-1.5)*.2,[counts.get(i,0)/denom for i in range(1,7)],
               width=.19,color=colors[name])
    ax.set_xticks(np.arange(6),bins)
    ax.set_ylabel('Fraction of structures')
    ax.set_title('b  Number of elements')

    for ax,feature,title in ((axes[0,2],'volume_per_atom','c  Volume per atom'),
                             (axes[1,0],'mass_density','d  Mass density')):
        ref=continuous_values(groups['MP20_train']['all'],feature)
        upper=float(np.quantile(ref,.995))
        lower=max(0.,float(np.quantile(ref,.005)))
        bins=np.linspace(lower,upper,36)
        for name in show:
            vals=continuous_values(groups[name]['all'],feature)
            ax.hist(vals,bins=bins,histtype='step',density=True,linewidth=1.6,
                    color=colors[name],label=name)
        ax.set_xlim(lower,upper)
        ax.set_xlabel('Å³/atom' if feature=='volume_per_atom' else 'g/cm³')
        ax.set_ylabel('Density (display range)')
        ax.set_title(title)

    ax=axes[1,1]
    selected=[('element_atom','JS_bits'),('n_elements','JS_bits'),
              ('reduced_formula','JS_bits'),('volume_per_atom','W1_MP20_std'),
              ('mass_density','W1_MP20_std'),('min_pbc_distance','W1_MP20_std')]
    values=np.array([[next((x['value'] for x in distances if x['group']==arm and
                            x['subset']=='all' and x['feature']==feat and x['metric']==metric),np.nan)
                      for feat,metric in selected] for arm in ARMS],dtype=float)
    denom=np.nanmax(values,axis=0)
    normalized=values/np.where(denom>0,denom,1)
    ax.imshow(normalized,cmap='YlOrRd',vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(len(selected)),[x[0].replace('_','\n') for x in selected],rotation=45,ha='right',fontsize=7)
    ax.set_yticks(range(len(ARMS)),ARMS,fontsize=8)
    for i in range(len(ARMS)):
        for j in range(len(selected)):
            ax.text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',fontsize=7)
    ax.set_title('e  MP-20 distances (color scaled per column)')

    ax=axes[1,2]
    chosen=[('element_atom','JS_bits'),('n_elements','JS_bits'),
            ('reduced_formula','JS_bits'),('volume_per_atom','W1_MP20_std'),
            ('mass_density','W1_MP20_std'),('min_pbc_distance','W1_MP20_std')]
    for y,(feat,metric) in enumerate(chosen):
        row=next((x for x in distances if x['group']=='B_smact-A_raw' and
                  x['subset']=='all' and x['feature']==feat and x['metric']==f'delta_{metric}'),None)
        if row is None:
            continue
        value=row['value']
        if row['ci_low']!='' and row['ci_high']!='':
            ax.plot([row['ci_low'],row['ci_high']],[y,y],color='#408fa2',linewidth=1.7)
            ax.plot([row['ci_low'],row['ci_high']],[y,y],linestyle='',marker='|',
                    color='#408fa2')
            ax.plot(value,y,'o',color='#408fa2')
        else:
            ax.plot(value,y,'o',color='#408fa2')
    ax.axvline(0,color='black',linewidth=.8)
    ax.set_yticks(range(len(chosen)),[x[0] for x in chosen],fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('B − A distance to MP-20\n(JS bits or MP-20 SD units)')
    ax.set_title('f  SMACT distance change, 95% CI')
    fig.savefig(path)
    plt.close(fig)


def write_report(path, preflight, groups, failures, dataset_size, rep_changes,
                 distances, bootstrap, spacegroup):
    lookup={(r['group'],r['subset'],r['feature'],r['metric']):r for r in distances}
    lines=['# E3: Distribution Fidelity Analysis', '',
           'Distribution fidelity is diagnostic; closeness to MP-20 is neither proof of physical '
           'plausibility nor the primary objective of materials discovery.', '',
           '## Data and protocol', '',
           f'- MP-20: `{preflight["processed"]}`; processed dataset size {dataset_size}; '
           f'training reference = seed 1 shuffled first 27,138 entries. '
           'Project preprocessing uses Niggli reduction and `primitive=False`.',
           '- Generated: all existing worker CIFs; Niggli-reduced without primitive conversion before '
           'geometry comparison. Each arm is analyzed both for all parseable CIFs and for the '
           'existing offline-evaluator valid subset. No generated duplicate is removed.',
           '- Periodic nearest-neighbor distance uses pymatgen `Structure.distance_matrix`; '
           'mass density uses `Structure.density`. Space group uses the same spglib '
           'symmetry tolerance 0.1 Å for train and generated structures; inferred primitive '
           'multiplicity is a cell-representation diagnostic, not a conversion.' if spacegroup else
           '- Space-group analysis was disabled by CLI; all other metrics use one protocol.',
           '- W1 is reported in physical units and divided by the MP-20 train standard deviation. '
           'JS uses base-2 bits and one category union across MP-20 and all arms/subsets.',
           f'- Primary distance CIs use {bootstrap} independent, nonpaired bootstrap draws of generated '
           'structures with the MP-20 reference fixed. Continuous W1 points are exact; their bootstrap '
           'increments use a 2,048-point quantile grid centered on the exact W1. '
           'CIs do not include MP-20 split uncertainty.',
           '- Atom-weighted element frequency counts atoms; structure-weighted frequency counts one '
           'presence per element per crystal, then normalizes over all element-presence events. '
           'The metrics CSV also gives per-structure presence rates.',
           '- N-stratified W1 uses bins 1–4, 5–8, 9–12, 13–16, 17–20, 21+ where both groups have '
           'at least 20 observations. N-reweighted W1 compares only atom-count support shared '
           'with MP-20; `reference_support` records the fraction retained.',
           '- Formula JS can be high for finite samples because categories are sparse. '
           'MMD was not computed (optional). No paired bootstrap or causal transition is asserted.', '',
           '## Input coverage', '',
           '| Group | Attempts / train entries | CIF | Existing parsed | Analyzed all | Existing valid | Analyzed valid | Niggli changes |',
           '|---|---:|---:|---:|---:|---:|---:|---:|',
           f'| MP20_train | 27138 | — | — | {len(groups["MP20_train"]["all"])} | — | — | processed Niggli |']
    for arm in ARMS:
        c=preflight['counts'][arm]
        lines.append(f'| {arm} | 1024 | {c["cifs"]} | {c["parsed"]} | '
                     f'{len(groups[arm]["all"])} | {c["valid"]} | '
                     f'{len(groups[arm]["valid"])} | {rep_changes[arm]} |')
    counts=Counter((x['group'],x['reason'].split(':',1)[0]) for x in failures)
    coverage_failures=[arm for arm in ARMS if len(groups[arm]['all'])!=preflight['counts'][arm]['parsed']]
    lines += ['', f'Feature/parse failures by group and reason: {dict(counts)}. '
              f'Analyzed-versus-existing-parsed mismatches: {coverage_failures or "none"}. Per-arm input CIF loss is '
              '`1024 − CIF` plus the existing parse failures; these are kept in denominators '
              'when interpreting sample yield, while distributions condition on the stated subset.', '',
              '## Selected distances to MP-20 train', '',
              '| Arm | Subset | Element JS | N-elements JS | Formula JS | V/atom W1/SD | Density W1/SD | dmin W1/SD |',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    selected=[('element_atom','JS_bits'),('num_elements','JS_bits'),
              ('reduced_formula','JS_bits'),('volume_per_atom','W1_MP20_std'),
              ('mass_density','W1_MP20_std'),('min_pbc_distance','W1_MP20_std')]
    def show(key):
        row=lookup.get(key)
        return f'{row["value"]:.4f}' if row and np.isfinite(row['value']) else 'NA'
    for arm in ARMS:
        for subset in ('all','valid'):
            lines.append('| '+arm+' | '+subset+' | '+' | '.join(
                show((arm,subset,feature,metric)) for feature,metric in selected)+' |')
    lines += ['', '## Predefined contrasts (distance change)', '',
              'Positive means farther from MP-20; negative means closer. Each value is metric-specific.', '',
              '| Contrast | Subset | Feature | Change | 95% CI |',
              '|---|---|---|---:|---:|']
    for left,right in CONTRASTS:
        for subset in ('all','valid'):
            for feature,metric in selected:
                row=lookup.get((f'{left}-{right}',subset,feature,f'delta_{metric}'))
                if not row:
                    continue
                ci=(f'[{row["ci_low"]:.4f}, {row["ci_high"]:.4f}]'
                    if row['ci_low']!='' else 'not bootstrapped')
                lines.append(f'| {left}−{right} | {subset} | {feature} | {row["value"]:+.4f} | {ci} |')
    def verdict(contrast,subset,feature,metric):
        row=lookup.get((contrast,subset,feature,f'delta_{metric}'))
        if not row:
            return 'not estimable'
        if row['ci_low']=='':
            return f'{row["value"]:+.4f}; CI unavailable'
        direction=('farther' if row['ci_low']>0 else 'closer' if row['ci_high']<0
                   else 'CI overlaps zero')
        return f'{row["value"]:+.4f} [{row["ci_low"]:+.4f}, {row["ci_high"]:+.4f}]; {direction}'
    lines += ['', '## Four research questions', '',
              '- **SMACT chemical shift (B−A, all parseable):** atom-weighted element JS '
              +verdict('B_smact-A_raw','all','element_atom','JS_bits')+'; number-of-elements JS '
              +verdict('B_smact-A_raw','all','num_elements','JS_bits')+'; reduced-formula JS '
              +verdict('B_smact-A_raw','all','reduced_formula','JS_bits')+'. '
              'This is an unpaired distribution comparison, not a proven sample-level causal transition.',
              '- **Soft-ZBL geometry shift (D−B, all parseable):** volume-per-atom W1/SD '
              +verdict('D_smact_softzbl-B_smact','all','volume_per_atom','W1_MP20_std')
              +'; mass-density W1/SD '+verdict('D_smact_softzbl-B_smact','all','mass_density','W1_MP20_std')
              +'; minimum periodic distance W1/SD '
              +verdict('D_smact_softzbl-B_smact','all','min_pbc_distance','W1_MP20_std')+'.',
              '- **Hard Correction extra shift (E−D, all parseable):** minimum periodic distance W1/SD '
              +verdict('E_full_hard-D_smact_softzbl','all','min_pbc_distance','W1_MP20_std')+'.',
              '- **Most sensitive families:** inspect the contrast table and distance heatmap; JS bits '
              'and standardized W1 have different scales, so do not rank them in one numerical list.',
              '- **Validity plus fidelity claim:** the existing ablation improves attempt-level validity, '
              'but these distances alone cannot establish that constraints preserve the full MP-20 '
              'distribution. Inspect all-parseable, valid-only, and N-stratified results together.', '',
              '## Interpretation', '',
              '- A→B tests whether SMACT changes the chemical distribution; read element, formula, '
              'and distinct-element JS jointly. A finite or nonsignificant distance change does '
              'not establish exact distribution preservation.',
              '- B→D tests Soft-ZBL under SMACT. Lattice volume and cell shape need separate reading '
              'from local nearest-neighbor distance: a local correction can alter dmin while leaving '
              'the sampled lattice unchanged.',
              '- A→D reflects both constraints and is not a single-stage causal effect.',
              '- D→E isolates the hard correction in configured algorithms, but these are separate '
              'sampling runs; do not use paired inference without raw-sample identity.',
              '- Differences between all parseable and valid-only panels indicate selection by '
              'validity. Interpret formula and density tails with their actual sample counts.', '',
              '## Limitations', '',
              'The generated arms have 1024 attempts but different numbers of CIFs and parseable '
              'structures. Distances use the analyzed subset sizes above. Space-group recognition '
              'and Niggli reduction can fail; those failures are counted, never silently removed. '
              'This report does not infer material stability or physical plausibility from '
              'distribution matching.', '']
    path.write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-dir',type=Path,
                        default=ROOT/'outputs/egnn_stage_constraints_1k')
    parser.add_argument('--mp20-root',type=Path,default=ROOT/'mp20')
    parser.add_argument('--output-dir',type=Path,default=None)
    parser.add_argument('--check-only',action='store_true')
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--bootstrap-seed',type=int,default=2027)
    parser.add_argument('--train-seed',type=int,default=1)
    parser.add_argument('--num-train',type=int,default=27138)
    parser.add_argument('--spacegroup',action=argparse.BooleanOptionalAction,default=True)
    args=parser.parse_args()
    experiment_dir=args.experiment_dir.expanduser().resolve()
    mp20_root=args.mp20_root.expanduser().resolve()
    output_dir=(args.output_dir or experiment_dir/'distribution_analysis').expanduser().resolve()
    preflight=check_inputs(experiment_dir,mp20_root,args.train_seed,args.num_train)
    preflight['experiment_dir']=experiment_dir
    for arm,c in preflight['counts'].items():
        print(f'{arm}: CIF={c["cifs"]}, parsed={c["parsed"]}, existing-valid={c["valid"]}')
    if preflight['problems']:
        print('DATA BLOCKER:')
        for problem in preflight['problems']:
            print(' -',problem)
        if not args.check_only:
            output_dir.mkdir(parents=True,exist_ok=True)
            (output_dir/'DISTRIBUTION_REPORT.md').write_text(
                '# E3 Distribution Analysis — DATA BLOCKER\n\nNo distribution metrics were computed.\n\n'
                + '\n'.join(f'- {problem}' for problem in preflight['problems'])+'\n'
            )
        raise SystemExit(2)
    saved_args=load_json(Path(load_json(experiment_dir/'A_raw/run_config.json')['checkpoint_path']).parent/'args.json')
    for field,expected in (('seed',args.train_seed),('num_train',args.num_train)):
        if int(saved_args.get(field,-1))!=expected:
            raise SystemExit(f'Train split mismatch: checkpoint args {field}={saved_args.get(field)}, CLI={expected}')
    print(f'Preflight PASS: MP-20 {preflight["processed"]}; train seed={args.train_seed}, n={args.num_train}')
    if args.check_only:
        return
    if args.bootstrap<0:
        parser.error('--bootstrap must be nonnegative')
    output_dir.mkdir(parents=True,exist_ok=True)
    groups, failures, dataset_size, rep_changes=collect_records(
        preflight,mp20_root,args.train_seed,args.num_train,args.spacegroup)
    distances,categories=distance_rows(groups,args.bootstrap,args.bootstrap_seed,args.spacegroup)
    metrics=metric_rows(groups,categories)
    write_csv(output_dir/'distribution_metrics.csv',metrics)
    write_csv(output_dir/'distribution_distances.csv',distances)
    write_csv(output_dir/'analysis_failures.csv',failures or [dict(group='',sample_id='',reason='none')])
    plot_pdf(groups,distances,output_dir/'distribution_comparison.pdf')
    write_report(output_dir/'DISTRIBUTION_REPORT.md',preflight,groups,failures,
                 dataset_size,rep_changes,distances,args.bootstrap,args.spacegroup)
    print(f'Analysis complete: {output_dir}')


if __name__=='__main__':
    main()
