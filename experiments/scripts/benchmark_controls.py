"""Export and check repeated-partition and paired cross-species results."""
from pr02.paths import repo_path as layout_path
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from pr02.context87.data import ROOT, load, read_json, read_table, require, write_table
from pr02.context87.experiment import metrics
from pr02.context87.m4_data_eval import completed
from pr02.context87.m4_grouped_validation import partition
from experiments.scripts.attribution_controls import DEST, PLAN, new_output

CONTRASTS = [('A1', 'kmer_ridge'), ('A1', 'cnn'), ('A2', 'A1'), ('A3', 'A2'),
             ('A3', 'A1'), ('cnn', 'thermo')]


def block_resamples(groups, protocol):
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    for _ in range(protocol['bootstrap_repeats']):
        yield np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])


def spatial_tables(seed, sample_ids, y, groups, estimates, gc, gc_limits, protocol):
    require(len(set(sample_ids)) == len(y) == len(groups), 'Duplicate or missing IDs')
    scores, pairs, strata = [], [], []
    squared = {}
    for method, values in estimates.items():
        require(values.ndim == 2 and values.shape[0] == len(y), 'Incomplete predictions')
        individual = [metrics(y, pred) for pred in values.T]
        scores.append(dict(split_seed=seed, method=method, n=len(y), blocks=len(set(groups)),
                           runs=values.shape[1],
                           **{m: np.mean([s[m] for s in individual]) if individual[0][m] is not None else None
                              for m in ('r2_log10', 'mae_log10', 'rmse_log10', 'spearman')}))
        squared[method] = ((values-y[:, None])**2).mean(axis=1)
    deltas = np.column_stack([squared[b]-squared[a] for a, b in CONTRASTS])

    def contrast(idx):
        target = y[idx]
        return deltas[idx].sum(axis=0) / ((target-target.mean())**2).sum()

    q = (1-protocol['confidence'])/2
    lo, hi = np.quantile([contrast(i) for i in block_resamples(groups, protocol)], [q, 1-q], axis=0)
    for (a, b), point, low, high in zip(CONTRASTS, contrast(slice(None)), lo, hi):
        pairs.append(dict(split_seed=seed, first=a, reference=b, delta_r2=point, ci_low=low, ci_high=high))

    # The grouping variable is known before measuring expression.
    for i, label in enumerate(('low_GC', 'mid_GC', 'high_GC')):
        mask = np.searchsorted(gc_limits, gc, side='left') == i
        mae = {name: np.abs(estimates[name][mask]-y[mask,None]).mean() for name in ('cnn','thermo','train_mean')}
        strata.append(dict(split_seed=seed, stratum=label, n=int(mask.sum()), train_cut1=gc_limits[0],
                           train_cut2=gc_limits[1], cnn_mae=mae['cnn'], thermo_mae=mae['thermo'],
                           train_mean_mae=mae['train_mean']))
    return scores, pairs, strata


def spatial(cache, output):
    plan = read_json(PLAN)
    protocol = read_json(layout_path(plan['refinement'], root=ROOT))
    cfg = read_json(ROOT / 'project_config.json')
    rows, _ = load(cfg)
    source = {r['sample_id']: r for r in rows}
    metrics_out, contrasts, strata, audit = [], [], [], []
    for seed in [protocol['group_split_seed'], *plan['additional_partition_seeds']]:
        original = seed == protocol['group_split_seed']
        root = layout_path(protocol['output'], root=ROOT) if original else (layout_path(cache, root=ROOT) / f's{seed}').resolve()
        expected = protocol if original else dict(protocol, group_split_seed=seed, output=root.relative_to(ROOT).as_posix())
        folder = root / 'grouped'
        require(completed(folder, cfg, expected, archived_code=original), 'Incomplete or stale grouped benchmark')
        split = read_table(folder/'split.tsv')
        rebuilt = partition(rows, expected)
        require([(r['sample_id'], r['split']) for r in rebuilt] == [(r['sample_id'], r['split']) for r in split],
                'Published partition differs from seed')
        ids = [r['sample_id'] for r in split if r['split']=='evaluation']
        train = [r['sample_id'] for r in split if r['split']=='train']
        y = np.array([float(source[sid]['target_log10']) for sid in ids])
        groups = np.array([r['block_id'] for r in split if r['split']=='evaluation'])
        train_mean = np.mean([float(source[sid]['target_log10']) for sid in train])
        estimates = {}
        raw_metrics = read_table(folder/'metrics.csv')
        for method in dict.fromkeys(r['method'] for r in raw_metrics):
            columns = []
            for result in [r for r in raw_metrics if r['method']==method]:
                if method == 'train_mean':
                    pred = np.full(len(ids), train_mean)
                else:
                    name = method + ('_s'+result['seed'] if result['seed'] else '')
                    records = {r['sample_id']: r for r in read_table(folder/name/'predictions.csv') if r['subset']=='evaluation'}
                    require(records.keys() == set(ids), 'Different evaluation cohorts')
                    require(np.array_equal(y, [float(records[s]['observed_log10']) for s in ids]), 'Different labels')
                    pred = np.array([float(records[s]['predicted_log10']) for s in ids])
                actual = metrics(y, pred)
                require(np.isclose(actual['r2_log10'], float(result['r2_log10'])), 'R² mismatch')
                columns.append(pred)
            estimates[method] = np.column_stack(columns)
        def gc_fraction(sid):
            seq = source[sid]['sequence']
            return (seq.count('G') + seq.count('C'))/len(seq)
        cuts = np.quantile([gc_fraction(s) for s in train], [1/3, 2/3])
        datasets = spatial_tables(seed, ids, y, groups, estimates, np.array([gc_fraction(s) for s in ids]), cuts, protocol)
        for target, records in zip([metrics_out, contrasts, strata], datasets):
            target.extend(records)
        np.savez_compressed(output/f'evaluation_s{seed}.npz', sample_ids=ids, observed_log10=y, block_id=groups, **estimates)
        checks = read_json(folder/'split_audit.json')
        require(not any(checks['cross_subset_window_overlaps'].values()) and not checks['reverse_complement_duplicates_cross_subsets'],
                'Spatial overlap or duplicated sequence across sets')
        audit.append(dict(split_seed=seed, **checks['counts'], evaluation_blocks=len(set(groups)),
                          test_excluded=checks['exclusions']['excluded_historical_test'],
                          boundary_excluded=checks['exclusions']['excluded_block_boundary'],
                          crossing_window_count=sum(checks['cross_subset_window_overlaps'].values())))
    for filename, records in [('metrics', metrics_out), ('paired_r2', contrasts),
                              ('gc_strata', strata), ('partition_audit', audit)]:
        write_table(output/(filename+'.csv'), records)


def transfer(output):
    plan = read_json(PLAN)
    protocol = read_json(layout_path(plan['refinement'], root=ROOT))
    folder = layout_path(protocol['output'], root=ROOT) / 'transfer_stability'
    split = [r for r in read_table(folder/'target_split.tsv') if r['split']=='test']
    ids = [r['sample_id'] for r in split]
    groups = np.array([r['sequence_group'] for r in split])
    by_fit = defaultdict(dict)
    for row in read_table(folder/'predictions.csv'):
        if row['subset']=='test':
            fit = by_fit[row['condition'], row['draw_seed']]
            require(row['sample_id'] not in fit, 'Duplicate test prediction')
            fit[row['sample_id']] = row
    truth = by_fit['zero_shot_cnn', '']
    y = np.array([float(truth[s]['observed_log10']) for s in ids])
    keys = sorted(by_fit)
    columns = []
    for key in keys:
        records = by_fit[key]
        require(set(records) == set(ids) and all(records[s]['sequence_group']==g for s,g in zip(ids, groups)),
                'Different transfer test groups')
        require(np.array_equal(y, [float(records[s]['observed_log10']) for s in ids]), 'Different target labels')
        columns.append([float(records[s]['predicted_log10']) for s in ids])
    values = np.column_stack([y, *columns])
    defs = []
    for family, zero in [('kmer','ridge'), ('frozen_cnn','cnn')]:
        for n in protocol['few_shot_groups']:
            group = [(f'few_shot_{family}_{n}_groups', str(draw)) for draw in protocol['transfer_draw_seeds']]
            defs.append((family, n, keys.index(('zero_shot_'+zero,'')), [keys.index(key) for key in group]))

    def correlations(index):
        ranks = rankdata(values[index], axis=0)
        ranks -= ranks.mean(axis=0)
        normalized = ranks / np.sqrt((ranks*ranks).sum(axis=0))
        return normalized[:,0] @ normalized[:,1:]
    def changes(rho):
        return [np.mean(rho[draws])-rho[baseline] for _,_,baseline,draws in defs]
    point = correlations(slice(None))
    q = (1-protocol['confidence'])/2
    lo, hi = np.quantile([changes(correlations(idx)) for idx in block_resamples(groups, protocol)], [q, 1-q], axis=0)
    output_rows = []
    for (family,n,baseline,draws), delta, low, high in zip(defs, changes(point), lo, hi):
        output_rows.append(dict(family=family, train_groups=n, test_rows=len(ids), test_groups=len(set(groups)),
                                draws=len(draws), zero_rho=point[baseline], few_rho=point[draws].mean(),
                                delta_rho=delta, ci_low=low, ci_high=high))
    write_table(output/'paired_rho.csv', output_rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['spatial','transfer'])
    parser.add_argument('--cache', type=Path, default=Path('runs/repeated_spatial_v1'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with new_output(args.output or DEST / args.stage) as out:
        if args.stage == 'spatial':
            spatial(args.cache, out)
        else:
            transfer(out)
