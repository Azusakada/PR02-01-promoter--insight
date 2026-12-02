"""Recompute published robustness summaries from portable, sample-level evidence."""
from pr02.paths import repo_path as layout_path
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pr02.context87.data import ROOT, load, read_json, read_table, require, sha, write_json
from pr02.context87.experiment import metrics
from pr02.context87.m4_data_eval import REGIONS
from pr02.context87.m4_grouped_validation import partition
from experiments.scripts.attribution_controls import DEST, PLAN, matched_windows, summarize
from experiments.scripts.benchmark_controls import spatial_tables, transfer
from experiments.scripts.crossed_label_controls import crossed_tables


def check_rows(actual, expected):
    require(len(actual) == len(expected), 'Unexpected table length')
    for row, reference in zip(actual, expected, strict=True):
        require(row.keys() == reference.keys(), 'Different table columns')
        for key, value in reference.items():
            if isinstance(value, (float, np.floating)):
                require(np.isclose(float(row[key]), value, rtol=1e-9, atol=1e-12), f'Numeric mismatch: {key}')
            else:
                require(str(row[key]) == ('' if value is None else str(value)), f'Value mismatch: {key}')


def check_attribution(folder, protocol, plan, source):
    ids = [r['sample_id'] for r in read_table(layout_path(protocol['baseline'], root=ROOT)/'protocol/attribution_val_ids.tsv')]
    assert len(ids) == len(set(ids)) == 64 and all(source[s]['split'] == 'val' for s in ids)
    start, end = REGIONS[plan['matched_region']]
    candidates = [matched_windows(source[s]['sequence'], start, end) for s in ids]
    check_rows(read_table(folder/'window_matches.tsv'), [
        dict(sample_id=s, count_distance=d, n_windows=len(w), starts_0based=','.join(map(str, w)))
        for s, (w,d) in zip(ids, candidates)])
    raw = []
    ks = [plan['primary_top_k'], plan['sensitivity_top_k']]
    for seed in protocol['seeds']:
        observed = layout_path(protocol['output'], root=ROOT)/'attribution_stability'/f's{seed}'/'scores.npz'
        for condition, path in [('observed', observed),('permuted', folder/f'permuted_s{seed}.npz')]:
            with np.load(path, allow_pickle=False) as data:
                assert data['sample_ids'].tolist() == ids
                for method in ('ig','ism'):
                    for sid, values, (windows, dist) in zip(ids, data[method], candidates, strict=True):
                        for k in ks:
                            absolute = np.abs(values)
                            threshold = sorted(absolute, reverse=True)[k-1]
                            weights = (absolute > threshold).astype(float)
                            ties = absolute == threshold
                            weights[ties] = (k - weights.sum())/ties.sum()
                            obs = weights[start:end].sum()/k
                            ref = np.mean([weights[w:w+end-start].sum()/k for w in windows])
                            raw.append(dict(sample_id=sid, cnn_seed=seed, condition=condition, method=method,
                                            top_k=k, count_distance=dist, target=obs, matched=ref, excess=obs-ref))
    check_rows(read_table(folder/'parent_effects.csv'), raw)
    check_rows(read_table(folder/'summary.csv'), summarize(raw, ids, protocol))
    diag = read_table(folder/'permutation_diagnostics.csv')
    assert [(int(r['cnn_seed']), int(r['permutation_seed'])) for r in diag] == list(zip(protocol['seeds'], plan['label_permutation_seeds'], strict=True))
    assert all(int(r['epochs']) > 0 and np.isfinite(float(r['r2_true_validation'])) for r in diag)
    return ids, candidates


def check_spatial(folder, protocol, plan, rows):
    lookup = {r['sample_id']:r for r in rows}
    def gc(sid):
        seq = lookup[sid]['sequence']
        return (seq.count('G')+seq.count('C'))/len(seq)
    scores, pairs, strata, audits = [], [], [], []
    for seed in [protocol['group_split_seed'], *plan['additional_partition_seeds']]:
        split = partition(rows, dict(protocol, group_split_seed=seed))
        subsets = {k:[r for r in split if r['split']==k] for k in ('train','dev','evaluation')}
        members = {k:{r['block_id'] for r in v} for k,v in subsets.items()}
        assert all(not members[a] & members[b] for a,b in [('train','dev'),('train','evaluation'),('dev','evaluation')])
        train = [r['sample_id'] for r in subsets['train']]
        ids = [r['sample_id'] for r in subsets['evaluation']]
        y = np.array([float(lookup[s]['target_log10']) for s in ids])
        group = np.array([str(r['block_id']) for r in subsets['evaluation']])
        assert all(lookup[s]['split'] != 'test' for s in ids)
        with np.load(folder/f'evaluation_s{seed}.npz', allow_pickle=False) as bundle:
            assert bundle['sample_ids'].tolist()==ids and np.array_equal(bundle['observed_log10'], y)
            assert np.array_equal(bundle['block_id'], group)
            models = {k:bundle[k] for k in bundle.files if k not in ['sample_ids','observed_log10','block_id']}
        assert set(models) == {'kmer_ridge','dnabert2_ridge','knn','linear_svr','thermo','cnn','train_mean','A1','A2','A3'}
        for method, estimates in models.items():
            assert estimates.shape == (len(y), len(protocol['seeds']) if method in ('cnn','A1','A2','A3') else 1)
        assert np.allclose(models['train_mean'], np.mean([float(lookup[s]['target_log10']) for s in train]))
        cut = np.quantile([gc(s) for s in train], [1/3,2/3])
        tables = spatial_tables(seed, ids, y, group, models, np.array([gc(s) for s in ids]), cut, protocol)
        for out, part in zip([scores,pairs,strata], tables):
            out.extend(part)
        # Independent direct-score check for each reported pair.
        for record in tables[1]:
            def r_squared(name):
                return np.mean([metrics(y, pred)['r2_log10'] for pred in models[name].T])
            assert np.isclose(record['delta_r2'], r_squared(record['first']) - r_squared(record['reference']))
        audits.append(dict(split_seed=seed, **{k:len(v) for k,v in subsets.items()}, evaluation_blocks=len(set(group)),
                           test_excluded=sum(r['split']=='excluded_historical_test' for r in split),
                           boundary_excluded=sum(r['split']=='excluded_block_boundary' for r in split),
                           crossing_window_count=0))
    original = next(r for r in pairs if r['split_seed'] == protocol['group_split_seed'] and
                    r['first'] == 'A1' and r['reference'] == 'kmer_ridge')
    archived = next(r for r in read_table(layout_path(protocol['output'], root=ROOT)/'grouped/paired_contrasts.csv')
                    if r['contrast'] == 'A1_minus_kmer_ridge')
    for new_key, old_key in [('delta_r2','mean_delta_r2'), ('ci_low','ci_low'), ('ci_high','ci_high')]:
        assert np.isclose(original[new_key], float(archived[old_key]), atol=1e-10)
    for filename, rows in [('metrics',scores),('paired_r2',pairs),('gc_strata',strata),('partition_audit',audits)]:
        check_rows(read_table(folder/(filename+'.csv')),rows)


def verify(folder, record):
    plan, cfg = read_json(PLAN), read_json(ROOT/'project_config.json')
    protocol = read_json(layout_path(plan['refinement'], root=ROOT))
    rows, _ = load(cfg)
    ids, candidates = check_attribution(folder/'attribution', protocol, plan, {r['sample_id']:r for r in rows})
    cells, summary = crossed_tables(folder/'attribution', folder/'crossed', protocol, plan, ids, candidates)
    check_rows(read_table(folder/'crossed/cell_effects.csv'), cells)
    check_rows(read_table(folder/'crossed/summary.csv'), summary)
    diagonal = read_table(folder/'attribution/permutation_diagnostics.csv')
    extra = read_table(folder/'crossed/additional_permutation_diagnostics.csv')
    expected_pairs = {(s,p) for s in protocol['seeds'] for p in plan['label_permutation_seeds']}
    assert len(diagonal+extra) == len(expected_pairs)
    assert {(int(r['cnn_seed']),int(r['permutation_seed'])) for r in diagonal+extra} == expected_pairs
    assert all(np.isfinite(float(r['r2_true_validation'])) for r in diagonal+extra)
    check_spatial(folder/'spatial', protocol, plan, rows)
    with TemporaryDirectory() as temp:
        transfer(Path(temp))
        expected = read_table(Path(temp)/'paired_rho.csv')
        for row in expected:
            for key in ('zero_rho', 'few_rho', 'delta_rho', 'ci_low', 'ci_high'):
                row[key] = float(row[key])
        check_rows(read_table(folder/'transfer/paired_rho.csv'), expected)
    source_paths = [PLAN, layout_path(plan['refinement'], root=ROOT), ROOT/'project_config.json', layout_path(cfg['samples'], root=ROOT),
                    layout_path(cfg['splits'], root=ROOT), layout_path(cfg['label_transform'], root=ROOT), layout_path(protocol['baseline'], root=ROOT)/'release_manifest.json',
                    layout_path(protocol['output'], root=ROOT)/'grouped/run_manifest.json', layout_path(protocol['output'], root=ROOT)/'transfer_stability/run_manifest.json',
                    layout_path(protocol['output'], root=ROOT)/'transfer_stability/predictions.csv',
                    layout_path(protocol['output'], root=ROOT)/'transfer_stability/target_split.tsv',
                    layout_path(protocol['output'], root=ROOT)/'grouped/paired_contrasts.csv',
                    layout_path(protocol['baseline'], root=ROOT)/'protocol/attribution_val_ids.tsv',
                    ROOT/'requirements.txt', ROOT/'experiments/tests/test_robustness_controls_v1.py']
    source_paths += [layout_path(protocol['output'], root=ROOT)/'attribution_stability'/f's{s}'/'scores.npz' for s in protocol['seeds']]
    source_paths += [ROOT/'experiments/scripts'/f for f in ('attribution_controls.py','crossed_label_controls.py','repeat_spatial_validation.py','benchmark_controls.py','build_robustness_figure.py','verify_robustness_controls.py')]
    source_paths += list((ROOT/'pr02/context87').glob('*.py')) + [ROOT/'models/CNN/pr02_cnn/model.py', ROOT/'pr02/paths.py']
    existing = folder/'verification.json'
    result = dict(partitions=1+len(plan['additional_partition_seeds']), label_permutations=len(plan['label_permutation_seeds']),
                  negative_control_fits=len(expected_pairs),
                  attribution_parents=protocol['attribution_val_n'], historical_source_test_scored=False,
                  inputs={str(p.relative_to(ROOT)):sha(p) for p in sorted(source_paths)},
                  outputs={str(p.relative_to(folder)):sha(p) for p in sorted(folder.rglob('*')) if p.is_file() and p!=existing})
    if record:
        write_json(existing, result)
    else:
        require(read_json(existing) == result,'Input, output, or code hash differs')
    print('Passed: matched controls, spatial splits and paired effects, GC strata, target-domain contrasts and provenance.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=DEST)
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    verify(args.results, args.record)
