"""Check label shuffles independently of CNN initialization and exact window matches."""
from pr02.paths import repo_path as layout_path
import argparse
import itertools
from pathlib import Path

import numpy as np

from pr02.context87.data import ROOT, load, read_json, read_table, require, write_table
from pr02.context87.m4_data_eval import REGIONS, bootstrap
from experiments.scripts.attribution_controls import (DEST, PLAN, matched_windows, new_output,
                                          parent_results, shuffled_scores)


def load_scores(path, ids):
    with np.load(path, allow_pickle=False) as data:
        require(data['sample_ids'].tolist() == ids, 'Negative-control parent order differs')
        return {method: data[method] for method in ('ig','ism')}


def crossed_tables(primary, output, protocol, plan, ids, candidates):
    ks = [plan['primary_top_k'], plan['sensitivity_top_k']]
    bounds = REGIONS[plan['matched_region']]
    seeds, permutations = protocol['seeds'], plan['label_permutation_seeds']
    exact = np.array([distance == 0 for _, distance in candidates])
    require(exact.any(), 'No exact composition matches')

    def effects(scores, seed):
        records = parent_results(ids, scores, candidates, bounds, ks, seed, '')
        return {(method,k): np.array([r['excess'] for r in records if r['method']==method and r['top_k']==k])
                for method,k in itertools.product(('ig','ism'), ks)}

    cells, summaries = [], []
    contrasts = {}
    for i, seed in enumerate(seeds):
        true_path = layout_path(protocol['output'], root=ROOT)/'attribution_stability'/f's{seed}'/'scores.npz'
        observed = effects(load_scores(true_path, ids), seed)
        for perm in permutations:
            path = primary/f'permuted_s{seed}.npz' if perm == permutations[i] else output/f's{seed}_p{perm}.npz'
            shuffled = effects(load_scores(path, ids), seed)
            for method, k in observed:
                contrast = observed[method,k] - shuffled[method,k]
                contrasts[seed,perm,method,k] = contrast
                for name, mask in [('all',np.ones(len(ids), bool)), ('exact',exact)]:
                    cells.append(dict(cohort=name, parents=int(mask.sum()), cnn_seed=seed, permutation_seed=perm,
                                      method=method, top_k=k, observed=observed[method,k][mask].mean(),
                                      shuffled=shuffled[method,k][mask].mean(), difference=contrast[mask].mean()))
    for method,k in itertools.product(('ig','ism'),ks):
        matrix = np.array([contrasts[s,p,method,k] for s,p in itertools.product(seeds, permutations)])
        for name, mask in [('all',np.ones(len(ids), bool)), ('exact',exact)]:
            per_parent = matrix[:,mask].mean(axis=0)
            lo, hi = bootstrap(per_parent, protocol=protocol)
            cell_means = matrix[:,mask].mean(axis=1)
            summaries.append(dict(cohort=name, parents=int(mask.sum()), method=method, top_k=k,
                                  mean=per_parent.mean(), ci_low=lo, ci_high=hi, cells=len(matrix),
                                  positive_cells=int((cell_means > 0).sum()), min_cell=cell_means.min(),
                                  max_cell=cell_means.max()))
    return cells, summaries


def run(primary, output):
    plan = read_json(PLAN)
    protocol = read_json(layout_path(plan['refinement'], root=ROOT))
    cfg = read_json(ROOT/'project_config.json')
    rows, transform = load(cfg)
    parents = {r['sample_id']:r['sequence'] for r in rows if r['split']=='val'}
    ids = [r['sample_id'] for r in read_table(layout_path(protocol['baseline'], root=ROOT)/'protocol/attribution_val_ids.tsv')]
    candidates = [matched_windows(parents[s], *REGIONS[plan['matched_region']]) for s in ids]
    diagnostics = []
    for i, seed in enumerate(protocol['seeds']):
        for j, perm in enumerate(plan['label_permutation_seeds']):
            if i == j:
                continue
            print(f'Crossed negative control: seed={seed}, permutation={perm}', flush=True)
            scores, checks = shuffled_scores(cfg, rows, transform, ids, seed, perm, protocol['ig_steps'])
            np.savez_compressed(output/f's{seed}_p{perm}.npz', sample_ids=ids, **scores)
            diagnostics.append(checks)
    write_table(output/'additional_permutation_diagnostics.csv', diagnostics)
    cell, summary = crossed_tables(primary, output, protocol, plan, ids, candidates)
    write_table(output/'cell_effects.csv', cell)
    write_table(output/'summary.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', type=Path, default=DEST/'attribution')
    parser.add_argument('--output', type=Path, default=DEST/'crossed')
    args = parser.parse_args()
    with new_output(args.output) as out:
        run(args.primary, out)
