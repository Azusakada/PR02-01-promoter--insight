"""Matched-window and label-permutation controls for the fixed attribution cohort."""
from pr02.paths import repo_path as layout_path
import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pr02.context87.data import ROOT, load, read_json, read_table, require, sha, write_table
from pr02.context87.experiment import cnn_predict, metrics, train_network
from pr02.context87.features import encode
from pr02.context87.m4_data_eval import REGIONS, bootstrap
from pr02.context87.research import integrated_gradients

PLAN = ROOT / 'experiments/configs/robustness_controls_v1.json'
DEST = ROOT / 'results/context87/robustness_v1'


@contextmanager
def new_output(path):
    path = Path(path).resolve()
    if path.exists():
        raise FileExistsError(f'Output already exists: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / 'results'
        staged.mkdir()
        yield staged
        staged.rename(path)


def matched_windows(seq, start, end):
    """All closest non-overlapping windows by unordered four-base counts."""
    width = end - start
    candidates = np.array([i for i in range(len(seq)-width+1) if i+width <= start or i >= end])
    target = np.array([seq[start:end].count(b) for b in 'ACGT'])
    counts = np.array([[seq[i:i+width].count(b) for b in 'ACGT'] for i in candidates])
    distance = np.abs(counts-target).sum(axis=1)
    return candidates[distance == distance.min()], int(distance.min())


def top_mass(score, k):
    """Share the final rank equally across tied positions, including a flat score."""
    score = np.abs(score)
    require(np.isfinite(score).all() and 0 < k < len(score), 'Invalid attribution values or k')
    cutoff = np.partition(score, -k)[-k]
    greater, tied = score > cutoff, score == cutoff
    return (greater + tied * ((k - greater.sum()) / tied.sum())) / k


def shuffled_scores(cfg, rows, transform, ids, cnn_seed, perm_seed, steps):
    # Independent within-subset permutations keep the early stopping labels under the null.
    rows = [r for r in rows if r['split'] in ('train', 'val')]
    sets = np.array([r['split'] for r in rows])
    original = np.array([float(r['target_log10']) for r in rows])
    shuffled = original.copy()
    rng = np.random.default_rng(perm_seed)
    for subset in ('train', 'val'):
        mask = sets == subset
        shuffled[mask] = rng.permutation(original[mask])
    low = transform['min_log10']
    span = transform['max_log10'] - low
    sequences = [r['sequence'] for r in rows]
    x = encode(sequences, 87)
    model, history = train_network(dict(cfg, seed=cnn_seed), x, (shuffled-low)/span,
                                   sets == 'train', sets == 'val')
    val = sets == 'val'
    pred = low + span * cnn_predict(model, x[val])
    diagnostics = dict(cnn_seed=cnn_seed, permutation_seed=perm_seed, epochs=len(history),
                       r2_true_validation=metrics(original[val], pred)['r2_log10'],
                       rho_true_validation=metrics(original[val], pred)['spearman'])
    from pr02_cnn.model import Log10Predictor
    predictor = Log10Predictor(model, transform).eval()
    lookup = {r['sample_id']: i for i, r in enumerate(rows)}
    indices = [lookup[sid] for sid in ids]
    parents = x[indices]
    ig, error = integrated_gradients(predictor, parents, steps)
    diagnostics['max_ig_completeness_error'] = float(np.max(np.abs(error)))
    # The ISM statistic is the average absolute model change at each position.
    # Only unsigned sensitivity is retained for the negative control.
    wild = cnn_predict(predictor, parents)
    ism = []
    for i, base in enumerate(parents):
        positions = np.arange(base.shape[1])
        reference = base.argmax(axis=0)
        variants = np.repeat(base[None], 3*len(positions), axis=0)
        p = np.repeat(positions, 3)
        alt = (np.repeat(reference, 3) + np.tile([1, 2, 3], len(positions))) % 4
        variants[np.arange(len(p)), reference[p], p] = 0
        variants[np.arange(len(p)), alt, p] = 1
        changes = cnn_predict(predictor, variants) - wild[i]
        ism.append(np.abs(changes.reshape(-1, 3)).mean(axis=1))
    return dict(ig=ig, ism=np.array(ism)), diagnostics


def parent_results(ids, scores, candidates, bounds, ks, seed, condition):
    start, end = bounds
    width = end-start
    records = []
    for method, matrix in scores.items():
        require(matrix.shape == (len(ids), 87), 'Wrong score dimensions')
        for sid, score, (windows, distance) in zip(ids, matrix, candidates):
            for k in ks:
                mass = top_mass(score, k)
                hits = np.convolve(mass, np.ones(width), mode='valid')
                observed = float(hits[start])
                control = float(hits[windows].mean())
                records.append(dict(sample_id=sid, cnn_seed=seed, condition=condition, method=method,
                                    top_k=k, count_distance=distance, target=observed,
                                    matched=control, excess=observed-control))
    return records


def summarize(records, ids, protocol):
    """Pair real and null within the same parent and seed; resample parents."""
    from collections import defaultdict
    effects = defaultdict(list)
    for row in records:
        key = (row['method'], row['top_k'], row['condition'], row['sample_id'])
        effects[key].append((row['cnn_seed'], row['excess']))
    output = []
    for method, k in sorted({key[:2] for key in effects}):
        def matrix(condition):
            pairs = [sorted(effects[method, k, condition, sid]) for sid in ids]
            require(all([s for s, _ in group] == protocol['seeds'] for group in pairs), 'Missing CNN seed')
            return np.array([[e for _, e in group] for group in pairs])
        real, null = matrix('observed'), matrix('permuted')
        for label, value in [('observed', real), ('permuted', null), ('paired_difference', real-null)]:
            per_parent = value.mean(axis=1)
            low, high = bootstrap(per_parent, protocol=protocol)
            means = value.mean(axis=0)
            output.append(dict(method=method, top_k=k, contrast=label, parents=len(ids),
                               mean=float(per_parent.mean()), ci_low=low, ci_high=high,
                               min_seed=float(min(means)), max_seed=float(max(means))))
    return output


def run(output):
    plan = read_json(PLAN)
    protocol = read_json(layout_path(plan['refinement'], root=ROOT))
    cfg = read_json(ROOT / 'project_config.json')
    rows, transform = load(cfg)
    base = layout_path(protocol['baseline'], root=ROOT) / 'protocol'
    ids = [r['sample_id'] for r in read_table(base / 'attribution_val_ids.tsv')]
    val = {r['sample_id']: r for r in rows if r['split'] == 'val'}
    require(len(ids) == len(set(ids)) == protocol['attribution_val_n'], 'Parent ID mismatch')
    bounds = REGIONS[plan['matched_region']]
    candidates = [matched_windows(val[sid]['sequence'], *bounds) for sid in ids]
    write_table(output/'window_matches.tsv', [
        dict(sample_id=sid, count_distance=dist, n_windows=len(starts), starts_0based=','.join(map(str, starts)))
        for sid, (starts, dist) in zip(ids, candidates)])
    records, diagnostics = [], []
    ks = [plan['primary_top_k'], plan['sensitivity_top_k']]
    for seed, perm in zip(protocol['seeds'], plan['label_permutation_seeds'], strict=True):
        print(f'Attribution control CNN seed={seed}, permutation={perm}', flush=True)
        folder = layout_path(protocol['output'], root=ROOT) / 'attribution_stability' / f's{seed}'
        require(sha(folder/'scores.npz') == read_json(folder/'run_manifest.json')['artifacts']['scores.npz'],
                'Published attribution source changed')
        with np.load(folder/'scores.npz', allow_pickle=False) as data:
            require(data['sample_ids'].tolist() == ids, 'Different attribution cohort')
            observed = {m: data[m] for m in ['ig', 'ism']}
        null, checks = shuffled_scores(cfg, rows, transform, ids, seed, perm, protocol['ig_steps'])
        np.savez_compressed(output/f'permuted_s{seed}.npz', sample_ids=ids, **null)
        diagnostics.append(checks)
        for label, scores in [('observed', observed), ('permuted', null)]:
            records.extend(parent_results(ids, scores, candidates, bounds, ks, seed, label))
    write_table(output/'parent_effects.csv', records)
    write_table(output/'summary.csv', summarize(records, ids, protocol))
    write_table(output/'permutation_diagnostics.csv', diagnostics)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST/'attribution')
    with new_output(parser.parse_args().output) as out:
        run(out)
