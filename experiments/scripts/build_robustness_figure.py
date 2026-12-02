"""Draw paired effect sizes from the published robustness tables."""
from pr02.paths import repo_path as layout_path
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from pr02.context87.data import ROOT, read_json, read_table


def draw(results, output):
    protocol = read_json(ROOT/'experiments/configs/robustness_controls_v1.json')
    base = read_json(layout_path(protocol['refinement'], root=ROOT))
    seeds = [base['group_split_seed'], *protocol['additional_partition_seeds']]
    scores = read_table(results/'spatial/paired_r2.csv')
    regions = read_table(results/'crossed/summary.csv')
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.4, 3.6), layout='constrained')
    colors = ['#18677B', '#AE5933']

    def series(ax, records, key, y, label, color, marker):
        center = np.array([float(r[key]) for r in records])
        low = np.array([float(r['ci_low']) for r in records])
        high = np.array([float(r['ci_high']) for r in records])
        ax.errorbar(center, y, xerr=[center-low, high-center], label=label, fmt=marker,
                    color=color, capsize=3, markersize=5, linewidth=1.5)
    for index, (ref, label) in enumerate([('kmer_ridge','vs. k-mer Ridge'), ('cnn','vs. CNN')]):
        records = [next(r for r in scores if int(r['split_seed'])==s and r['first']=='A1' and r['reference']==ref) for s in seeds]
        series(left, records, 'delta_r2', np.arange(len(seeds))+(index-.5)*.23, label, colors[index], ['o','s'][index])
    left.set_yticks(range(len(seeds)), ['Original']+[f'Repeat {i}' for i in range(1,len(seeds))])
    left.set_title('Spatial validation', loc='left', fontweight='bold')
    left.set_xlabel('Fusion model advantage (difference in R²)')
    for index,(cohort,label) in enumerate([('all','All parents'),('exact','Exact composition matches')]):
        records = [next(r for r in regions if r['method']==m and r['cohort']==cohort and int(r['top_k'])==protocol['primary_top_k']) for m in ('ig','ism')]
        series(right, records, 'mean', np.arange(2)+(index-.5)*.16, label, colors[index], ['o','s'][index])
    right.set_yticks(range(2), ['IG','ISM'])
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.set_title('−10 region attribution', loc='left', fontweight='bold')
    right.set_xlabel('Real − shuffled labels (Top-5 hit share)')
    for ax in (left,right):
        ax.axvline(0, linewidth=1, linestyle='--', color='#60666A')
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E4E8EA', linewidth=.7)
        ax.spines[['top','right','left']].set_visible(False)
        ax.margins(y=.25)
        ax.invert_yaxis()
        ax.legend(loc='upper left', bbox_to_anchor=(0,-.24), frameon=False, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'results/context87/robustness_v1')
    parser.add_argument('--output', type=Path, default=ROOT/'results/reports/figures/robustness_controls.png')
    args = parser.parse_args()
    draw(args.results, args.output)
