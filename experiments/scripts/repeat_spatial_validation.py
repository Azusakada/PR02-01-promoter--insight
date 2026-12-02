"""Refit the published grouped benchmark on further fixed partitions."""
from pr02.paths import repo_path as layout_path
import argparse
from pathlib import Path

from filelock import FileLock

from pr02.context87.data import ROOT, read_json, require, write_json
from pr02.context87.m4_data_eval import completed
from pr02.context87.m4_grouped_validation import run

PLAN = ROOT / 'experiments/configs/robustness_controls_v1.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('runs/repeated_spatial_v1'))
    args = parser.parse_args()
    cache = (layout_path(args.cache, root=ROOT)).resolve()
    require(cache.is_relative_to((ROOT / 'results/runs').resolve()) and cache != ROOT / 'results/runs',
            'Choose a cache directory under runs/')
    plan = read_json(PLAN)
    original = read_json(layout_path(plan['refinement'], root=ROOT))
    cfg = read_json(ROOT / 'project_config.json')
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / '.training.lock'):
        for seed in plan['additional_partition_seeds']:
            folder = cache / f's{seed}'
            print(f'Grouped partition {seed}', flush=True)
            protocol = dict(original, output=folder.relative_to(ROOT).as_posix(), group_split_seed=seed)
            path = folder / 'protocol/protocol.json'
            if path.exists():
                require(read_json(path) == protocol, 'Cached partition protocol differs')
            else:
                write_json(path, protocol)
            directory = run(cfg, protocol)
            require(completed(directory, cfg, protocol), 'Partition verification failed')



if __name__ == '__main__':
    main()
