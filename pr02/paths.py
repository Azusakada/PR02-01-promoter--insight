"""Resolve repository-relative paths recorded before or after the layout change."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_RELOCATED = {
    'CNN': 'models/CNN',
    'KNN': 'models/KNN',
    'Ridge': 'models/Ridge',
    'thermo': 'models/thermo',
    'contracts': 'preprocessing/contracts',
    'analysis_m2m3': 'experiments/analysis_m2m3',
    'configs': 'experiments/configs',
    'scripts': 'experiments/scripts',
    'tests': 'experiments/tests',
    'reports': 'results/reports',
    'runs': 'results/runs',
    'history': 'results/history',
}


def repo_path(value, *, root=ROOT):
    path = Path(value)
    if path.is_absolute():
        return path
    parts = path.parts
    if parts and parts[0] in _RELOCATED:
        return root.joinpath(_RELOCATED[parts[0]], *parts[1:])
    return root / path


def relocated_hashes(hashes):
    """Compare historical and current manifest keys using current paths."""
    return {repo_path(name).relative_to(ROOT).as_posix(): digest
            for name, digest in hashes.items()}
