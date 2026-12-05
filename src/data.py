"""Load the preserved strict-split and fixed-candidate artifacts."""
import numpy as np
import json
from pathlib import Path

def load_artifacts(project_dir):
    project_dir=Path(project_dir)
    with np.load(project_dir/'research/strict_split/strict_chronological_split.npz') as split:
        train=split['train'].copy(); val=split['validation'].copy(); test=split['test'].copy()
    with np.load(project_dir/'research/baselines/validation_candidates.npz') as fixed:
        users=fixed['users'].copy(); candidates=fixed['candidates'].copy()
    with (project_dir/'baselines/id_mappings.json').open() as f: mapping=json.load(f)
    assert train.shape==(41644,3) and val.shape==(5285,3) and test.shape==(5315,3)
    assert candidates.shape==(5285,100)
    return train,val,test,users,candidates,mapping
