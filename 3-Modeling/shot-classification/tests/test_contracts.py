"""Cheap checks of the rules this project must not break. Run:  python tests/test_contracts.py
(also works with pytest if installed). Does not need the video clips; the data test is skipped if labels are absent."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shots.config import find_data_dir, load_config
from shots.data import LEAK_COLUMNS
from shots.metrics import prior_correct, topk_pred


def test_frame_window_stops_before_leakage_cutoff():
    f = load_config()["features"]
    ts = np.linspace(f["t_start_s"], 10.0 - f["leak_cutoff_s"], f["n_frames"])
    assert ts.max() <= 8.5 + 1e-9 and ts.min() >= 0


def test_geometry_inputs_exclude_outcome_columns():
    g = load_config()["geometry_inputs"]
    cols = set(g["numeric"] + g["boolean"] + g["categorical"])
    assert not (cols & LEAK_COLUMNS), cols & LEAK_COLUMNS


def test_prior_correction_is_monotone():
    p = np.linspace(0.01, 0.99, 50)
    assert (np.diff(prior_correct(p, 0.14)) > 0).all()


def test_prevalence_threshold_flags_expected_share():
    s = np.random.default_rng(0).random(200)
    assert topk_pred(s, 0.14).sum() == round(0.14 * 200)
    assert topk_pred(np.ones(10), 0.14).sum() == 0          # constant scores predict nothing


def test_no_match_in_both_train_and_test():
    try:
        from shots.data import load_shot_data
        sd = load_shot_data(verbose=False)
    except FileNotFoundError:
        print("skipped: data not available")
        return
    for tr, te in sd.folds:
        assert set(sd.groups[tr]).isdisjoint(sd.groups[te])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
