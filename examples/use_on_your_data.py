"""Inspect a real held-out APCData fold or refit its contextual stage with --fit.

For a new collection, call refine() with out-of-fold reader probabilities for
training, class indices, and one photograph ID per row. Keep entire groups
apart between training and evaluation. A normal class index is dataset specific.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "code"))


def refine(p_train, y_train, photo_train, p_test, photo_test, normal):
    """Return conditional refinements from a fitted CytoMenu model."""
    from cytomenu import CytoMenu

    model = CytoMenu(normal=list(normal), K=p_train.shape[1])
    model.fit(p_train, np.asarray(y_train, dtype=np.int64), np.asarray(photo_train))
    return model.predict(p_test, np.asarray(photo_test))


def load_fold(k):
    with (RESULTS / "apc/mixed_cohort.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = np.array([r["key"] for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    groups = np.array([r["patient"] for r in rows])  # filename proxies
    train, test = fold != k, fold == k
    if set(groups[train]) & set(groups[test]):
        raise ValueError("Overlapping APCData groups")
    with np.load(RESULTS / "final_apc.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(fold, data["fold"])
        p, reference, y, photo = (data[n] for n in ("reader", "cytomenu", "y", "photo"))
    # The inner readers excluded the outer test fold. Their predictions are
    # aligned with the original cohort, including when the folds interleave.
    training = np.zeros_like(p)
    for j, f in enumerate(sorted(set(fold[train]))):
        with np.load(RESULTS / f"apcnest{k}/reader_{j}_42.npz", allow_pickle=False) as inner:
            np.testing.assert_array_equal(inner["keys"], keys[fold == f])
            z = inner["z"].astype(float)
            exp = np.exp(z - z.max(axis=1, keepdims=True))
            training[fold == f] = exp / exp.sum(axis=1, keepdims=True)
    return training[train], y[train], photo[train], p[test], photo[test], y[test], reference[test]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=[0, 1, 2], default=0)
    parser.add_argument("--fit", action="store_true", help="Refit on CPU with PyTorch and SciPy")
    args = parser.parse_args()
    p_train, y_train, photo_train, p, photo, y, saved = load_fold(args.fold)
    normal = [4]  # APCData NILM
    if args.fit:
        import torch
        torch.set_num_threads(2)
        q = refine(p_train, y_train, photo_train, p, photo, normal)
        print("Refit agreement with saved classes: {:.2%}".format(
            (q.argmax(1) == saved.argmax(1)).mean()))
    else:
        q = saved
    before, after = p.argmax(1), q.argmax(1)
    np.testing.assert_array_equal(np.isin(before, normal), np.isin(after, normal))
    print(f"APCData fold {args.fold} | {len(y)} cells | {'refitted' if args.fit else 'saved'} predictions")
    print(f"Reader {(before == y).mean():.2%} | CytoMenu {(after == y).mean():.2%}")
    print(f"Class changes {(before != after).sum()} | Normal/abnormal changes 0")


if __name__ == "__main__":
    main()
