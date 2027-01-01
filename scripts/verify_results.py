"""Audit the recorded experiment without retraining or downloading images."""
import argparse
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile
from shutil import copytree

import numpy as np
import pandas as pd

from archives import ROOT, check, digest, records, require

R = ROOT / "results"
sys.path.insert(0, str(R / "code"))
import apc_guard
import discovery

NAMES = {
    "riva": ["ASC-H", "ASC-US", "SCC", "ENDO", "HSIL", "LSIL", "NILM"],
    "apc": ["ASC-H", "ASC-US", "HSIL", "LSIL", "NILM", "SCC"],
    "sip": ["Dyskeratotic", "Koilocytotic", "Metaplastic", "Parabasal", "Superficial-Intermediate"],
}
NORMAL = {"riva": [3, 6], "apc": [4], "sip": [2, 3, 4]}
DATASETS = {"riva": "RIVA", "apc": "APCData", "sip": "SIPaKMeD"}


def audit():
    check()
    manifest = records(R / "manifest.csv")
    require(len(manifest) == 474, "Incorrect results manifest length")
    for item in manifest:
        data = (R / item["file"]).read_bytes()
        require(len(data) == int(item["bytes"]) and digest(data) == item["sha256"], item["file"])
    require((R / "status.txt").read_text().strip() == "COMPLETE", "Run was incomplete")
    ledger = pd.read_csv(R / "results_ledger.csv")
    require(len(ledger) == ledger.id.nunique() == 1270, "Unexpected ledger")
    experiments = set(pd.read_csv(R / "experiments.csv").experiment)
    require(experiments == {f"E{i}" for i in range(28)}, "Experiment IDs")
    # The run lists E2 in the catalogue but records the reader alongside the E6 results.
    require(set(ledger.experiment) == experiments - {"E2"}, "Ledger coverage")
    manuscript = ROOT / "paper"
    require((manuscript / "CytoMenu_IEEE_Article.pdf").read_bytes().startswith(b"%PDF-"), "Article PDF")
    with ZipFile(manuscript / "CytoMenu_IEEE_Article_Source.zip") as source:
        require(source.testzip() is None, "Manuscript source ZIP")
        require(b"https://github.com/drawmebaaz/CytoMenu" in source.read("main.tex"), "Repository URL")
        require(b"Controlling Contextual Interference" in source.read("main.tex"), "Manuscript title")
        for entry in ("IEEEtran.cls", "references.tex", "audit/check_scores.py", "audit/checked_scores.json"):
            require(entry in source.namelist(), entry)
    # The notebook validator writes its audit CSV. Run it in a temporary copy.
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work) / "run"
        copytree(R, temp)
        locked = apc_guard.load()
        require(apc_guard.digest(locked) == (R / "apc_v3_digest.txt").read_text().strip(), "APC split")
        discovery.validate(temp, locked)
        pd.testing.assert_frame_equal(pd.read_csv(temp / "prediction_audit.csv"),
                                      pd.read_csv(R / "prediction_audit.csv"))


def reader(dataset, cohort):
    predictions = []
    for seed in (42, 137, 2026):
        logits = np.empty((len(cohort), len(NAMES[dataset])), dtype=float)
        for k in range(3):
            mask = cohort.fold == k
            with np.load(R / dataset / f"reader_{k}_{seed}.npz", allow_pickle=False) as arr:
                np.testing.assert_array_equal(arr["keys"], cohort.key[mask].to_numpy())
                logits[mask] = arr["z"]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        predictions.append(exp / exp.sum(axis=1, keepdims=True))
    return np.mean(predictions, axis=0)


def interval(delta, groups):
    unit = pd.factorize(groups)[0]
    size = np.bincount(unit)
    n = len(size)
    draws = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=5000)
    means = 100 * (draws @ np.bincount(unit, weights=delta)) / (draws @ size)
    return np.percentile(means, [2.5, 97.5])


def score(dataset, cohort, title, name, expected, ensemble=None):
    with np.load(R / f"final_{name}.npz", allow_pickle=False) as arr:
        y, p, q = arr["y"], arr["reader"], arr["cytomenu"]
        np.testing.assert_array_equal(y, cohort.y)
        for field, values in (("photo", cohort.group), ("unit", cohort.patient)):
            np.testing.assert_array_equal(arr[field], pd.factorize(values)[0])
        if "fold" in arr:
            np.testing.assert_array_equal(arr["fold"], cohort.fold)
    if ensemble is not None:
        np.testing.assert_allclose(p, ensemble, atol=1e-10)
    for probs in (p, q):
        require(np.isfinite(probs).all() and probs.min() >= 0, name)
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=1e-8)
    a, b = p.argmax(axis=1), q.argmax(axis=1)
    normal = NORMAL[dataset]
    np.testing.assert_array_equal(np.isin(a, normal), np.isin(b, normal))
    hit, final = (a == y), (b == y)
    delta = final.astype(int) - hit.astype(int)
    ci = interval(delta, cohort.patient)
    observed = (len(y), hit.sum(), final.sum(), (a != b).sum(), (delta > 0).sum(),
                (delta < 0).sum(), *np.round(ci, 2))
    require(observed == expected, f"{title} unexpected values {observed}")
    print(f"{title}  {100*hit.mean():.2f}% -> {100*final.mean():.2f}%  "
          f"{100*delta.mean():+.2f} pp [{ci[0]:+.2f}, {ci[1]:+.2f}]  0 side changes")
    row = dict(comparison=title, cells=len(y), reader_correct=hit.sum(), final_correct=final.sum(),
               changed=(a != b).sum(), corrected=(delta > 0).sum(), broken=(delta < 0).sum(),
               changed_still_wrong=((a != b) & ~hit & ~final).sum(), net=delta.sum(),
               side_changes=0, abnormal_called_normal=(~np.isin(y, normal) & np.isin(b, normal)).sum(),
               reader_pct=100*hit.mean(), final_pct=100*final.mean(), gain_pp=100*delta.mean(),
               ci_low_pp=ci[0], ci_high_pp=ci[1])
    return row, b


def cell_checks(d, t, pred, before):
    labels = np.array(NAMES[d])
    ex = pd.read_csv(R / "explain" / f"every_cell_{d}.csv")
    idx = pd.Index(t.key).get_indexer(ex.cell)
    require((idx >= 0).all() and ex.cell.is_unique, "Unknown or duplicate explanation")
    require(len(idx) == {"riva": 6048, "apc": 3579, "sip": 3652}[d], d)
    np.testing.assert_array_equal(ex.answer, labels[pred[idx]])
    np.testing.assert_array_equal(ex.cell_alone, labels[before[idx]])
    np.testing.assert_array_equal(ex.label, labels[t.y.to_numpy()[idx]])
    pairs = pd.read_csv(R / "explain" / f"look_alikes_{d}.csv")
    left, right = (pairs[c].to_numpy(int) for c in ("a", "b"))
    folds = t.fold.to_numpy()
    cross = folds[left] != folds[right]
    flagged = np.unique(np.r_[left[cross], right[cross]])
    keep = ~np.isin(np.arange(len(t)), flagged)
    right_count = int((pred[keep] == t.y.to_numpy()[keep]).sum())
    counts = (len(flagged), int(keep.sum()), right_count)
    require(counts == {"riva": (0, 15215, 10844), "apc": (17, 3562, 2628),
                       "sip": (241, 3411, 3301)}[d], f"{d} look-alike counts")
    return dict(dataset=DATASETS[d], model="Reader" if d == "sip" else "CytoMenu",
                flagged=counts[0], remaining=counts[1], correct=right_count,
                accuracy_pct=100*right_count/counts[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="Write the two summary CSVs to a separate directory")
    args = parser.parse_args()
    audit()
    comparisons, filtered = [], []
    for d, title in DATASETS.items():
        t = pd.read_csv(R / d / ("cohort.csv" if d == "sip" else "mixed_cohort.csv"))
        t = t[t.fold >= 0].reset_index(drop=True)
        p = reader(d, t)
        if d == "sip":
            predicted = p.argmax(axis=1)
            require(len(t) == 3652 and (predicted == t.y).sum() == 3541, "SIPaKMeD reader")
            print(f"{title}  reader only  {100*(predicted == t.y).mean():.2f}%")
        else:
            expected = {"riva": (15215, 10787, 10844, 897, 260, 203, -0.21, 0.98),
                        "apc": (3579, 2614, 2645, 327, 100, 69, -0.25, 2.15)}
            row, predicted = score(d, t, title, d, expected[d], p)
            comparisons.append(row)
        filtered.append(cell_checks(d, t, predicted, p.argmax(axis=1)))
        # Check every published baseline against its archived per-dataset table.
        for method in discovery.BASES:
            labels = np.empty(len(t), dtype=int)
            for k in range(3):
                with np.load(R / d / f"paper_{method}_{k}.npz", allow_pickle=False) as arr:
                    labels[t.fold == k] = arr["label"]
            saved = pd.read_csv(R / "runs" / f"{method}_results.csv")
            accuracy = saved.accuracy.iloc[{"riva": 0, "apc": 1, "sip": 3}[d]]
            require(round(100 * (labels == t.y).mean(), 2) == accuracy, f"{d} {method}")
    for d, name, title, expected in (
        ("riva", "small", "RIVA small reader", (15215, 10120, 10487, 1840, 623, 256, 1.21, 3.93)),
        ("apc", "riva_to_apc", "RIVA to APCData", (3579, 2365, 2379, 160, 53, 39, -0.30, 1.24)),
    ):
        cohort = pd.read_csv(R / d / "mixed_cohort.csv")
        comparisons.append(score(d, cohort, title, name, expected)[0])
    for name, rows in (("changes", comparisons), ("similarity", filtered)):
        csv = pd.DataFrame(rows).to_csv(index=False, float_format="%.2f", lineterminator="\n")
        if args.export:
            args.export.mkdir(exist_ok=True, parents=True)
            (args.export / f"{name}.csv").write_bytes(csv.encode())
        else:
            require(csv == (R / "summary" / f"{name}.csv").read_text(), name)
    print("PASS  Ledger, predictions, explanations, split checks, baselines and summaries verified.")


if __name__ == "__main__":
    main()
