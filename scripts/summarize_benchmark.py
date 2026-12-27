"""Consolidate verified decisions and extract loss curves from locally trained checkpoints."""

from prepare_benchmark import WORK, RESULT, RAW
from run_alignment import files
from check_alignment import split_rows
from evaluate_benchmark import table
import numpy as np
import pandas as pd
import torch
import sys
import re


def summarize_training(base):
    folder = sorted((base / "alignment").glob("run-*"))[-1] / "checkpoints"
    best, final = [
        torch.load(folder / f"{x}_model.pt", map_location="cpu", weights_only=True)
        for x in ("best", "final")
    ]
    n = best["epoch"] + 1
    curve = pd.DataFrame(
        {k: final[k] for k in ("train_losses", "val_losses", "val_top1_accs", "val_top5_accs")}
    )
    assert len(curve) == 300 and np.isfinite(curve).all().all()
    assert best["val_loss"] == curve.val_losses.min() and n == curve.val_losses.idxmin() + 1
    curve.insert(0, "epoch", np.arange(1, 301))
    name = str(base.relative_to(WORK))
    curve.insert(0, "fold", name)
    data = pd.read_parquet(files(base, "train")[0], columns=["dataset_name", "desc"])
    missing = data.desc.isna().sum()
    data.desc = data.desc.fillna("")
    tr, va = split_rows(data, 42, 0.8)
    log = (base / "training.log").read_text()
    for label, d in (("Train", tr), ("Val", va)):
        assert int(re.search(label + r" samples: (\d+)", log)[1]) == len(d)
    assert sum(t.numel() for t in best["model_state_dict"].values()) == 4726272
    summary = dict(
        fold=name,
        history=data.dataset_name.nunique(),
        segments=len(data),
        missing_text=missing,
        text_groups=data.desc.nunique(),
        train=len(tr),
        validation=len(va),
        series_in_both=len(set(tr.dataset_name) & set(va.dataset_name)),
        best_epoch=n,
        first_val_loss=curve.val_losses.iloc[0],
        best_val_loss=best["val_loss"],
        best_text_top1=best["val_top1_acc"],
        train_seconds=float((base / "seconds.txt").read_text()),
    )
    return summary, curve


def summarize(scope):
    bases = sorted((WORK / scope).glob("OOD_*")) if scope in ("fixed", "ood") else [WORK / scope]
    assert len(bases) == (9 if scope in ("fixed", "ood") else 1)
    dest = RESULT / scope
    dest.mkdir(exist_ok=True, parents=True)
    summaries, curves = zip(*(summarize_training(base) for base in bases))
    pd.DataFrame(summaries).to_csv(dest / "training.csv", index=False)
    pd.concat(curves).to_csv(dest / "losses.csv", index=False, float_format="%.8g")
    frames = []
    times = []
    test = table(RAW / "VUS/test.csv")
    allseries = pd.concat([table(RAW / "VUS/train.csv"), test])
    expected = set(allseries.index if scope == "ood" else test.index)
    if scope == "pilot":
        expected = {q for q in expected if q.startswith("023_")}
    for mode in ("chronos", "alignment"):
        root = WORK / "evaluation" / mode
        parts = []
        for base in bases:
            out = root / base.relative_to(WORK).parent / base.name.lower()
            df = pd.read_csv(out / "verified.csv", dtype={"neighbors": str})
            assert df["mode"].eq(mode).all()
            parts.append(df)
            times.append(
                dict(
                    fold=base.name,
                    mode=mode,
                    evaluation_seconds=float((out / "seconds.txt").read_text()),
                )
            )
        full = pd.concat(parts)
        assert set(full["query"]) == expected and full.k.between(1, 10).all()
        assert len(full) == len(expected) * 10 and not full.duplicated(["query", "k"]).any()
        if scope == "ood":
            ev = pd.read_csv(root / "ood/ood_all_k_sweep_evaluation.csv")
            assert ev.N_series.eq(870).all()
            np.testing.assert_allclose(ev.Mean_VUS_PR, full.groupby("k").vus.mean())
        frames.append(full)
    both = pd.concat(frames)
    pd.DataFrame(times).to_csv(dest / "evaluation_time.csv", index=False)

    def scores(keys):
        return both.groupby(keys, as_index=False).agg(
            queries=("vus", "size"),
            mean_vus_pr=("vus", "mean"),
            oracle=("oracle", "mean"),
            missing_as_zero=("missing", "sum"),
            avg_neighbors=("used", "mean"),
        )

    sweep = scores(["mode", "k"])
    sweep.to_csv(dest / "sweep.csv", index=False)
    bydom = scores(["mode", "domain", "k"])
    bydom[bydom.k.eq(6)].to_csv(dest / "domains.csv", index=False)
    detail = both[both.k.eq(6)].sort_values(["query", "mode"])
    detail.to_csv(dest / "decisions.csv", index=False)
    paired = detail.pivot(index="query", columns="mode", values=["vus", "detector"])
    delta = paired.vus.alignment.astype(float) - paired.vus.chronos.astype(float)
    changes = dict(
        queries=len(delta),
        changed=int((paired.detector.alignment != paired.detector.chronos).sum()),
        better=int((delta > 0).sum()),
        equal=int((delta == 0).sum()),
        worse=int((delta < 0).sum()),
        mean_delta=delta.mean(),
    )
    pd.DataFrame([changes]).to_csv(dest / "paired.csv", index=False)
    print(scope, sweep[sweep.k.eq(6)].to_string(index=False), changes, flush=True)
    if scope == "ood":
        sub = both[both["query"].isin(test.index)]
        sub.groupby(["mode", "k"]).vus.agg(["size", "mean"]).to_csv(dest / "original_test_only.csv")
    if scope != "pilot":
        # Reference baselines computed from released tables, separate from the selector.
        truth = allseries.loc[sorted(expected)]
        global_best = allseries.mean().idxmax()
        refs = {
            "oracle": truth.max(axis=1).mean(),
            "global_best_" + global_best: truth[global_best].fillna(0).mean(),
            "uniform_random_expectation": truth.fillna(0).to_numpy().mean(),
        }
        pd.Series(refs, name="mean_vus_pr").to_csv(dest / "references.csv")
        truth.fillna(0).mean().sort_values(ascending=False).rename("mean_vus_pr").to_csv(
            dest / "detectors.csv"
        )


if __name__ == "__main__":
    for name in sys.argv[1:] or ("pilot", "id", "fixed", "ood"):
        summarize(name)
