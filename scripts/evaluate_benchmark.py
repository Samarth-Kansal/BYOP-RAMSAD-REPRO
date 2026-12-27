"""Run upstream retrieval and selection. Cross-check every winner from the historical scores."""

import argparse
import time
import sys
import subprocess
import re
import pandas as pd
import numpy as np
from prepare_benchmark import WORK, UP, TS
from run_alignment import files
from ramsad import retrieve, select


def domain(name):
    return re.search(r"_id_\d+_([^_]+)_tr_", name)[1].lower()


def table(path):
    df = pd.read_csv(path)
    df.file = df.file.map(select.normalize_ts_key)
    assert df.file.is_unique and len(select.DEFAULT_MODEL_ORDER) == 32
    return df.set_index("file")[sorted(select.DEFAULT_MODEL_ORDER)]


def evaluate(base, mode):
    start = time.monotonic()
    train, train_series, history = files(base, "train")
    test, test_series, query = files(base, "test")
    hist, truth = table(history), table(query)
    assert set(hist.index).isdisjoint(truth.index)
    if base.name.startswith("OOD_"):
        held = base.name[4:]
        assert set(map(domain, truth.index)) == {held} and held not in set(map(domain, hist.index))
    for path, series, tab in [(train, train_series, hist), (test, test_series, truth)]:
        seg = pd.read_parquet(path, columns=["dataset_name", "seg_pos"])
        names = pd.read_parquet(series).csv_name.map(select.normalize_ts_key).tolist()
        assert names == seg.loc[seg.seg_pos.eq(0), "dataset_name"].tolist()
        assert set(names) == set(tab.index) and len(names) == len(tab)
    out = WORK / "evaluation" / mode / base.relative_to(WORK).parent / base.name.lower()
    out.mkdir(parents=True, exist_ok=True)
    retrieval = out / "neighbors.csv"
    retrieve.run_retrieval_to_csv(
        train_segments_parquet=train,
        test_segments_parquet=test,
        train_series_parquet=train_series,
        test_series_parquet=test_series,
        out_csv=retrieval,
        top_k=10,
        batch_size=2048,
        aggregation_strategy="frequency_penalty",
        seg_pos_col="seg_pos",
        embed_column=TS,
        retrieval_mode=mode,
        alignment_run_dir=base / "alignment",
        alignment_emb_column="emb_aligned",
        alignment_source_column=TS,
        alignment_device="cpu",
        skip_alignment_if_present=False,
    )
    neighbors = {}
    for row in pd.read_csv(retrieval).to_dict("records"):
        name = select.normalize_ts_key(row["query"])
        refs = [
            select.normalize_ts_key(row[f"top-{j}"]) for j in range(1, 11) if pd.notna(row[f"top-{j}"])
        ]
        assert refs and len(refs) == len(set(refs)) and set(refs) <= set(hist.index)
        neighbors[name] = refs
    assert set(neighbors) == set(truth.index)
    records = []
    for k in range(1, 11):
        dst = out / "eval_k" / f"k{k}" / f"model_selection_k{k}.csv"
        select.run_selection(
            train_perf_path=history,
            test_perf_path=query,
            retrieval_csv=retrieval,
            out_csv=dst,
            k=k,
            n=1,
            perf_col="file",
            valid_threshold=-0.5,
            start_id=1,
            end_id=870,
            allowlist=None,
            verbose=False,
        )
        choices = pd.read_csv(dst).set_index("time_series")
        assert choices.index.is_unique and set(choices.index) == set(truth.index)
        for name, model in choices.selected_model.items():
            refs = neighbors[name][:k]
            scores = hist.loc[refs].mean().dropna().sort_values(ascending=False, kind="stable")
            assert scores.index[0] == model, (name, model, scores.head())
            val = truth.loc[name, model]
            records.append(
                dict(
                    query=name,
                    domain=domain(name),
                    mode=mode,
                    k=k,
                    used=len(refs),
                    detector=model,
                    expected=scores.iloc[0],
                    vus=0.0 if pd.isna(val) else val,
                    missing=pd.isna(val),
                    oracle=truth.loc[name].max(),
                    neighbors=" ".join(n[:3] for n in refs),
                    top10="|".join(scores.index[:10]) if k == 6 else "",
                )
            )
    subprocess.run(
        [
            sys.executable,
            str(UP / "scripts/evaluate_k_sweep.py"),
            "--k-dir",
            str(out / "eval_k"),
            "--test-csv",
            str(query),
        ],
        check=True,
    )
    details = pd.DataFrame(records)
    check = pd.read_csv(out / "k_sweep_evaluation.csv")
    assert check.k.tolist() == list(range(1, 11)) and check.N_series.eq(len(truth)).all()
    np.testing.assert_allclose(details.groupby("k").vus.mean(), check.Mean_VUS_PR, atol=1e-10)
    np.testing.assert_allclose(details.groupby("k").oracle.mean(), check.Oracle_VUS_PR, atol=1e-10)
    details.to_csv(out / "verified.csv", index=False)
    elapsed = time.monotonic() - start
    (out / "seconds.txt").write_text(str(elapsed))
    print("Verified", base.name, mode, "seconds", elapsed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scope")
    p.add_argument("modes", nargs="*", default=["chronos", "alignment"])
    args = p.parse_args()
    folder = WORK / args.scope
    for mode in args.modes:
        assert mode in ("chronos", "alignment")
        if args.scope in ("ood", "fixed"):
            folds = sorted(folder.glob("OOD_*"))
            assert len(folds) == 9
            for fold in folds:
                evaluate(fold, mode)
            if args.scope == "ood":
                subprocess.run(
                    [
                        sys.executable,
                        str(UP / "scripts/evaluate_all_ood_k_sweep.py"),
                        "--root-dir",
                        str(WORK / "evaluation" / mode / "ood"),
                    ],
                    check=True,
                )
        else:
            evaluate(folder, mode)
