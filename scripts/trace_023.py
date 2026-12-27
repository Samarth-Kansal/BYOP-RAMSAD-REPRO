"""Follow series 023 from three real segment vectors to the 32-way historical ranking."""

import pandas as pd
import numpy as np
from prepare_benchmark import WORK, RESULT, TS
from run_alignment import files
from evaluate_benchmark import table, retrieve
from ramsad.alignment_projector import load_alignment_projector


def trace(scope, mode):
    base = WORK / scope
    hist = table(base / "train.csv")
    query = table(base / "test.csv")
    train, test = [
        pd.read_parquet(files(base, s)[0], columns=["dataset_name", "seg_pos", TS])
        for s in ("train", "test")
    ]
    name = next(key for key in query.index if key.startswith("023_"))
    idx = np.flatnonzero(test.dataset_name == name)
    assert len(idx) == 3
    if mode == "alignment":
        _, project = load_alignment_projector(base / "alignment", device="cpu")
        for frame in (train, test):
            frame[TS] = list(project(np.stack(frame[TS])))
    refs, dist = retrieve.compute_segment_topk_cosine(test, train, TS, TS, 10, 2048)
    raw = []
    for i in idx:
        for j, (r, d) in enumerate(zip(refs[i], dist[i])):
            row = train.iloc[r]
            raw.append(
                dict(
                    scope=scope,
                    mode=mode,
                    query_segment=test.iloc[i].seg_pos,
                    rank=j + 1,
                    history=row.dataset_name,
                    segment=row.seg_pos,
                    cosine=1 - d,
                    distance=d,
                )
            )
    df = pd.DataFrame(raw)
    agg = df.groupby("history", sort=False).agg(
        matches=("distance", "size"),
        coverage=("query_segment", "nunique"),
        mean_distance=("distance", "mean"),
    )
    agg["adjusted_distance"] = agg.mean_distance * len(idx) / agg.coverage
    agg = agg.sort_values("adjusted_distance", kind="stable").head(10)
    stored = pd.read_csv(WORK / "evaluation" / mode / scope / "neighbors.csv")
    stored = stored[stored["query"].str.startswith("023_")].iloc[0]
    for i, (key, row) in enumerate(agg.iterrows(), start=1):
        assert stored[f"top-{i}"] == key + ".csv", (i, key, stored[f"top-{i}"], agg)
        np.testing.assert_allclose(row.adjusted_distance, stored[f"dist-{i}"], atol=1e-6)
    agg.insert(0, "mode", mode)
    agg.insert(0, "scope", scope)
    scores = hist.loc[agg.index[:6]].T
    scores.columns = ["id_" + s[:3] for s in scores.columns]
    scores["mean_of_neighbors"] = scores.mean(axis=1)
    scores["actual_023"] = query.loc[name]
    scores = scores.sort_values("mean_of_neighbors", ascending=False, kind="stable")
    expected = pd.read_csv(RESULT / scope / "decisions.csv")
    selected = expected[(expected["query"] == name) & (expected["mode"] == mode)].iloc[0]
    assert scores.index[0] == selected.detector
    np.testing.assert_allclose(scores.iloc[0, [-2, -1]].to_numpy(), [selected.expected, selected.vus])
    scores.rename_axis("detector").to_csv(RESULT / scope / f"023_{mode}.csv")
    return df, agg.reset_index()


if __name__ == "__main__":
    seg, series = zip(*(trace(s, m) for s in ("pilot", "id") for m in ("chronos", "alignment")))
    pd.concat(seg).to_csv(RESULT / "023_segment_hits.csv", index=False)
    pd.concat(series).to_csv(RESULT / "023_series_ranks.csv", index=False)
