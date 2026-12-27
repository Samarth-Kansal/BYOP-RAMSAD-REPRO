"""Appendix E sensitivity check with frozen heads. Recompute retrieval after dropping series."""

import sys
import numpy as np
import pandas as pd
from prepare_benchmark import WORK, TS, RESULT
from run_alignment import files
from evaluate_benchmark import table, retrieve
from ramsad.alignment_projector import load_alignment_projector


def projected(path, project):
    seg = pd.read_parquet(path, columns=["dataset_name", "seg_pos", TS])
    vec = project(np.stack(seg[TS]))
    ids = retrieve.infer_series_ids_from_seg_pos(seg.seg_pos.to_numpy())
    names = seg.dataset_name[seg.seg_pos.eq(0)].to_numpy()
    assert (names[ids] == seg.dataset_name).all()
    return vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9), ids, names


def shortlist(sim, keep, series, groups):
    # Same partial sort and frequency adjustment as retrieve.py. Keep the original parent IDs.
    candidates = np.flatnonzero(keep[series])
    assert len(candidates) >= 10
    scores = sim[:, candidates]
    idx = np.argpartition(-scores, 9, axis=1)[:, :10]
    rows = np.arange(len(scores))[:, None]
    idx = idx[rows, np.argsort(-scores[rows, idx], axis=1)]
    dist = (1.0 - scores[rows, idx]).tolist()
    hits = candidates[idx].tolist()
    return [retrieve.aggregate_query_series_topk(g, hits, dist, series, 10)[0][:6] for g in groups]


def means(perf, neighbors):
    ids = np.full((len(neighbors), 6), -1, dtype=int)
    for i, row in enumerate(neighbors):
        ids[i, : len(row)] = row
    vals = perf[ids]
    vals[ids < 0] = np.nan
    counts = np.isfinite(vals).sum(axis=1)
    sums = np.nansum(vals, axis=1)
    return np.divide(sums, counts, out=np.full_like(sums, -1.0), where=counts > 0)


def run(scope):
    history = table(WORK / "id/train.csv")
    truth = table(WORK / "id/test.csv")
    full = pd.read_csv(RESULT / scope / "decisions.csv", dtype={"neighbors": str})
    full = full[full["mode"].eq("alignment")].set_index("query")
    assert set(full.index) == set(truth.index)
    folds = [WORK / "id"] if scope == "id" else sorted((WORK / "fixed").glob("OOD_*"))
    values = []
    for fold in folds:
        _, project = load_alignment_projector(fold / "alignment", device="cpu")
        train, ids, names = projected(files(fold, "train")[0], project)
        test, qids, queries = projected(files(fold, "test")[0], project)
        groups = retrieve.group_segment_indices_by_series(qids)
        sim = test @ train.T
        perf = history.loc[names].to_numpy()
        recorded = full.loc[queries]
        realized = truth.loc[queries].fillna(0).to_numpy()

        def score(matrix, cols, kind, size, rep):
            winner = cols[np.argmax(matrix[:, cols], axis=1)]
            scores = realized[np.arange(len(queries)), winner]
            if (kind == "series" and size == 619) or (kind == "detectors" and size == 32):
                assert (truth.columns[winner] == recorded.detector).all()
                np.testing.assert_allclose(scores, recorded.vus)
            values.append([kind, size, rep, len(queries), scores.sum()])

        cols = np.arange(32)
        baseline = None
        for rep in range(10):
            rng = np.random.default_rng(42 + rep)
            keys = rng.permutation(history.index)
            order = rng.permutation(cols)
            for size in [31, 62, 124, 248, 371, 495, 619]:
                keep = np.isin(names, keys[:size])
                if size == 619 and rep > 0:
                    matrix = baseline
                else:
                    neighbors = shortlist(sim, keep, ids, groups)
                    matrix = means(perf, neighbors)
                    if size == 619:
                        baseline = matrix
                        assert [
                            " ".join(names[i][:3] for i in row) for row in neighbors
                        ] == recorded.neighbors.tolist()
                score(matrix, cols, "series", size, rep)
            for size in [2, 4, 8, 16, 24, 32]:
                score(baseline, np.sort(order[:size]), "detectors", size, rep)
        print(scope, fold.name, "verified full and completed subsets", flush=True)
    df = pd.DataFrame(values, columns=["subset", "size", "rep", "n", "total"])
    reps = df.groupby(["subset", "size", "rep"], as_index=False).sum()
    assert reps.n.eq(251).all()
    reps["mean_vus_pr"] = reps.total / reps.n
    reps.to_csv(RESULT / scope / "sensitivity_runs.csv", index=False)
    summary = reps.groupby(["subset", "size"]).mean_vus_pr.agg(["mean", "std", "min", "max"])
    summary.to_csv(RESULT / scope / "sensitivity.csv")
    print(summary)


if __name__ == "__main__":
    for scope in sys.argv[1:] or ["id", "fixed"]:
        assert scope in ("id", "fixed")
        run(scope)
