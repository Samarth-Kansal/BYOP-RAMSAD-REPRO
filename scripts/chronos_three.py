"""Trace one real RAMSAD ID query with two historical series and no alignment."""
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter

from chronos_model import MODEL, verify

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / "RAMSAD"
RAW = UP / "data/raw"
WORK = ROOT / "outputs/chronos_three"
OUT = ROOT / "results/chronos_three"
PIN = (ROOT / "scripts/upstream.commit").read_text().strip()
COLUMN = "amazon_chronos-2"
WIDTH = 2
SEED = 42

if sys.flags.optimize or subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=UP, text=True
).strip() != PIN:
    raise RuntimeError("Check the upstream pin and run without -O")
subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=UP, check=True)
sys.path.insert(0, str(UP / "src"))
os.environ.update(HF_HUB_OFFLINE="1", HF_HOME=str(ROOT / ".cache/hf"), TQDM_DISABLE="1")

import numpy as np
import pandas as pd
import torch
from ramsad import embed, generate_segments, retrieve, select


def prepare():
    """Restrict the ID split and keep test scores out of the selector's inputs."""
    train = pd.read_csv(RAW / "VUS/train.csv")
    train = train[train.file.str.startswith(("001_", "003_"))]
    test = pd.read_csv(RAW / "VUS/test.csv", usecols=["file"])
    test = test[test.file.str.startswith("023_")]
    assert list(train.file.str[:3]) == ["001", "003"] and len(test) == 1
    descriptions = generate_segments.load_descriptions(RAW / "descriptions.csv")
    for split, data in [("train", train), ("test", test)]:
        perf = WORK / f"{split}.csv"
        data.to_csv(perf, index=False)
        segments = WORK / f"{split}_segments.parquet"
        series = WORK / f"{split}_series.parquet"
        generate_segments.build_split_segments(
            perf, split, segments, series, RAW, "file", 8192, None, None,
            descriptions, force=True,
        )
        frame = pd.read_parquet(segments)
        assert len(frame) == 3 and COLUMN not in frame
        assert list(pd.read_parquet(series).csv_name) == list(data.file)
        for name in data.file:
            rows = frame[frame.dataset_name == Path(name).stem]
            original = pd.read_csv(RAW / split.title() / name).Data.to_numpy(np.float32)
            mask = np.stack(rows["mask"])
            values = np.stack(rows.series)
            np.testing.assert_array_equal(values[mask], original)
            assert np.isnan(values[~mask]).all()
            print(name, "valid points", mask.sum(axis=1).tolist())
    return test.file.iloc[0]


def encode(split):
    path = WORK / f"{split}_segments.parquet"
    embed.embed_parquet_chronos(
        path, model_id=str(MODEL), embed_column=COLUMN, batch_size=64,
        series_col="series", mask_col="mask", skip_if_column_present=False,
    )
    df = pd.read_parquet(path)
    vectors = np.stack(df[COLUMN]).astype(np.float32)
    assert vectors.shape == (3, 768) and np.isfinite(vectors).all()
    norms = np.linalg.norm(vectors, axis=1)
    assert (norms > 0).all()
    names = [f"{s[:3]}[{p}]" for s, p in zip(df.dataset_name, df.seg_pos)]
    print(split, vectors.shape, names, "norms", norms.round(5))
    print("First 6 coordinates of first vector", vectors[0, :6])
    return df, vectors, names


def search(history, query):
    db, x, names = history
    test, y, queries = query
    # Independently calculate every cosine in double precision for comparison.
    def unit(v):
        v = v.astype(np.float64)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    cos = unit(y) @ unit(x).T
    # Check all nine cells with the scalar formula before ranking the matches.
    pairwise = np.zeros_like(cos)
    for i, a in enumerate(y):
        for j, b in enumerate(x):
            dot = np.dot(a, b)
            pairwise[i, j] = dot / (np.linalg.norm(a) * np.linalg.norm(b))
            if i == 0 and j == 0:
                print(f"{queries[i]} vs {names[j]}: dot={dot:.7f}, "
                      f"norms={np.linalg.norm(a):.7f}, {np.linalg.norm(b):.7f}, "
                      f"cosine={pairwise[i, j]:.7f}")
    np.testing.assert_allclose(pairwise, cos, atol=1e-6, rtol=0)
    print("Largest absolute cosine difference, loop vs matrix:", np.max(abs(pairwise - cos)))
    np.savez(WORK / "embeddings.npz", history=x, query=y,
             history_names=names, query_names=queries, similarity_matrix=cos)
    matrix = pd.DataFrame(cos, index=queries, columns=names)
    matrix.to_csv(OUT / "cosines.csv", index_label="query_segment")
    print("Cosines (higher is closer)\n", matrix)
    refs, dists = retrieve.compute_segment_topk_cosine(test, db, COLUMN, COLUMN, WIDTH, 2048)
    np.testing.assert_array_equal(refs, np.argsort(-cos, axis=1)[:, :WIDTH])
    np.testing.assert_allclose(dists, 1 - np.take_along_axis(cos, np.asarray(refs), axis=1), atol=1e-6)
    hits = []
    for i, indices in enumerate(refs):
        for rank, j in enumerate(indices):
            hits.append([queries[i], rank + 1, names[j], db.dataset_name[j] + ".csv", dists[i][rank]])
    hits = pd.DataFrame(hits, columns=["query", "rank", "segment", "parent", "distance"])
    hits.to_csv(OUT / "hits.csv", index=False)

    retrieve.run_retrieval_to_csv(
        train_segments_parquet=WORK / "train_segments.parquet",
        test_segments_parquet=WORK / "test_segments.parquet",
        train_series_parquet=WORK / "train_series.parquet",
        test_series_parquet=WORK / "test_series.parquet",
        out_csv=OUT / "retrieval.csv", top_k=WIDTH, batch_size=2048,
        aggregation_strategy="frequency_penalty", seg_pos_col="seg_pos", embed_column=COLUMN,
    )
    # Compare upstream scores to the formula, counting each query segment once per parent.
    groups = hits.groupby("parent")
    summary = pd.DataFrame({"hits": groups.size(), "covered": groups["query"].nunique(),
                            "mean_distance": groups.distance.mean()})
    summary["score"] = summary.mean_distance * len(test) / summary.covered
    summary = summary.sort_values("score")
    summary.to_csv(OUT / "aggregation.csv")
    print("Series distances (lower is closer)\n", summary.to_string())
    result = pd.read_csv(OUT / "retrieval.csv")
    assert len(result) == 1
    for rank, (name, row) in enumerate(summary.iterrows(), 1):
        assert result.at[0, f"top-{rank}"] == name
        np.testing.assert_allclose(row.score, result.at[0, f"dist-{rank}"], atol=1e-7)
    return result, len(summary)


def recommend(query_name, retrieval, available):
    train = select.load_perf_csv(WORK / "train.csv", "file")
    models = select.candidate_models_for_pool(train, None, "file")
    assert len(models) == 32 and retrieval.at[0, "query"] == query_name
    choices = {}
    for k in range(1, available + 1):
        path = OUT / f"eval_k/k{k}/model_selection_k{k}.csv"
        select.run_selection(
            train_perf_path=WORK / "train.csv", test_perf_path=WORK / "test.csv",
            retrieval_csv=OUT / "retrieval.csv", out_csv=path, k=k, n=1, perf_col="file",
            valid_threshold=-0.5, start_id=1, end_id=870, allowlist=None,
        )
        neighbors = select.retrieve_neighbor_rows(train, query_name, k, retrieval, "file")
        assert len(neighbors) == k
        means = select.compute_mean_vus_per_model(neighbors, models, "file")
        order = select.pick_top_n_mean_vus(means, 32, valid_threshold=-0.5)
        print(f"k={k}: {len(order)} eligible detectors, excluded", sorted(set(models) - set(order)))
        ranking = pd.DataFrame({"detector": order, "mean_train_vus_pr": [means[m] for m in order]})
        for i in range(k):
            name = retrieval.at[0, f"top-{i+1}"][:3]
            ranking[f"train_{name}"] = neighbors.iloc[i][order].to_numpy(float)
        np.testing.assert_allclose(ranking.mean_train_vus_pr, neighbors[order].mean().to_numpy())
        ranking.index += 1
        ranking.to_csv(OUT / f"ranking_k{k}.csv", index_label="rank")
        chosen = pd.read_csv(path)
        assert list(chosen.time_series) == [Path(query_name).stem]
        assert list(chosen.selected_model) == [order[0]]
        choices[k] = order[0]
        print("k =", k, "top five\n", ranking.head().to_string())
    return models, choices


def evaluate(query_name, models, choices):
    # Only now read the query's precomputed detector scores.
    test = RAW / "VUS/test.csv"
    subprocess.run([sys.executable, str(UP / "scripts/evaluate_k_sweep.py"),
                    "--k-dir", str(OUT / "eval_k"), "--test-csv", str(test)], check=True)
    scores = pd.read_csv(test).set_index("file").loc[query_name, models]
    table = pd.read_csv(OUT / "k_sweep_evaluation.csv").set_index("k")
    assert list(table.index) == list(choices) and (table.N_series == 1).all()
    print("Stored query Oracle", scores.idxmax(), scores.max())
    for k, model in choices.items():
        np.testing.assert_allclose(table.loc[k, ["Mean_VUS_PR", "Oracle_VUS_PR"]],
                                   [scores[model], scores.max()])
        print(f"k={k} {model} query VUS-PR={scores[model]:.8f}, "
              f"rank={1 + (scores > scores[model]).sum()} of 32")


if __name__ == "__main__":
    start = perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    print(datetime.now(timezone.utc).isoformat(), PIN, platform.platform())
    verify()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    print("Python", platform.python_version(), "torch", torch.__version__,
          "CUDA", torch.cuda.is_available(), "threads", torch.get_num_threads(), "seed", SEED)
    print("Plain Chronos-2, length 8192, batch 64, retrieval width 2, frequency penalty, N=1")
    name = prepare()
    t = perf_counter()
    history = encode("train")
    query = encode("test")
    print(f"Both embedding calls including model loads and Parquet I/O: {perf_counter()-t:.3f}s")
    retrieval, available = search(history, query)
    models, choices = recommend(name, retrieval, available)
    evaluate(name, models, choices)
    print(f"PASS in {perf_counter()-start:.3f}s after imports. No detector rerun.")
