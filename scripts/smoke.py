"""Run two independent checks using the authors' code. No model download."""
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / "RAMSAD"
OUT = ROOT / "results/smoke"
PIN = (ROOT / "scripts/upstream.commit").read_text().strip()
if sys.flags.optimize or subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=UP, text=True
).strip() != PIN:
    raise RuntimeError("Run without -O and check ../RAMSAD against scripts/upstream.commit")
subprocess.run(["git", "diff", "--exit-code", "HEAD", "--quiet"], cwd=UP, check=True)
sys.path[:0] = [str(UP / "src"), str(UP / "tests")]

from conftest import write_fixture_tree
from ramsad import generate_segments as segments, retrieve, select
from check_tables import check_tables


def real_segments(tables, work):
    raw = UP / "data/raw"
    descriptions = segments.load_descriptions(raw / "descriptions.csv")
    for split, prefixes in [("train", ("001_", "003_")), ("test", ("023_",))]:
        df = tables[split]
        subset = df[df.file.str.startswith(prefixes)]
        assert len(subset) == len(prefixes)
        subset.to_csv(work / f"{split}.csv", index=False)
        path = work / f"{split}_segments.parquet"
        series_path = work / f"{split}_series.parquet"
        segments.build_split_segments(
            work / f"{split}.csv", split, path, series_path, raw, "file",
            segments.SEGMENT_LEN, None, None, descriptions, force=False,
        )
        frame = pd.read_parquet(path)
        assert list(pd.read_parquet(series_path).csv_name) == list(subset.file)
        for name in subset.file:
            original = pd.read_csv(raw / split.title() / name)
            rows = frame[frame.dataset_name == Path(name).stem]
            valid = np.stack(rows["mask"])
            values = np.stack(rows.series)
            assert list(rows.seg_pos) == list(range(len(rows)))
            assert values.shape == (len(rows), 8192)
            assert np.isnan(values[~valid]).all()
            np.testing.assert_array_equal(values[valid], original.Data.to_numpy(np.float32))
            np.testing.assert_array_equal(rows.label, original.Label.to_numpy()[::8192])
            print(name, "valid points per segment", valid.sum(axis=1).tolist())

    # On this miniature split, does the OOD script move ID training examples into test?
    subprocess.run([
        sys.executable, str(UP / "scripts/build_ood_splits_from_id.py"),
        "--id-root", str(work), "--out-root", str(work / "ood"), "--domains", "facility",
    ], check=True)
    for split, expected in [("train", {"003"}), ("test", {"001", "023"})]:
        path = work / f"ood/Datasets/OOD/{split}_perf_OOD_facility.csv"
        ids = set(pd.read_csv(path).file.str[:3])
        print("Miniature Facility OOD", split, sorted(ids))
        assert ids == expected


def synthetic_retrieval(work):
    write_fixture_tree(work)  # Upstream tests/conftest.py, random unit vectors
    paths = {f"{s}_{t}_parquet": work / f"{s}_{t}.parquet"
             for s in ("train", "test") for t in ("segments", "series")}
    db = pd.read_parquet(paths["train_segments_parquet"])
    query = pd.read_parquet(paths["test_segments_parquet"])
    col = "amazon_chronos-2"  # Fixture column name only
    print("Synthetic 8D vectors, RNG seeds 0,1,100,101 (train), 500,501 (test)")
    print("First query vector", np.round(query[col].iloc[0], 6))
    indices, distances = retrieve.compute_segment_topk_cosine(query, db, col, col, 2, 8)
    assert indices == [[1, 3], [2, 3]]
    for i, hits in enumerate(indices):
        for j, dist in zip(hits, distances[i]):
            cosine = np.dot(query[col].iloc[i], db[col].iloc[j])  # unit vectors
            np.testing.assert_allclose(1 - dist, cosine, atol=1e-6)
            print(f"query[{i}] -> {db.csv_name[j]}[{db.seg_pos[j]}] cosine={1-dist:.6f} distance={dist:.6f}")

    for strategy in ("mean", "frequency_penalty"):
        neighbors = OUT / f"synthetic_{strategy}.csv"
        retrieve.run_retrieval_to_csv(
            **paths, out_csv=neighbors, top_k=2, batch_size=8,
            aggregation_strategy=strategy, seg_pos_col="seg_pos", embed_column=col,
        )
        result = pd.read_csv(neighbors)
        print(result.to_string(index=False))
        row = result.iloc[0]
        assert [row["top-1"], row["top-2"]] == ["020_b.csv", "010_a.csv"]
        # b matches three times across both query segments. a matches only once.
        b = np.mean([distances[0][1], *distances[1]])
        a = distances[0][0] * (2 if strategy == "frequency_penalty" else 1)
        np.testing.assert_allclose([row["dist-1"], row["dist-2"]], [b, a])
    # Both strategies return both rows. Use default frequency penalty for selection.
    neighbors = OUT / "synthetic_frequency_penalty.csv"
    selection_args = dict(
        train_perf_path=work / "train.csv", test_perf_path=work / "test.csv",
        retrieval_csv=neighbors, n=1, perf_col="file",
        valid_threshold=-0.5, start_id=1, end_id=999, allowlist=["CNN", "IForest"],
    )
    selected = OUT / "synthetic_selection.csv"
    select.run_selection(**selection_args, k=2, out_csv=selected)
    scores = select.compute_mean_vus_per_model(
        pd.read_csv(work / "train.csv"), ["CNN", "IForest"], "file"
    )
    ranked = select.pick_top_n_mean_vus(scores, 2, valid_threshold=-0.5)
    print("Synthetic k=2 ranking", [(m, scores[m]) for m in ranked])
    np.testing.assert_allclose([scores[m] for m in ranked], [0.6, 0.575])
    assert list(pd.read_csv(selected).selected_model) == [ranked[0]] == ["CNN"]

    # Hold search width fixed. Only the first neighbor now contributes.
    first = OUT / "synthetic_selection_k1.csv"
    select.run_selection(**selection_args, k=1, out_csv=first)
    assert list(pd.read_csv(first).selected_model) == ["IForest"]


if __name__ == "__main__":
    start = perf_counter()
    print(datetime.now(timezone.utc).isoformat(), PIN)
    print(platform.platform(), "Python", platform.python_version(), "CPU")
    OUT.mkdir(parents=True, exist_ok=True)
    tables = check_tables(UP, OUT)
    with TemporaryDirectory() as tmp:
        real_segments(tables, Path(tmp))
        synthetic_retrieval(Path(tmp) / "synthetic")
    print(f"PASS in {perf_counter()-start:.3f}s after imports. No Chronos or detector inference.")
