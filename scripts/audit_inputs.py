"""Check the exact data going to Chronos and the separation of benchmark roles."""

from prepare_benchmark import WORK, RAW, TS, RESULT, DESC
import hashlib
import numpy as np
import pandas as pd


def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def audit():
    inputs = []
    for role in ["train", "test"]:
        seg = pd.read_parquet(WORK / "id" / f"{role}_segments.parquet")
        perf = pd.read_csv(RAW / "VUS" / f"{role}.csv")
        assert set(perf.file.str.removesuffix(".csv")) == set(seg.dataset_name)
        for col in (TS, DESC):
            vec = np.stack(seg[col])
            assert vec.shape == (len(seg), 768) and np.isfinite(vec).all()
        for name, df in seg.groupby("dataset_name"):
            f = RAW / role.title() / (name + ".csv")
            buf = f.read_bytes()
            raw = pd.read_csv(f)
            assert len(df) == (len(raw) + 8191) // 8192
            assert df.seg_pos.tolist() == list(range(len(df)))
            mask = np.concatenate(df["mask"].tolist())
            vals = np.concatenate(df.series.tolist())
            assert mask.size == 8192 * len(df) and mask[: len(raw)].all() and not mask[len(raw) :].any()
            assert np.isnan(vals[~mask]).all()
            x = vals[mask].astype("<f4")
            np.testing.assert_array_equal(
                x, pd.to_numeric(raw.Data, errors="coerce").to_numpy(dtype="<f4")
            )
            inputs.append(
                dict(
                    role=role,
                    series=name,
                    rows=len(x),
                    segments=len(df),
                    raw_sha256=hashlib.sha256(buf).hexdigest(),
                    input_sha256=digest(x),
                    missing_desc=int(df.desc.isna().sum()),
                )
            )
    data = pd.DataFrame(inputs)
    assert data.series.is_unique and len(data) == 870
    data.to_csv(WORK / "inputs.csv", index=False)
    print(data.groupby("role")[["rows", "segments", "missing_desc"]].sum())
    for col in ("raw_sha256", "input_sha256"):
        cross = data.groupby(col).role.transform("nunique").eq(2)
        group = data[cross].sort_values(col)
        print(
            col,
            "groups across splits",
            group[col].nunique(),
            "test queries",
            group.role.eq("test").sum(),
        )
        group[["role", "series", "rows", col]].to_csv(RESULT / f"cross_split_{col}.csv", index=False)
        dec = pd.read_csv(RESULT / "id/decisions.csv")
        dec["match_in_history"] = dec["query"].isin(group.series)
        summary = dec.groupby(["mode", "match_in_history"]).vus.agg(["size", "mean"])
        summary.to_csv(RESULT / f"diagnostic_{col}.csv")
        print(summary)


if __name__ == "__main__":
    audit()
