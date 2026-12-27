"""Appendix D.1 interpretation. Keep ID roles and filter out same-domain history."""

from run_alignment import WORK, RAW, files
import pandas as pd
import re


def domain(key):
    return re.search(r"_id_\d+_([^_]+)_tr_", key)[1].lower()


def fixed():
    for part in ("train", "test"):
        path, meta, _ = files(WORK / "id", part)
        seg = pd.read_parquet(path)
        series = pd.read_parquet(meta)
        perf = pd.read_csv(RAW / "VUS" / f"{part}.csv")
        domains = sorted(set(perf.file.map(domain)))
        assert len(domains) == 9
        for held in domains:
            folder = WORK / "fixed" / f"OOD_{held}"
            dest, metadata, csv = files(folder, part)
            folder.mkdir(exist_ok=True, parents=True)
            csv.parent.mkdir(exist_ok=True, parents=True)
            sub = perf[(perf.file.map(domain) == held) == (part == "test")]
            sub.to_csv(csv, index=False)
            s = seg[seg.dataset_name.isin(sub.file.str.removesuffix(".csv"))]
            info = series[series.csv_name.isin(sub.file)]
            assert len(sub) == len(info) == s.dataset_name.nunique()
            s.to_parquet(dest, index=False)
            info.to_parquet(metadata, index=False)
            print(held, part, len(info), "series", len(s), "segments")


if __name__ == "__main__":
    fixed()
