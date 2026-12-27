"""Compare TSB-AD splits with Table 9, then calculate the ID Oracle reference."""
from pathlib import Path
import subprocess
import pandas as pd
from ramsad.select import candidate_models_for_pool

# (train, test) in Panourgias et al., arXiv:2610.20243v2, Appendix D.1
TABLE_9 = {
    "Environment": (14, 6), "Facility": (102, 41), "Finance": (14, 6),
    "HumanActivity": (41, 17), "Medical": (105, 42), "Sensor": (32, 12),
    "Synthetic": (87, 35), "Traffic": (4, 2), "WebService": (220, 90),
}


def check_tables(upstream: Path, output: Path):
    tables = {}
    counts = pd.DataFrame.from_dict(TABLE_9, orient="index", columns=["paper_train", "paper_test"])
    for split in ("train", "test"):
        table = pd.read_csv(upstream / "data/raw/VUS" / f"{split}.csv")
        tables[split] = table
        # git ls-tree checks names without fetching the other raw CSV contents.
        files = subprocess.check_output(
            ["git", "ls-tree", "--name-only", f"HEAD:data/raw/{split.title()}"],
            cwd=upstream, text=True,
        ).splitlines()
        assert table.file.is_unique and sorted(table.file) == sorted(files)
        domains = table.file.str.extract(r"_([^_]+)_tr_", expand=False)
        assert domains.notna().all() and set(domains) == set(TABLE_9)
        counts[split] = domains.value_counts()
        counts[split + "_delta"] = counts[split] - counts["paper_" + split]
        print(split, len(files), "series, missing ts_len:", table.ts_len.isna().sum())
    assert set(tables["train"].file).isdisjoint(tables["test"].file)
    counts.to_csv(output / "domains.csv", index_label="domain")
    assert (counts[["train_delta", "test_delta"]] == 0).all().all()
    print("Table 9 matches in all nine domains. Train and test filenames are disjoint.")

    models = candidate_models_for_pool(tables["train"], None, "file")
    assert len(models) == 32
    for split, table in tables.items():
        missing = table[models].isna().sum()
        print(split, "missing detector scores:", missing[missing > 0].to_dict())
    test = tables["test"][models]
    assert test.notna().all().all() and ((0 <= test) & (test <= 1)).all().all()
    print(f"ID Oracle from stored scores only, {test.shape}: {test.max(axis=1).mean():.9f}")
    return tables
