"""Inspect the three-series example before attempting semantic alignment. No weights required."""
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / "RAMSAD"
SEGMENTS = ROOT / "outputs/chronos_three"
CONFIG = UP / "alignment/config"


def config(file):
    return yaml.safe_load((CONFIG / file).read_text())


def split_rows(data, seed, fraction):
    """Mirror alignment/train.py's stratified split for val_samples_per_dataset=0."""
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for text in sorted(data.desc.unique()):
        rows = np.flatnonzero(data.desc.to_numpy() == text)
        rng.shuffle(rows)
        n = max(1, round((1 - fraction) * len(rows)))
        valid.extend(rows[:n])
        train.extend(rows[n:])
    return data.iloc[train], data.iloc[valid]


def inspect():
    pin = (ROOT / "scripts/upstream.commit").read_text().strip()
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UP, text=True).strip() == pin
    print("RAMSAD", pin)
    setting = config("training/default.yaml")
    model = config("model/default.yaml")
    seed = config("config.yaml")["seed"]
    assert setting["val_samples_per_dataset"] == 0 and config("data/default.yaml")["strat_val_col"] == "desc"
    assert model["per_series_loss"] and model["desc_match_mode"] == "embedding_similarity"
    frames = []
    for split in ("train", "test"):
        df = pd.read_parquet(SEGMENTS / f"{split}_segments.parquet",
                             columns=["dataset_name", "seg_pos", "desc"])
        assert df.desc.notna().all() and df.desc.str.strip().ne("").all()
        print(split, "series", list(df.dataset_name.str[:3].unique()), "segments", len(df),
              "unique descriptions", df.desc.nunique())
        frames.append(df)
    historical, query = frames
    assert set(historical.dataset_name).isdisjoint(query.dataset_name)
    assert pd.concat(frames).desc.nunique() == 1
    print("All six segments share the same nonempty NAB text.")
    train, val = split_rows(historical, seed, setting["train_val_split"])
    def ids(frame):
        return [f"{s[:3]}[{p}]" for s, p in zip(frame.dataset_name, frame.seg_pos)]
    print("Seed", seed, "projection training", ids(train), "validation", ids(val))
    names = train.dataset_name.to_numpy()
    eligible = names[:, None] != names[None, :]
    # Identical text has cosine 1 under a deterministic nonzero description encoder.
    print("Assuming identical nonzero text embeddings, threshold", model["desc_similarity_threshold"])
    print("Eligible directional pairs", int(eligible.sum()), "all positive. Negative pairs 0.")
    print("With every eligible pair positive, the loss ratio is 1 and -log(1) = 0.")
    print("Validation rows", len(val), "required by upstream topk(5): 5")
    print("No model loaded or trained. Counts use only the text and segment metadata.")


if __name__ == "__main__":
    inspect()
