"""Build fresh ID Parquets using the pinned RAMSAD loaders and Chronos-2 encoder."""

import os
import sys
import subprocess
import time
import argparse
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import numpy as np
from chronos_model import MODEL, verify

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / "RAMSAD"
RAW = UP / "data/raw"
WORK = ROOT / "outputs/reproduction"
RESULT = ROOT / "results/reproduction"
os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HOME=str(ROOT / ".cache/hf"),
    TQDM_DISABLE="1",
    PYTHONDONTWRITEBYTECODE="1",
    MPLCONFIGDIR=str(ROOT / ".cache/mpl"),
)
sys.path.insert(0, str(UP / "src"))
PIN = (ROOT / "scripts/upstream.commit").read_text().strip()
if (
    sys.flags.optimize
    or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UP, text=True).strip() != PIN
):
    raise RuntimeError("Check upstream pin and run without -O")
subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=UP, check=True)
from ramsad import generate_segments

TS = "amazon_chronos-2"
DESC = "all-mpnet-base-v2_desc"


def pilot(table):
    short = table[table.ts_len.between(1, 8192)]
    pieces = [
        short[short.file.str.contains("_NAB_")].head(6),
        table[table.file.str.startswith("003_")],
        short[short.file.str.contains("_YAHOO_")].head(13),
    ]
    return pd.concat(pieces).sort_index()


def prepare(scope):
    import torch
    from ramsad.embed import embed_parquet_chronos

    t = time.monotonic()
    torch.manual_seed(42)
    print(
        datetime.now(timezone.utc),
        PIN,
        torch.__version__,
        torch.get_num_threads(),
        "CPU seed=42 batch=64",
    )
    verify()
    base = WORK / scope
    base.mkdir(parents=True, exist_ok=True)
    descriptions = generate_segments.load_descriptions(RAW / "descriptions.csv")
    for split in ("train", "test"):
        df = pd.read_csv(RAW / "VUS" / f"{split}.csv")
        if scope == "pilot":
            df = pilot(df) if split == "train" else df[df.file.str.startswith("023_")]
        assert (
            len(df)
            == {"pilot": {"train": 20, "test": 1}, "id": {"train": 619, "test": 251}}[scope][split]
        )
        perf = base / f"{split}.csv"
        df.to_csv(perf, index=False)
        path = base / f"{split}_segments.parquet"
        series = base / f"{split}_series.parquet"
        generate_segments.build_split_segments(
            perf, split, path, series, RAW, "file", 8192, None, None, descriptions, force=True
        )
        assert pd.read_parquet(series).csv_name.tolist() == df.file.tolist()
        print(split, "encoding started", datetime.now(timezone.utc))
        embed_parquet_chronos(
            path,
            model_id=str(MODEL),
            embed_column=TS,
            batch_size=64,
            series_col="series",
            mask_col="mask",
            skip_if_column_present=False,
        )
        seg = pd.read_parquet(path, columns=["dataset_name", "desc", TS])
        v = np.stack(seg[TS])
        assert (
            v.shape == (len(seg), 768)
            and np.isfinite(v).all()
            and (np.linalg.norm(v, axis=1) > 0).all()
        )
        print(
            split,
            v.shape,
            "missing descriptions",
            seg.desc.isna().sum(),
            "elapsed seconds",
            time.monotonic() - t,
        )
    print("DONE", scope, datetime.now(timezone.utc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope", choices=["pilot", "id"])
    prepare(parser.parse_args().scope)
