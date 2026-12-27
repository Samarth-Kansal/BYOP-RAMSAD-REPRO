"""Train the unmodified RAMSAD heads. Use fresh segment files for a new experiment."""

from prepare_benchmark import ROOT, UP, WORK, RAW, DESC, TS
import mpnet_model
import argparse
import os
import sys
import time
import subprocess
from datetime import datetime, timezone
import pandas as pd
import numpy as np

os.environ.update(RAMSAD_DATA_ROOT=str(WORK), HYDRA_FULL_ERROR="1", TOKENIZERS_PARALLELISM="false")


def files(base, split):
    if base.name.startswith("OOD_"):
        tag = "_" + base.name
        perf = base.parent / "Datasets/OOD" / f"{split}_perf{tag}.csv"
    else:
        tag = ""
        perf = base / f"{split}.csv"
    return base / f"{split}_segments{tag}.parquet", base / f"{split}_series{tag}.parquet", perf


def describe(scope, parts=("train", "test")):
    from ramsad.embed_desc import embed_parquet_desc

    mpnet_model.verify()
    start = time.monotonic()
    for part in parts:
        path = files(WORK / scope, part)[0]
        embed_parquet_desc(
            path,
            model_id=str(mpnet_model.MODEL),
            text_column="desc",
            out_column=DESC,
            batch_size=64,
            device="cpu",
            skip_if_column_present=True,
        )
        df = pd.read_parquet(path, columns=["desc", TS, DESC])
        for col in (TS, DESC):
            v = np.stack(df[col])
            assert (
                v.shape == (len(df), 768)
                and np.isfinite(v).all()
                and (np.linalg.norm(v, axis=1) > 0).all()
            )
        v = np.stack(df.drop_duplicates("desc")[DESC])
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        sim = (v @ v.T)[np.triu_indices(len(v), 1)]
        print(
            scope,
            part,
            len(df),
            "segments",
            len(v),
            "descriptions",
            df.desc.isna().sum(),
            "missing",
            "max distinct cosine",
            sim.max() if sim.size else None,
            "seconds",
            time.monotonic() - start,
        )


def train(base):
    path = files(base, "train")[0]
    key = base.relative_to(ROOT)
    args = [
        sys.executable,
        "-u",
        str(ROOT / "scripts/train_compat.py"),
        f"data.parquet_file={path.relative_to(ROOT)}",
        f"data.desc_emb_col={DESC}",
        "data.performance_file=null",
        f"output_dir={key}/alignment",
        f"hydra.run.dir={key}/hydra",
        "device=cpu",
        "parallelization.torch_compile=false",
        "parallelization.mixed_precision=none",
        "training.num_workers=0",
        "visualization.plot_training=false",
        "visualization.plot_two_dataset_alignment=false",
    ]
    start = time.monotonic()
    print("Training", key, datetime.now(timezone.utc), flush=True)
    with (base / "training.log").open("w") as log:
        print(args, file=log, flush=True)
        subprocess.run(args, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    run = sorted((base / "alignment").glob("run-*"))[-1]
    assert all((run / "checkpoints" / f"{which}_model.pt").is_file() for which in ("best", "final"))
    elapsed = time.monotonic() - start
    (base / "seconds.txt").write_text(str(elapsed))
    print("Done", run, elapsed, flush=True)


def ood():
    subprocess.run(
        [
            sys.executable,
            str(UP / "scripts/build_ood_splits_from_id.py"),
            "--id-root",
            str(WORK / "id"),
            "--out-root",
            str(WORK / "ood"),
            "--domains",
            "auto",
            "--train-csv",
            str(RAW / "VUS/train.csv"),
            "--test-csv",
            str(RAW / "VUS/test.csv"),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["describe", "train", "ood"])
    parser.add_argument("scope", nargs="?", default="id")
    parser.add_argument("--part", choices=["train", "test"])
    args = parser.parse_args()
    if args.action == "describe":
        describe(args.scope, [args.part] if args.part else ("train", "test"))
    elif args.action == "ood":
        ood()
    else:
        folder = WORK / args.scope
        if args.scope in ("ood", "fixed"):
            folds = sorted(folder.glob("OOD_*"))
            assert len(folds) == 9
            for fold in folds:
                train(fold)
        else:
            train(folder)
