"""Distinguish segment search width from the number of series consulted in selection."""

import sys
import numpy as np
import pandas as pd
from prepare_benchmark import WORK, RESULT, TS
from run_alignment import files
from evaluate_benchmark import table, retrieve
from ramsad.alignment_projector import load_alignment_projector, project_column_into_df
from coverage_study import means


def check(scope, mode):
    bases = sorted((WORK / scope).glob("OOD_*")) if scope in ("fixed", "ood") else [WORK / scope]
    checks = []
    for base in bases:
        parts = []
        for part in ("train", "test"):
            path, _, perf = files(base, part)
            data = pd.read_parquet(path, columns=["dataset_name", "seg_pos", TS])
            names = data.loc[data.seg_pos.eq(0), "dataset_name"].tolist()
            ids = retrieve.infer_series_ids_from_seg_pos(data.seg_pos.to_numpy())
            parts.append((data, ids, table(perf).loc[names]))
        (tr, ids, hist), (te, qids, truth) = parts
        if mode == "alignment":
            dim, project = load_alignment_projector(base / "alignment", device="cpu")
            for frame in (tr, te):
                project_column_into_df(
                    frame,
                    source_col=TS,
                    out_col="aligned",
                    ts_emb_dim=dim,
                    project_fn=project,
                    batch_size=2048,
                )
        col = TS if mode == "chronos" else "aligned"
        groups = retrieve.group_segment_indices_by_series(qids)
        reference = (
            WORK
            / "evaluation"
            / mode
            / base.relative_to(WORK).parent
            / base.name.lower()
            / "verified.csv"
        )
        existing = pd.read_csv(reference, dtype={"neighbors": str})
        for width in (10, 6):
            refs, dist = retrieve.compute_segment_topk_cosine(te, tr, col, col, width, 2048)
            ranked = [
                retrieve.aggregate_query_series_topk(group, refs, dist, ids, width)[0][:6]
                for group in groups
            ]
            matrix = means(hist.to_numpy(), ranked)
            winner = matrix.argmax(axis=1)
            scores = truth.fillna(0).to_numpy()[np.arange(len(truth)), winner]
            if width == 10:
                orig = existing[existing.k.eq(6)].set_index("query").loc[truth.index]
                assert (hist.columns[winner] == orig.detector).all()
                np.testing.assert_allclose(scores, orig.vus)
            checks.extend(
                dict(
                    query=name,
                    mode=mode,
                    width=width,
                    k=6,
                    used=len(ranked[i]),
                    detector=hist.columns[winner[i]],
                    vus=scores[i],
                )
                for i, name in enumerate(truth.index)
            )
    out = pd.DataFrame(checks)
    dest = RESULT / scope
    dest.mkdir(exist_ok=True, parents=True)
    out.to_csv(WORK / scope / f"width_{mode}.csv", index=False)
    report = out.groupby(["mode", "width", "k"]).agg(
        n=("query", "size"), mean_vus_pr=("vus", "mean"), mean_used=("used", "mean")
    )
    report.to_csv(dest / f"width_{mode}.csv")
    print(scope, report, flush=True)


if __name__ == "__main__":
    for scope in sys.argv[2:]:
        check(scope, sys.argv[1])
