"""Paired ablation on the exact same Chronos segment hits. No query labels used."""

from prepare_benchmark import ROOT, WORK, RESULT, TS, PIN
from run_alignment import files
from evaluate_benchmark import table, domain, retrieve, select
import time
import pandas as pd
import numpy as np

OUT = ROOT / "outputs/midterm"
DEST = ROOT / "results/midterm"
K, WIDTH = 6, 10


def frame(base, split):
    path, meta, perf = files(base, split)
    d = pd.read_parquet(path, columns=["dataset_name", "seg_pos", TS])
    ids = retrieve.infer_series_ids_from_seg_pos(d.seg_pos.to_numpy())
    names = pd.read_parquet(meta).csv_name.map(select.normalize_ts_key).to_numpy()
    assert (names[ids] == d.dataset_name).all()
    assert d.groupby("dataset_name").cumcount().eq(d.seg_pos).all()
    return d, ids, names, perf


def candidates(groups, refs, dists, ids):
    """Independent reconstruction, first-seen tie order and all parent ranks."""
    sums = {}
    for pos, i in enumerate(groups):
        for j, d in zip(refs[i], dists[i]):
            hits, blocks = sums.setdefault(int(ids[j]), ([], set()))
            hits.append(d)
            blocks.add(pos)
    stats = {}
    for j, (hits, blocks) in sums.items():
        avg = float(np.mean(hits))
        stats[j] = dict(
            hits=len(hits),
            covered=len(blocks),
            positions=",".join(map(str, sorted(blocks))),
            mean=avg,
            frequency_penalty=(len(groups) / len(blocks)) * avg,
        )
    return stats


def rank(base, scope, mode):
    dest = OUT / scope / mode / base.name
    dest.mkdir(parents=True, exist_ok=True)
    train, ids, db, hpath = frame(base, "train")
    test, qids, names, tpath = frame(base, "test")
    assert set(db).isdisjoint(names)
    if scope != "id":
        assert set(map(domain, names)) == {base.name[4:]}
        assert base.name[4:] not in set(map(domain, db))
    col = TS
    if mode == "alignment":
        from ramsad.alignment_projector import load_alignment_projector, project_column_into_df

        dim, project = load_alignment_projector(base / "alignment", device="cpu")
        col = "projected"
        for df in (train, test):
            project_column_into_df(
                df, source_col=TS, out_col=col, ts_emb_dim=dim, project_fn=project, batch_size=2048
            )
    groups = retrieve.group_segment_indices_by_series(qids)
    refs, dists = retrieve.compute_segment_topk_cosine(test, train, col, col, WIDTH, 2048)
    assert len(refs) == len(test) and np.isfinite(dists).all()
    hist = table(hpath)
    assert set(hist.index) == set(db)
    # The selector sees only query names and historical detector scores.
    pd.DataFrame({"file": names}).to_csv(dest / "names.csv", index=False)
    choices = {}
    selected = {}
    audit = []
    details = [candidates(g, refs, dists, ids) for g in groups]
    for rule in ["frequency_penalty", "mean"]:
        rankings = []
        neighbors = {}
        for key, g, stats in zip(names, groups, details, strict=True):
            order, dist = retrieve.aggregate_query_series_topk(g, refs, dists, ids, WIDTH, rule)
            check = sorted(stats, key=lambda j: stats[j][rule])
            assert order == check[:WIDTH]
            np.testing.assert_allclose(dist, [stats[j][rule] for j in order], rtol=0, atol=1e-12)
            for r, j in enumerate(check, 1):
                stats[j]["rank_" + rule] = r
            neighbors[key] = db[order[:K]].tolist()
            rankings.append({"query": key, **{f"top-{i}": db[j] for i, j in enumerate(order, 1)}})
        ret = dest / f"{rule}_neighbors.csv"
        sel = dest / f"{rule}_selection.csv"
        pd.DataFrame(rankings).to_csv(ret, index=False)
        select.run_selection(
            train_perf_path=hpath,
            test_perf_path=dest / "names.csv",
            retrieval_csv=ret,
            out_csv=sel,
            k=K,
            n=1,
            perf_col="file",
            valid_threshold=-0.5,
            start_id=1,
            end_id=870,
            allowlist=None,
            verbose=False,
        )
        win = pd.read_csv(sel).set_index("time_series").selected_model
        assert win.index.is_unique and set(win.index) == set(names)
        for q in names:
            assert hist.loc[neighbors[q]].mean().idxmax() == win.at[q]
        selected[rule] = win
        choices[rule] = neighbors
    for q, stats in zip(names, details, strict=True):
        for j, s in stats.items():
            audit.append(dict(query=q, parent=db[j], **s))
    pd.DataFrame(audit).to_csv(dest / "ranks.csv", index=False)
    # Only now reveal the stored VUS for these queries.
    truth = table(tpath)
    assert set(truth.index) == set(names)
    prior = pd.read_csv(RESULT / scope / "decisions.csv", dtype={"neighbors": str})
    prior = prior[prior["mode"].eq(mode)].set_index("query")
    gb = hist.mean().idxmax()
    records = []
    for q, g in zip(names, groups, strict=True):
        row = dict(
            scope=scope,
            mode=mode,
            query=q,
            domain=domain(q),
            segments=len(g),
            oracle=truth.loc[q].max(),
            global_detector=gb,
            global_vus=truth.loc[q, gb],
        )
        sets = []
        for short, rule in [("on", "frequency_penalty"), ("off", "mean")]:
            model = selected[rule].at[q]
            score = truth.loc[q, model]
            nbs = choices[rule][q]
            sets.append(set(nbs))
            row[short + "_neighbors"] = " ".join(s[:3] for s in nbs)
            row[short + "_model"] = model
            row[short + "_missing"] = pd.isna(score)
            row[short + "_vus"] = 0.0 if pd.isna(score) else score
            row[short + "_regret"] = row["oracle"] - row[short + "_vus"]
        assert prior.at[q, "neighbors"] == row["on_neighbors"]
        assert prior.at[q, "detector"] == row["on_model"]
        assert abs(prior.at[q, "vus"] - row["on_vus"]) < 1e-12
        row["order_changed"] = row["on_neighbors"] != row["off_neighbors"]
        row["set_changed"] = sets[0] != sets[1]
        row["choice_changed"] = row["on_model"] != row["off_model"]
        row["delta"] = row["off_vus"] - row["on_vus"]
        if len(g) == 1:
            assert not row["order_changed"] and row["delta"] == 0
        records.append(row)
    print(scope, mode, base.name, len(records), "checked", flush=True)
    return records


def main():
    start = time.monotonic()
    print("Upstream", PIN, "k", K, "width", WIDTH)
    OUT.mkdir(parents=True, exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for scope in ("id", "fixed", "ood"):
        bases = [WORK / "id"] if scope == "id" else sorted((WORK / scope).glob("OOD_*"))
        assert len(bases) == (1 if scope == "id" else 9)
        for mode in ("chronos", "alignment"):
            for base in bases:
                all_rows.extend(rank(base, scope, mode))
    pairs = pd.DataFrame(all_rows)
    assert not pairs.duplicated(["scope", "mode", "query"]).any()
    assert len(pairs) == 2 * (251 + 251 + 870)
    pairs.to_csv(OUT / "pairs.csv", index=False)
    print("PASS", len(pairs), "pairs in", round(time.monotonic() - start, 2), "seconds")


if __name__ == "__main__":
    main()
