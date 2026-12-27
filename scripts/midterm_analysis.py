"""Post-selection label audit and paired summaries for the proposal's midterm."""

from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/reproduction"
OUT = ROOT / "outputs/midterm"
DEST = ROOT / "results/midterm"
SIZE = 8192


def inspect_labels():
    meta = pd.read_csv(CACHE / "inputs.csv")
    assert len(meta) == 870 and meta.series.is_unique
    meta["duplicate"] = meta.groupby("input_sha256").role.transform("nunique") > 1
    series = []
    segments = []
    for role, rows in meta.groupby("role"):
        cached = pd.read_parquet(
            CACHE / "id" / f"{role}_segments.parquet",
            columns=["dataset_name", "seg_pos", "mask", "label"],
        ).groupby("dataset_name")
        for row in rows.itertuples():
            path = ROOT.parent / "RAMSAD/data/raw" / role.title() / (row.series + ".csv")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row.raw_sha256
            labels = pd.read_csv(path, usecols=["Label"]).Label
            assert labels.isin([0, 1]).all() and len(labels) == row.rows
            y = labels.to_numpy(dtype=int)
            starts = np.arange(0, len(y), SIZE)
            lengths = np.diff(np.append(starts, len(y)))
            counts = np.add.reduceat(y, starts)
            saved = cached.get_group(row.series)
            assert len(starts) == row.segments
            np.testing.assert_array_equal(saved.seg_pos, np.arange(len(starts)))
            np.testing.assert_array_equal(saved.label, y[starts])
            np.testing.assert_array_equal(saved["mask"].map(np.sum), lengths)
            assert counts.sum() == y.sum()
            for pos, (n, k) in enumerate(zip(lengths, counts)):
                segments.append(
                    dict(
                        role=role,
                        query=row.series,
                        pos=pos,
                        points=n,
                        positive=k,
                        first=y[starts[pos]],
                        affected=k > 0,
                    )
                )
            series.append(
                dict(
                    role=role,
                    query=row.series,
                    points=len(y),
                    positive=y.sum(),
                    point_share=y.mean(),
                    segments=len(counts),
                    affected=(counts > 0).sum(),
                    block_share=(counts > 0).mean(),
                    duplicate=row.duplicate,
                )
            )
    s = pd.DataFrame(series)
    s["length_bin"] = pd.cut(
        s.segments, [0, 1, 2, 5, 10, np.inf], labels=["1", "2", "3-5", "6-10", "11+"]
    )
    s["point_bin"] = pd.cut(
        s.point_share, [-1, 0, 0.01, 0.05, 0.10, 1], labels=["none", "to1", "to5", "to10", "over10"]
    )
    s["block_bin"] = np.select(
        [s.block_share == 0, s.block_share <= 0.25, s.block_share <= 0.5, s.block_share < 1],
        ["none", "quarter", "half", "mixed"],
        default="all_blocks",
    )
    b = pd.DataFrame(segments)
    for name, t in [("series", s), ("segments", b)]:
        t.to_csv(DEST / f"{name}.csv", index=False)
    print(s.groupby("role")[["points", "positive", "segments", "affected"]].sum())
    print("First point detects", b.groupby("role")["first"].sum())
    for key in ["length_bin", "point_bin", "block_bin"]:
        print(pd.crosstab(s[key], s.role))
    return s, b


def compare(pairs, s):
    d = pairs.merge(s, on=["query", "segments"], validate="many_to_one", how="left")
    assert len(d) == 2744 and not d.role.isna().any()
    assert not d.duplicated(["query", "scope", "mode"]).any()
    assert d.loc[d.scope != "ood", "role"].eq("test").all()
    assert d.global_vus.notna().all()
    np.testing.assert_allclose(d.on_regret - d.off_regret, d.delta, atol=1e-12)
    assert not (d.choice_changed & ~d.set_changed).any()
    d.to_csv(DEST / "paired.csv", index=False)
    rows = []
    for (scope, mode), g in d.groupby(["scope", "mode"]):
        assert len(g) == (870 if scope == "ood" else 251)
        multi = g[g.segments > 1]
        groups = {
            "all": g,
            "single": g[g.segments == 1],
            "multi": multi,
            "three_plus": g[g.segments >= 3],
            "complete": g[~(g.on_missing | g.off_missing)],
            "one_affected_multi": multi[multi.affected == 1],
        }
        if scope == "id":
            groups["no_duplicate"] = g[~g.duplicate]
        for key in ["length_bin", "point_bin", "block_bin", "domain"]:
            frame = multi if key in ("point_bin", "block_bin") else g
            for bin_name, part in frame.groupby(key, observed=True):
                groups[key + "_" + bin_name] = part
        for group, part in groups.items():
            x = part.delta.to_numpy()
            rec = dict(
                scope=scope,
                mode=mode,
                group=group,
                n=len(x),
                wins=(x > 0).sum(),
                losses=(x < 0).sum(),
                ties=(x == 0).sum(),
            )
            for key in [
                "oracle",
                "global_vus",
                "on_vus",
                "off_vus",
                "delta",
                "on_regret",
                "off_regret",
            ]:
                rec[key] = part[key].mean()
            for key in ["order_changed", "set_changed", "choice_changed", "on_missing", "off_missing"]:
                rec[key] = part[key].sum()
            if group in ["all", "multi"]:
                rng = np.random.default_rng(42)
                draws = np.concatenate([rng.choice(x, (250, len(x))).mean(1) for _ in range(40)])
                rec["p025"], rec["p975"] = np.quantile(draws, [0.025, 0.975])
            rows.append(rec)
    summary = pd.DataFrame(rows)
    summary.to_csv(DEST / "summary.csv", index=False)
    print(summary.query("group=='all'").round(6).to_string(index=False))
    return d


def movement(b, d):
    # Only now join label positions to candidate ranks, for diagnosis.
    affected = b[b.affected].groupby("query").pos.agg(set).to_dict()
    ranks = pd.read_csv(OUT / "id/chronos/id/ranks.csv", dtype={"positions": str})

    def support(r):
        positions = set(map(int, r.positions.split(",")))
        assert len(positions) == r.covered
        a = affected.get(r.query, set())
        if positions <= a:
            return "affected_only"
        return "both" if positions & a else "clean_only"

    ranks["support"] = [support(r) for r in ranks.itertuples()]
    ranks["on"] = ranks.rank_frequency_penalty <= 6
    ranks["off"] = ranks.rank_mean <= 6
    ranks["enter"] = ~ranks.on & ranks.off
    ranks["leave"] = ranks.on & ~ranks.off
    g = d.query("scope=='id' and mode=='chronos'").set_index("query")
    assert ranks.groupby("query").enter.any().equals(g.set_changed.sort_index())
    for name, part in ranks.groupby("query"):
        for rule, key in [("on", "rank_frequency_penalty"), ("off", "rank_mean")]:
            nbs = part.sort_values(key).parent.str[:3].head(6)
            assert " ".join(nbs) == g.at[name, rule + "_neighbors"]
    ranks.to_csv(DEST / "candidate_audit.csv", index=False)
    mixed = g[(g.block_share > 0) & (g.block_share < 1)]
    subset = ranks[ranks["query"].isin(mixed.index)]
    totals = subset.groupby("support")[["on", "off", "enter", "leave"]].sum()
    totals["candidates"] = subset.groupby("support").size()
    totals["queries_with_entry"] = subset[subset.enter].groupby("support")["query"].nunique()
    totals.to_csv(DEST / "movement.csv")
    assert totals.on.sum() == totals.off.sum() == mixed.on_neighbors.str.split().str.len().sum()
    print("Mixed queries", len(mixed))
    print(totals)
    joined = mixed.copy()
    joined["affected_entry"] = joined.index.isin(
        subset.loc[subset.enter & (subset.support == "affected_only"), "query"]
    )
    print(
        joined.groupby("affected_entry").delta.agg(
            ["size", "mean", lambda x: (x > 0).sum(), lambda x: (x < 0).sum()]
        )
    )
    print("Available neighbors", g.on_neighbors.str.split().str.len().value_counts())
    # Reconstruct the historical winner and runner-up for the three walkthroughs.
    hist = pd.read_csv(CACHE / "id/train.csv")
    detectors = sorted(hist.columns[1:33])
    assert hist.columns[33] == "anomaly_len" and len(detectors) == 32
    hist = hist.set_index(hist.file.str[:3])[detectors]
    assert hist.index.is_unique
    cases = []
    for q in [next(k for k in g.index if k.startswith("023_")), g.delta.idxmin(), g.delta.idxmax()]:
        for rule in ["on", "off"]:
            ids = g.at[q, rule + "_neighbors"].split()
            top = hist.loc[ids].mean().nlargest(2)
            assert top.index[0] == g.at[q, rule + "_model"]
            cases.append(
                dict(
                    query=q,
                    rule=rule,
                    neighbors=" ".join(ids),
                    winner=top.index[0],
                    mean=top.iloc[0],
                    runner_up=top.index[1],
                    second=top.iloc[1],
                    score=g.at[q, rule + "_vus"],
                )
            )
    pd.DataFrame(cases).to_csv(DEST / "examples.csv", index=False)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    assert __debug__
    pairs = pd.read_csv(OUT / "pairs.csv")
    s, b = inspect_labels()
    d = compare(pairs, s)
    movement(b, d)
    print("PASS", len(s), "series", len(b), "blocks", len(d), "paired evaluations")
