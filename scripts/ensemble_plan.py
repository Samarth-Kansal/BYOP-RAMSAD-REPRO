"""Run N=10 ranking and inventory required pointwise predictions, without running detectors."""

import sys
import pandas as pd
from prepare_benchmark import WORK, RESULT
from run_alignment import files
from ramsad import select
from ramsad.ensemble import tsbad_name


def plan(scope):
    bases = sorted((WORK / scope).glob("OOD_*")) if scope in ("fixed", "ood") else [WORK / scope]
    root = WORK / "evaluation/alignment"
    pieces = []
    for base in bases:
        out = root / base.relative_to(WORK).parent / base.name.lower()
        sel = out / "top10.csv"
        select.run_selection(
            train_perf_path=files(base, "train")[2],
            test_perf_path=files(base, "test")[2],
            retrieval_csv=out / "neighbors.csv",
            out_csv=sel,
            k=6,
            n=10,
            perf_col="file",
            valid_threshold=-0.5,
            start_id=1,
            end_id=870,
            allowlist=None,
            verbose=False,
        )
        pieces.append(pd.read_csv(sel))
    ranked = pd.concat(pieces).set_index("time_series").sort_index()
    orig = pd.read_csv(RESULT / scope / "decisions.csv")
    orig = orig[orig["mode"] == "alignment"].set_index("query").sort_index()
    assert ranked.index.is_unique and ranked.index.tolist() == orig.index.tolist()
    assert (ranked.selected_models.str.replace(";", "|") == orig.top10).all()
    assert (ranked.selected_model == orig.detector).all()
    ranked[["selected_model", "selected_models"]].to_csv(RESULT / scope / "ensemble_selection.csv")
    tasks = ranked.selected_models.str.split(";").explode().rename("detector").reset_index()
    tasks["name"] = tasks.detector.map(tsbad_name)
    return tasks


if __name__ == "__main__":
    specs = sys.argv[1:] or ["id", "fixed", "ood"]
    tasks = {s: plan(s) for s in specs}
    if len(specs) > 1:
        tasks["union"] = pd.concat(tasks.values()).drop_duplicates()
    rows = pd.read_csv(WORK / "inputs.csv").set_index("series").rows
    info = []
    for key, data in tasks.items():
        data = data.copy()
        data["points"] = data.time_series.map(rows)
        assert data.points.notna().all()
        data["file"] = data.name + "/" + data.time_series + ".npy"
        data.to_csv(WORK / f"{key}_score_manifest.csv", index=False)
        n = data.points.sum()
        info.append(
            dict(
                scope=key,
                pairs=len(data),
                distinct_detectors=data.name.nunique(),
                time_points=n,
                fp32_MiB=n * 4 / 2**20,
                fp64_MiB=n * 8 / 2**20,
            )
        )
    print(pd.DataFrame(info).to_string(index=False))
    pd.DataFrame(info).to_csv(RESULT / "ensemble_workload.csv", index=False)
