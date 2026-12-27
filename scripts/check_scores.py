"""Verify selections against original unrounded table reads and compare paired outcomes."""

from prepare_benchmark import WORK, RESULT, RAW
from evaluate_benchmark import table
import pandas as pd
import numpy as np
import sys


def verify(scope):
    tables = [table(RAW / "VUS" / f"{s}.csv") for s in ("train", "test")]
    scores = pd.concat(tables)
    assert scores.index.is_unique and len(scores) == 870
    assert scores.notna().sum().sum() == 870 * 32 - 48
    byid = {s[:3]: s for s in scores.index}
    assert len(byid) == len(scores)
    checks = []
    for mode in ["chronos", "alignment"]:
        base = WORK / "evaluation" / mode / scope
        paths = (
            sorted(base.glob("ood_*/verified.csv"))
            if scope in ("fixed", "ood")
            else [base / "verified.csv"]
        )
        assert len(paths) == (9 if scope in ("fixed", "ood") else 1)
        df = pd.concat(pd.read_csv(f, dtype={"neighbors": str}) for f in paths)
        original = scores.to_numpy()
        indices = {s: i for i, s in enumerate(scores.index)}
        winners = []
        for item in df.itertuples():
            selected = [indices[byid[key]] for key in item.neighbors.split()]
            vals = original[selected]
            mask = np.isfinite(vals)
            n = mask.sum(axis=0)
            avgs = np.divide(np.nansum(vals, axis=0), n, out=np.full(32, -1.0), where=n > 0)
            winners.append(scores.columns[avgs.argmax()])
        actual = np.array([scores.at[q, m] for q, m in zip(df["query"], df.detector)])
        np.testing.assert_allclose(np.nan_to_num(actual), df.vus, atol=1e-12, rtol=0)
        assert np.array_equal(winners, df.detector.to_numpy())
        checks.append(
            dict(
                scope=scope,
                mode=mode,
                verified=len(df),
                missing_scores=int(np.isnan(actual).sum()),
                k6_fewer_than_six=int(((df.k == 6) & (df.used < 6)).sum()),
            )
        )
    result = pd.DataFrame(checks)
    print(result.to_string(index=False))
    result.to_csv(RESULT / scope / "score_checks.csv", index=False)


if __name__ == "__main__":
    for scope in sys.argv[1:] or ["pilot", "id", "fixed", "ood"]:
        verify(scope)
