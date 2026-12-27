
# BYOP-RAMSAD-REPRO
Reproducibility study of RAMSAD for DSG BYOP 2026–27, IIT Roorkee

## Resources

- [Original Paper](https://arxiv.org/abs/2610.20243)
- [Original Implementation](https://github.com/Hendrix8/RAMSAD)
- [Daily Progress Log](https://docs.google.com/document/d/1CrqsNREP9PSioM7ijfAyXfV5BTJV_Pee6TTQeiX9cwc/edit?usp=sharing)


## Midterm question

Does the frequency penalty improve anomaly detector selection when the retrieved
segment hits stay the same? The [retrieval experiment](scripts/midterm_retrieval.py)
compares both settings with six neighbours and a retrieval width of ten.
The [analysis](scripts/midterm_analysis.py) checks labels after selection.

### Mean VUS-PR on the 251 original test series

| Setting | Penalty on | Penalty off |
| --- | ---: | ---: |
| In-domain, Chronos-2 | 0.7459 | 0.7333 |
| In-domain, aligned | 0.7429 | 0.7075 |
| Fixed split, Chronos-2 | 0.5719 | 0.5654 |
| Fixed split, aligned | 0.5837 | 0.5647 |

The penalty increased the mean in these four comparisons. The fixed split
excludes training series from the query domain. The separate 870-query
out-of-domain evaluation uses a different query pool. See the
[paired summaries](results/midterm/summary.csv) for counts and intervals.
The [input audit](results/reproduction/diagnostic_input_sha256.csv) found
five test series with matching training inputs, so the in-domain scores
include some exact matches.

## Running the midterm analysis

Use Python 3.14 and Bash from the repository root. Start with a fresh
checkout and room for the upstream data, model weights and generated files.
The fetch script creates a sibling RAMSAD directory at the
[pinned revision](scripts/upstream.commit). Expand the sample checkout
to the complete training and test splits before running the benchmark.

```bash
bash scripts/fetch_upstream.sh
git -C ../RAMSAD sparse-checkout add --no-cone '/data/raw/Train/' '/data/raw/Test/'
python3.14 -m venv .venv-alignment
source .venv-alignment/bin/activate
python -m pip install -r requirements-alignment.txt
python scripts/chronos_model.py
python scripts/mpnet_model.py
bash scripts/run_full.sh
python scripts/summarize_benchmark.py id fixed ood
python scripts/audit_inputs.py
python scripts/midterm_retrieval.py
python scripts/midterm_analysis.py
```

These commands describe the intended full workflow. A clean end-to-end rerun
of this checkout remains unverified. The saved tables can be inspected
without downloading the models.

## Attribution

The RAMSAD authors developed the original implementation. I used AI assistance
for dependency setup, reproduction scripts, analysis and documentation.
