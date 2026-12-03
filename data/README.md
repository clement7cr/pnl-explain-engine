# Data

The pipeline runs on **simulated** market data by default, so anyone can reproduce every result without a data licence.

It can also run on **real market data from LSEG Workspace (Refinitiv)**:

1. Open Workspace, search for **CodeBook**, and run [`scripts/lseg_codebook_export.py`](../scripts/lseg_codebook_export.py) in a notebook.
2. Download the `refinitiv_compact.csv.gz` it writes, gunzip it, and save it as `data/raw/refinitiv_compact.csv`.
3. Run, for example:

```bash
pnl-explain run --market-data data/raw/refinitiv_compact.csv --start 2019-10-02
pnl-explain benchmark --market-data data/raw/refinitiv_compact.csv --windows 2019-10-02,2021-09-14,2023-08-22 --seeds 100-103
```

| Series | LSEG instrument codes (RICs) | Used for |
|---|---|---|
| EURO STOXX 50, CAC 40 closes | `.STOXX50E`, `.FCHI` | equity spots |
| VSTOXX sub-indices (1M to 24M) | `.V6I1` ... `.V6I8` | ATM implied-vol term structure |
| €STR OIS par rates (1M to 30Y) | `EUREST1M=` ... `EUREST30Y=` | EUR zero curve (bootstrapped) |

**Licensed data must never be committed.** Everything in `data/raw/` and any `*.csv`, `*.parquet` or `*.xlsx` file in this folder is git-ignored. Publish only derived, aggregated results, and only if your data licence allows it.
