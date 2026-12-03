"""Export the market data used by the real-market runs, from LSEG Workspace CodeBook.

Run this in a CodeBook notebook (Workspace > search "CodeBook"), where the LSEG Data
Library is pre-installed and authenticated. It writes ``refinitiv_compact.csv.gz`` (one
column per instrument, one row per business day) in the CodeBook home folder: download it
and save it as ``data/raw/refinitiv_compact.csv`` (gunzipped) in this repository.

Licensed data: keep it out of version control (``data/raw/`` is git-ignored) and check
that your licence allows the export.

Note: CodeBook restricts some imports (``os`` for instance); this script only uses pandas.
"""

try:
    import lseg.data as ld
except Exception:  # older CodeBook images ship the v1 library
    import refinitiv.data as ld
import pandas as pd

START = "2018-01-01"
END = pd.Timestamp.today().strftime("%Y-%m-%d")
TENORS = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y"]
RICS = (
    [".STOXX50E", ".FCHI"]  # EURO STOXX 50, CAC 40
    + [".V2TX"] + [f".V6I{i}" for i in range(1, 9)]  # VSTOXX and its 1M ... 24M sub-indices
    + [f"EUREST{t}=" for t in TENORS]  # EUR €STR OIS par rates
    + [f"EURAB6E{t}=" for t in TENORS[3:]]  # EUR swaps vs 6M Euribor (pre-€STR history)
    + [f"USDSROIS{t}=" for t in TENORS]  # USD SOFR OIS par rates
    + ["EUR="]  # EUR/USD
    + ["BNPP.PA", "SOGN.PA", "TTEF.PA", "ORAN.PA", "CARR.PA"]  # single names (project 2)
)
PREFERRED_FIELDS = ["TRDPRC_1", "MID_PRICE", "OFF_CLOSE", "HST_CLOSE", "SETTLE", "BID"]

ld.open_session()
columns, report = {}, []
for ric in RICS:
    try:
        df = ld.get_history(universe=ric, interval="daily", start=START, end=END)
        df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
        field = next((f for f in PREFERRED_FIELDS if f in df.columns), df.columns[0])
        columns[ric] = df[field]
        report.append((ric, field, len(df), str(df.index.min())[:10], str(df.index.max())[:10]))
    except Exception as exc:  # report and continue
        report.append((ric, "ERROR", 0, "", str(exc)[:60]))

wide = pd.DataFrame(columns).sort_index()
wide.index.name = "date"
wide.to_csv("refinitiv_compact.csv.gz", compression="gzip", float_format="%.6g")
print(pd.DataFrame(report, columns=["ric", "field", "rows", "first", "last"]).to_string(index=False))
print("written:", wide.shape)
