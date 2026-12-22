"""Tabular outputs: the daily PnL control report, drill-down and run summary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..pipeline import PipelineResult

OURS = "Market-conditioned (ours)"


def daily_report(res: PipelineResult, detector: str = OURS) -> pd.DataFrame:
    """One row per day and desk: HPL, explain by Greek, unexplained, alarm.

    This is the table a PnL analyst reads every morning.
    """
    rows = []
    ratio = res.ratios[detector]
    for desk in res.hpl_prod.columns:
        comp = res.explain_components[desk]
        df = pd.DataFrame(
            {
                "desk": desk,
                "hpl": res.hpl_prod[desk],
                "theta": comp["theta"],
                "delta": comp["delta"],
                "gamma": comp["gamma"],
                "vega": comp["vega"],
                "vanna": comp["vanna"],
                "volga": comp["volga"],
                "rates": comp["rates_delta"] + comp["rates_convexity"],
                "explained": res.rtpl[desk],
                "unexplained": res.unexplained_prod[desk],
            }
        )
        df["alarm_ratio"] = ratio.to_numpy()
        df["alarm"] = df["alarm_ratio"] > 1.0
        rows.append(df)
    out = pd.concat(rows).rename_axis("date").reset_index()
    return out.sort_values(["date", "desk"]).reset_index(drop=True)


def top_unexplained_trades(res: PipelineResult, day: int, n: int = 5) -> pd.DataFrame:
    """Drill-down: the trades driving the unexplained PnL on a given day."""
    row = res.per_trade_unexplained.iloc[day]
    top = row.abs().sort_values(ascending=False).head(n).index
    info = res.book.to_frame()
    now = res.market.states[day].time
    by_id = {t.trade_id: t.instrument for t in res.book.trades}
    return pd.DataFrame(
        {
            "desk": info.loc[top, "desk"],
            "instrument": info.loc[top, "instrument"],
            "years_to_maturity": [round(by_id[t].maturity - now, 2) for t in top],
            "quantity_risk": info.loc[top, "quantity"],
            "quantity_fo": res.fo.quantities[day, [res.book.trade_ids.index(t) for t in top]],
            "unexplained_eur": row[top].round(0),
        }
    )


def run_summary(res: PipelineResult) -> dict:
    lv = res.explain_levels
    pla = res.pla[res.pla.level == res.config.explain_level]
    return {
        "seed": res.config.seed,
        "n_days": len(res.dates),
        "n_trades": len(res.book),
        "n_incidents": len(res.fo.incidents),
        "n_material_incidents_eval": int(res.eval_labels["is_incident_day"][res.eval_mask].sum()),
        "market_event_days": [str(res.dates[d].date()) for d in res.market.market_event_days],
        "explain_unexplained_ratio": {
            f"{r.desk}/{r.level}": round(float(r.unexplained_ratio), 4) for r in lv.itertuples()
        },
        "pla": {f"{r.desk}/{r.hpl_source}": {"spearman": round(r.spearman, 4), "ks": round(r.ks, 4), "zone": r.zone} for r in pla.itertuples()},
        "detection": json.loads(res.metrics.to_json(orient="index")),
    }


def write_outputs(res: PipelineResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    daily_report(res).to_csv(out_dir / "daily_pnl_report.csv", index=False, float_format="%.2f")
    inc = res.fo.incidents_frame()
    inc["date"] = [res.dates[d].date() for d in inc["day"]]
    inc["break_eur"] = [round(float(res.break_size.iloc[d])) for d in inc["day"]]
    inc["detected_by_ours"] = [bool(res.ratios[OURS].iloc[d] > 1.0) if not np.isnan(res.ratios[OURS].iloc[d]) else None for d in inc["day"]]
    inc.to_csv(out_dir / "incidents.csv")
    res.metrics.to_csv(out_dir / "detection_metrics.csv", float_format="%.4f")
    res.detection_types.to_csv(out_dir / "detection_by_type.csv", float_format="%.3f")
    res.detection_sizes.to_csv(out_dir / "detection_by_size.csv", float_format="%.3f")
    res.pla.to_csv(out_dir / "pla_test.csv", index=False, float_format="%.4f")
    res.explain_levels.to_csv(out_dir / "explain_levels.csv", index=False, float_format="%.4f")
    res.book.to_frame(res.market.states[0]).to_csv(out_dir / "book.csv", float_format="%.2f")
    (out_dir / "summary.json").write_text(json.dumps(run_summary(res), indent=2, default=str))
