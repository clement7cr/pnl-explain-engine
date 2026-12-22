"""Command-line interface.

    pnl-explain run        --seed 42 --out outputs/run --figures docs/figures
    pnl-explain benchmark  --seeds 100-109 --out outputs/benchmark --figures docs/figures
    pnl-explain drilldown  --seed 42 --day 206
    pnl-explain var        --market-data data/raw/refinitiv_compact.csv --windows 2019-10-02,... --seeds 100-103
    pnl-explain ima        --market-data data/raw/refinitiv_compact.csv --windows 2024-12-18 --var-results ...
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RunConfig
from .pipeline import MATERIALITY_EUR, run_pipeline
from .reporting import OURS, plots, top_unexplained_trades, write_outputs


def _parse_seeds(text: str) -> list[int]:
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",")]


def _config(seed: int, market_data: str | None, start: str | None, surfaces: str | None = None) -> RunConfig:
    """With real surfaces, the official explain uses the vol move at each option's strike (L6)."""
    level = "L6_strike" if surfaces else "L5_cross"
    return replace(RunConfig(), seed=seed, market_data=market_data, market_start=start, market_surfaces=surfaces, explain_level=level)


def cmd_run(args: argparse.Namespace) -> None:
    t0 = time.time()
    res = run_pipeline(_config(args.seed, args.market_data, args.start, args.surfaces), verbose=True)
    out = Path(args.out)
    write_outputs(res, out)
    if args.figures:
        fig_dir = Path(args.figures)
        plots.plot_explain_levels(res.explain_levels, fig_dir / "explain_levels.png")
        worst_event = max(res.market.market_event_days, key=lambda d: abs(res.hpl_clean["EQD"].iloc[d]))
        plots.plot_attribution_waterfall(
            res.explain_components, res.hpl_clean["EQD"], "EQD", res.dates[worst_event], fig_dir / "attribution_waterfall.png"
        )
        alarms = res.ratios[OURS].fillna(0) > 1.0
        plots.plot_unexplained_timeline(
            res.unexplained_prod,
            res.desk_break,
            res.eval_labels,
            alarms,
            res.market.market_event_days,
            res.config.detection.initial_train_days,
            MATERIALITY_EUR,
            fig_dir / "unexplained_timeline.png",
        )
        plots.plot_pla(res.hpl_clean, res.hpl_prod, res.rtpl, res.pla, res.config.pla_window, fig_dir / "pla_scatter.png",
                       res.config.explain_level)
        plots.plot_pr_curves(res.ratios, res.eval_labels, res.eval_mask, fig_dir / "pr_curves.png")
    pd.set_option("display.width", 200)
    cols = ["average_precision", "precision", "recall", "incident_day_detection", "false_alarm_rate_clean_days", "alarms_on_market_events"]
    print("\nDetection (out-of-sample):")
    print(res.metrics[cols].astype(float).round(3).to_string())
    print(f"\nOutputs written to {out.resolve()}  ({time.time() - t0:.0f}s)")


def cmd_benchmark(args: argparse.Namespace) -> None:
    rows, level_rows = [], []
    windows = args.windows.split(",") if args.windows else [None]
    for start in windows:
        for seed in _parse_seeds(args.seeds):
            t0 = time.time()
            res = run_pipeline(_config(seed, args.market_data, start, args.surfaces))
            for name, m in res.metrics.iterrows():
                rows.append({"window": start or "simulated", "seed": seed, "detector": name, **m.to_dict()})
            level_rows.append(res.explain_levels.assign(window=start or "simulated", seed=seed))
            ours = res.metrics.loc[OURS]
            label = f"window {start} " if start else ""
            print(f"{label}seed {seed}: AP ours={ours.average_precision:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    bench = pd.DataFrame(rows)
    levels = pd.concat(level_rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    levels.to_csv(out / "explain_levels_by_seed.csv", index=False, float_format="%.5f")
    bench.to_csv(out / "benchmark_by_seed.csv", index=False, float_format="%.4f")
    cols = ["average_precision", "precision", "recall", "incident_day_detection", "false_alarm_rate_clean_days", "alarms_on_market_events"]
    summary = bench.groupby("detector")[cols].agg(["mean", "std"])
    summary.to_csv(out / "benchmark_summary.csv", float_format="%.4f")
    totals = bench.groupby("detector")[["alarms_on_market_events", "n_market_events"]].sum()
    totals.to_csv(out / "benchmark_market_events.csv")
    if args.figures:
        if args.market_data:
            n = bench.groupby(["window", "seed"]).ngroups
            plots.plot_benchmark(bench, Path(args.figures) / "benchmark_real_market.png",
                                 f"Real market (LSEG data): mean +/- std over {n} runs "
                                 f"({bench['window'].nunique()} windows x {bench['seed'].nunique()} books)")
        else:
            plots.plot_benchmark(bench, Path(args.figures) / "benchmark.png")
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())
    print(totals.to_string())


def cmd_drilldown(args: argparse.Namespace) -> None:
    res = run_pipeline(_config(args.seed, args.market_data, args.start, args.surfaces))
    day = args.day
    print(f"{res.dates[day]:%Y-%m-%d}  unexplained by desk:")
    print(res.unexplained_prod.iloc[day].round(0).to_string())
    print("\nTop trades by unexplained PnL:")
    print(top_unexplained_trades(res, day, n=args.n).to_string())
    inc = [i for i in res.fo.incidents if i.day in (day, day - 1)]
    if inc:
        print("\nGround truth (simulation only):", "; ".join(f"{i.type} on {i.target} ({i.detail})" for i in inc))


def cmd_var(args: argparse.Namespace) -> None:
    from . import var_backtest

    windows = [w.strip() for w in args.windows.split(",")]
    summary = var_backtest.run(args.market_data, windows, _parse_seeds(args.seeds), args.out)
    book = summary[summary.desk == "BOOK"]
    print(book.groupby("model")[["exceptions_99", "exceptions_975", "kupiec_p", "es_z2"]].mean().round(3).to_string())
    if args.figures:
        plots.plot_var_backtest(Path(args.out), Path(args.figures))


def cmd_ima(args: argparse.Namespace) -> None:
    from . import frtb_ima

    windows = [w.strip() for w in args.windows.split(",")]
    tab = frtb_ima.run_report(args.market_data, windows, _parse_seeds(args.seeds), args.var_results, args.out)
    print(tab.drop(columns=["stress_window"]).round(0).to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pnl-explain", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="run the full pipeline once")
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--out", default="outputs/run")
    p_run.add_argument("--figures", default=None, help="folder for the README figures")
    p_run.add_argument("--market-data", default=None, help="LSEG compact CSV (real market instead of simulated)")
    p_run.add_argument("--start", default=None, help="first date of the real-market window, e.g. 2020-01-02")
    p_run.set_defaults(func=cmd_run)

    p_b = sub.add_parser("benchmark", help="run the pipeline on several seeds")
    p_b.add_argument("--seeds", default="100-109", help="e.g. 100-109 or 1,2,3")
    p_b.add_argument("--out", default="outputs/benchmark")
    p_b.add_argument("--figures", default=None)
    p_b.add_argument("--market-data", default=None, help="LSEG compact CSV (real market instead of simulated)")
    p_b.add_argument("--windows", default=None, help="comma-separated start dates of real-market windows")
    p_b.set_defaults(func=cmd_benchmark)

    p_d = sub.add_parser("drilldown", help="explain the unexplained PnL of one day, trade by trade")
    p_d.add_argument("--seed", type=int, default=42)
    p_d.add_argument("--day", type=int, required=True, help="business-day index")
    p_d.add_argument("--n", type=int, default=5)
    p_d.add_argument("--market-data", default=None)
    p_d.add_argument("--start", default=None)
    p_d.set_defaults(func=cmd_drilldown)

    p_v = sub.add_parser("var", help="VaR / ES of the book and their backtests on real-market windows")
    p_v.add_argument("--market-data", required=True, help="LSEG compact CSV")
    p_v.add_argument("--windows", required=True, help="comma-separated start dates of 500-day windows")
    p_v.add_argument("--seeds", default="100-103")
    p_v.add_argument("--out", default="outputs/var")
    p_v.add_argument("--figures", default=None)
    p_v.set_defaults(func=cmd_var)

    p_i = sub.add_parser("ima", help="FRTB IMA capital of the book on the last day of real-market windows")
    p_i.add_argument("--market-data", required=True)
    p_i.add_argument("--windows", required=True)
    p_i.add_argument("--seeds", default="100-103")
    p_i.add_argument("--var-results", default=None, help="var_backtest.csv of `pnl-explain var` (backtesting add-on)")
    p_i.add_argument("--out", default="outputs/ima")
    p_i.set_defaults(func=cmd_ima)

    for p in (p_run, p_b, p_d):
        p.add_argument("--surfaces", default=None, help="LSEG implied-vol surfaces by strike (with --market-data)")

    args = parser.parse_args(argv)
    np.seterr(all="ignore")
    args.func(args)


if __name__ == "__main__":
    main()
