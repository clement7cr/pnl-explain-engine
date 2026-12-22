"""Static figures for the README (matplotlib, light theme, colour-blind-safe palette)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

# Validated categorical palette (fixed order, never cycled) and neutral inks
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
POS, NEG = "#257de0", "#ec4647"  # diverging poles for signed PnL

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "font.size": 9.5,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _eur(x: float) -> str:
    a = abs(x)
    if a >= 1e6:
        return f"{x / 1e6:,.1f}m"
    if a >= 1e3:
        return f"{x / 1e3:,.0f}k"
    return f"{x:,.0f}"


def plot_explain_levels(levels: pd.DataFrame, path: Path) -> None:
    """Unexplained / HPL volatility per explain level, one panel per desk."""
    desks = list(dict.fromkeys(levels["desk"]))
    fig, axes = plt.subplots(1, len(desks), figsize=(9.5, 3.2), sharey=True)
    for ax, desk in zip(np.atleast_1d(axes), desks, strict=False):
        sub = levels[levels["desk"] == desk]
        y = np.arange(len(sub))[::-1]
        vals = sub["unexplained_ratio"].to_numpy() * 100
        colors = [MUTED] * (len(sub) - 1) + [SERIES[0]]
        ax.barh(y, vals, color=colors, height=0.6)
        for yi, v in zip(y, vals, strict=False):
            ax.text(v + 1.5, yi, f"{v:.1f}%", va="center", color=TEXT, fontsize=8.5)
        ax.set_yticks(y, [lvl.replace("_", " ") for lvl in sub["level"]])
        ax.set_xlim(0, max(115, vals.max() + 15))
        ax.set_title(f"{desk} desk")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("std(unexplained) / std(HPL), %")
    fig.suptitle(
        "Each risk factor added to the explain shrinks the unexplained PnL", x=0.01, ha="left", fontsize=11, color=TEXT
    )
    fig.tight_layout()
    _save(fig, path)


def plot_attribution_waterfall(components: pd.DataFrame, hpl: pd.Series, desk: str, day: pd.Timestamp, path: Path) -> None:
    """Waterfall of the explain on one day: Greeks -> unexplained -> full-reval PnL."""
    comp = components.loc[day, desk]
    steps = [
        ("theta", comp["theta"]),
        ("delta", comp["delta"]),
        ("gamma", comp["gamma"]),
        ("vega", comp["vega"]),
        ("vanna", comp["vanna"]),
        ("volga", comp["volga"]),
        ("rates", comp["rates_delta"] + comp["rates_convexity"]),
    ]
    total = float(hpl.loc[day])
    steps.append(("unexplained", total - sum(v for _, v in steps)))
    levels = np.cumsum([0.0] + [v for _, v in steps])
    span = max(levels.max(), 0.0) - min(levels.min(), total, 0.0)
    pad = 0.03 * span

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for i, (name, v) in enumerate(steps):
        color = MUTED if name == "unexplained" else (POS if v >= 0 else NEG)
        bottom = levels[i]
        ax.bar(i, v, bottom=bottom, color=color, width=0.62)
        end = bottom + v
        ax.text(i, end + (pad if v >= 0 else -pad), _eur(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=TEXT)
        if i < len(steps) - 1:
            ax.plot([i + 0.31, i + 0.69], [end, end], color=MUTED, linewidth=0.8)
    n = len(steps)
    ax.bar(n, total, color="#4d4d4d", width=0.62)
    ax.text(n, total + (pad if total >= 0 else -pad), _eur(total), ha="center", va="bottom" if total >= 0 else "top",
            fontsize=8.5, color=TEXT, fontweight="bold")
    ax.axhline(0, color=MUTED, linewidth=0.8)
    lo = min(levels.min(), total, 0.0) - 4 * pad
    hi = max(levels.max(), total, 0.0) + 4 * pad
    ax.set_ylim(lo, hi)
    ax.set_xticks(range(n + 1), [s for s, _ in steps] + ["full reval\nPnL"])
    ax.yaxis.set_major_formatter(lambda x, _: _eur(x))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("EUR")
    ax.set_title(f"{desk} desk PnL explain on {day:%d %b %Y} (genuine market stress day)")
    _save(fig, path)


def plot_unexplained_timeline(
    unexplained: pd.DataFrame,
    desk_break: pd.DataFrame,
    eval_labels: pd.DataFrame,
    alarms: pd.Series,
    market_event_days: list[int],
    first_eval_day: int,
    materiality: float,
    path: Path,
) -> None:
    """Production unexplained PnL per desk, material incidents marked detected / missed."""
    dates = unexplained.index
    desks = list(unexplained.columns)
    fig, axes = plt.subplots(len(desks), 1, figsize=(10, 2.8 * len(desks)), sharex=True)
    inc = eval_labels["is_incident_day"].to_numpy()
    in_eval = np.arange(len(dates)) >= first_eval_day
    alarm = alarms.to_numpy()
    for ax, desk in zip(np.atleast_1d(axes), desks, strict=False):
        u = unexplained[desk].to_numpy()
        hits_desk = desk_break[desk].to_numpy() > materiality
        ax.axvspan(dates[0], dates[first_eval_day - 1], color="#f2f2f2", linewidth=0)
        for d in market_event_days:
            ax.axvspan(dates[d] - pd.Timedelta(days=2), dates[d] + pd.Timedelta(days=2), color=SERIES[6], alpha=0.25, linewidth=0)
        ax.plot(dates, u, color=SERIES[0], linewidth=1.0, label="unexplained PnL")
        sel = inc & in_eval & hits_desk
        ax.scatter(dates[sel & alarm], u[sel & alarm], s=44, color=SERIES[1], zorder=3,
                   edgecolor="white", linewidth=1.5, label="material incident - flagged")
        ax.scatter(dates[sel & ~alarm], u[sel & ~alarm], s=44, facecolor="white", edgecolor=SERIES[1],
                   linewidth=1.8, zorder=3, label="material incident - missed")
        ax.set_yscale("symlog", linthresh=1e5)
        ax.yaxis.set_major_formatter(lambda x, _: _eur(x))
        ax.set_title(f"{desk} desk - daily unexplained PnL, front-office feed")
        ax.set_ylabel("EUR (symlog)")
    first = np.atleast_1d(axes)[0]
    first.text(dates[first_eval_day // 2], first.get_ylim()[1] * 0.5, "initial training window", ha="center",
               color=TEXT_2, fontsize=8.5)
    handles, labels = first.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=SERIES[6], alpha=0.25))
    labels.append("genuine market stress day")
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, path)


def plot_pla(hpl_clean: pd.DataFrame, hpl_prod: pd.DataFrame, rtpl: pd.DataFrame, pla: pd.DataFrame, window: int, path: Path,
             level: str = "L5_cross") -> None:
    desks = list(rtpl.columns)
    fig, axes = plt.subplots(1, len(desks), figsize=(9.5, 3.9))
    for ax, desk in zip(np.atleast_1d(axes), desks, strict=False):
        r = rtpl[desk].iloc[-window:]
        hc, hp = hpl_clean[desk].iloc[-window:], hpl_prod[desk].iloc[-window:]
        ax.scatter(r, hc, s=10, color=SERIES[0], alpha=0.7, label="HPL vs RTPL")
        lim = np.nanmax(np.abs(np.concatenate([r, hc]))) * 1.1
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1.0, linestyle="--")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.xaxis.set_major_formatter(lambda x, _: _eur(x))
        ax.yaxis.set_major_formatter(lambda x, _: _eur(x))
        ax.set_xlabel("RTPL (risk explain), EUR")
        ax.set_ylabel("HPL (full revaluation), EUR")
        row_c = pla[(pla.desk == desk) & (pla.hpl_source == "clean") & (pla.level == level)].iloc[0]
        row_p = pla[(pla.desk == desk) & (pla.hpl_source == "production") & (pla.level == level)].iloc[0]
        ax.text(
            0.03, 0.97,
            f"clean feed:      rs={row_c.spearman:.3f}  KS={row_c.ks:.3f}  {row_c.zone}\n"
            f"with incidents: rs={row_p.spearman:.3f}  KS={row_p.ks:.3f}  {row_p.zone}",
            transform=ax.transAxes, va="top", fontsize=8, color=TEXT, family="monospace",
        )
        ax.set_title(f"{desk} desk - FRTB PLA, last {window} days")
        _ = hp  # production HPL is summarised in the annotation (outliers would crush the axes)
    fig.tight_layout()
    _save(fig, path)


DETECTOR_COLORS = {
    "Market-conditioned (ours)": SERIES[0],
    "Rule-based threshold": SERIES[1],
    "Robust Mahalanobis (MCD)": SERIES[2],
    "PCA reconstruction error": SERIES[3],
    "Gaussian mixture density": SERIES[4],
    "Isolation Forest": SERIES[6],
}


def plot_pr_curves(ratios: dict[str, pd.Series], eval_labels: pd.DataFrame, eval_mask: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    y = eval_labels["label"].to_numpy()[eval_mask]
    names = sorted(ratios, key=lambda n: "ours" not in n)
    for name in names:
        p, r, _ = precision_recall_curve(y, ratios[name].to_numpy()[eval_mask])
        lw = 2.6 if "ours" in name else 1.6
        ax.plot(r, p, color=DETECTOR_COLORS.get(name, MUTED), linewidth=lw, label=name, drawstyle="steps-post")
    ax.axhline(y.mean(), color=MUTED, linewidth=1.0, linestyle="--")
    ax.text(0.99, y.mean() + 0.02, "random detector", color=TEXT_2, fontsize=8, ha="right")
    ax.set_xlabel("recall (share of incident days flagged)")
    ax.set_ylabel("precision (share of alarms that are real)")
    ax.set_xlim(0, 1.01)
    ax.set_ylim(0, 1.04)
    ax.set_title("Precision-recall, out-of-sample walk-forward period")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    _save(fig, path)


def plot_benchmark(bench: pd.DataFrame, path: Path, title: str | None = None) -> None:
    """Mean +/- std across seeds: average precision and incident detection vs false alarms."""
    g = bench.groupby("detector")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True)
    order = mean["average_precision"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    colors = [SERIES[0] if "ours" in d else MUTED for d in order]
    y = np.arange(len(order))
    for ax, col, panel_title in (
        (axes[0], "average_precision", "Average precision (PR-AUC)"),
        (axes[1], "incident_day_detection", "Material incidents caught on the day"),
    ):
        m, s = mean.loc[order, col].to_numpy(), std.loc[order, col].to_numpy()
        ax.barh(y, m, xerr=s, color=colors, height=0.6, error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
        for yi, v in zip(y, m, strict=False):
            ax.text(min(v + 0.02, 1.02), yi + 0.28, f"{v:.2f}", fontsize=8, color=TEXT)
        ax.set_yticks(y, order if ax is axes[0] else [""] * len(order))
        ax.set_xlim(0, 1.1)
        ax.grid(axis="y", visible=False)
        ax.set_title(panel_title)
    n = bench.groupby([c for c in ("window", "seed") if c in bench.columns]).ngroups
    title = title or f"Held-out benchmark: mean +/- std over {n} independent simulated years"
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    _save(fig, path)


MODEL_LABEL = {"hs_full": "historical simulation", "hs_taylor": "historical simulation, Taylor (RTPL)",
               "fhs_full": "filtered historical simulation"}


def plot_var_backtest(out_dir: Path, fig_dir: Path, window: str | None = None, seed: int | None = None) -> None:
    """Two figures: the daily PnL against minus the VaR for one book and year, and the exceptions of
    every book and backtest year against the Basel traffic light."""
    daily = pd.read_csv(Path(out_dir) / "var_daily.csv", parse_dates=["date", "pnl_date"])
    summary = pd.read_csv(Path(out_dir) / "var_backtest.csv")
    windows = list(dict.fromkeys(daily["window"]))
    window = window or (windows[-2] if len(windows) > 1 else windows[0])
    seed = seed or int(daily["seed"].min())

    d = daily[(daily.window == window) & (daily.seed == seed) & (daily.desk == "BOOK")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    pnl = d[d.model == "hs_full"].set_index("pnl_date")["pnl_next"] / 1e6
    ax.bar(pnl.index, pnl.to_numpy(), width=1.0, color=MUTED, label="realised PnL (positions frozen)")
    for k, model in enumerate(("hs_full", "fhs_full")):
        v = d[d.model == model].set_index("pnl_date")["var99"] / 1e6
        ax.plot(v.index, -v.to_numpy(), color=SERIES[k], linewidth=1.8, label=f"minus VaR 99%, {MODEL_LABEL[model]}")
        hit = pnl < -v
        ax.scatter(pnl.index[hit], pnl[hit], s=40, color=SERIES[k], zorder=3, edgecolor="white", linewidth=0.8)
    ax.axhline(0, color=TEXT_2, linewidth=0.8)
    ax.set_ylabel("EUR millions")
    first, last = pnl.index[0], pnl.index[-1]
    ax.set_title(f"Book (seed {seed}): daily PnL and 1-day VaR 99%, {first:%b %Y} to {last:%b %Y}; dots = exceptions")
    ax.legend(loc="lower left")
    _save(fig, Path(fig_dir) / "var_backtest_real.png")

    s = summary[summary.desk == "BOOK"].copy()
    s["year"] = s["first_pnl_date"].str[:7] + " to " + s["last_pnl_date"].str[:7]
    years = list(dict.fromkeys(s["year"]))
    models = [m for m in ("hs_full", "hs_taylor", "fhs_full") if m in set(s.model)]
    fig, ax = plt.subplots(figsize=(9, 0.62 * len(years) * len(models) / 2 + 1.6))
    ax.axvspan(-0.5, 4.5, color="#00b894", alpha=0.10, lw=0)
    ax.axvspan(4.5, 9.5, color="#f2a600", alpha=0.14, lw=0)
    ax.axvspan(9.5, 16, color="#ec4647", alpha=0.10, lw=0)
    for x, lab in ((2, "green"), (7, "amber"), (12.5, "red")):
        ax.text(x, -0.9, lab, ha="center", va="center", color=TEXT_2, fontsize=8.5)
    yticks, ylabels = [], []
    y = 0.0
    for yr in years:
        for k, m in enumerate(models):
            e = s[(s.year == yr) & (s.model == m)]["exceptions_99"].to_numpy()
            jitter = np.linspace(-0.12, 0.12, len(e)) if len(e) > 1 else np.zeros(1)
            ax.scatter(e, y + jitter, s=36, color=SERIES[k], edgecolor="white", linewidth=0.8, zorder=3,
                       label=MODEL_LABEL[m] if yr == years[0] else None)
            yticks.append(y)
            ylabels.append(yr if k == 0 else "")
            y += 0.55
        y += 0.5
    ax.set_yticks(yticks, ylabels)
    ax.set_ylim(y - 0.4, -1.4)
    ax.set_xlim(-0.5, 16)
    ax.set_xlabel("VaR 99% exceptions over the backtest year (one dot per book; 2.5 expected)")
    ax.set_title("Backtesting of the 1-day VaR 99% on four real-market years: Basel traffic light")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    _save(fig, Path(fig_dir) / "var_exceptions_real.png")
