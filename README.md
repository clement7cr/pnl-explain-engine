# PnL Explain Engine

**Daily PnL explain, operational-break detection and the FRTB P&L attribution test on an equity-derivatives + rates trading book.**

[![CI](https://github.com/clement7cr/pnl-explain-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/clement7cr/pnl-explain-engine/actions/workflows/ci.yml) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![data](https://img.shields.io/badge/market%20data-LSEG-1f6feb) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

Every morning, a PnL / market-risk analyst has to answer one question per desk: *is yesterday's PnL right?*
They compare the front-office full-revaluation PnL with what the risk sensitivities predict, and investigate the gap (the **unexplained PnL**). Most of the gap is harmless (higher-order effects on volatile days). A small part is operational: a stale price, a bad vol quote, a trade missing from the position feed, a fat-finger quantity.

This repository rebuilds that daily control end to end and asks a measurable question:
**can a model tell an operational break from a large-but-legitimate market move better than the threshold rules desks use today?**

| | |
|---|---|
| **Book** | 63 trades: 40 EURO STOXX 50 / CAC 40 options + delta-hedge forwards, 10 government bonds, 11 EUR swaps (DV01-hedged) |
| **Market** | simulated (500 business days, GARCH + Student-t equities, moving skew and vol term structure, Nelson-Siegel curve, 3 crash days) **or real** (LSEG data, 2019-2025: EURO STOXX 50, CAC 40, VSTOXX term structure, €STR OIS curve) |
| **Risk engine** | bump-and-reprice delta, gamma, bucketed vega, vanna, volga, key-rate DV01, rate convexity, theta |
| **Incidents** | 40 labelled front-office feed errors of 6 types, each followed by its next-day reversal |
| **Detectors** | 1 rule-based baseline, 4 generic unsupervised models, 1 market-conditioned model (ours), all walk-forward |
| **Regulatory** | FRTB P&L attribution test (BCBS MAR32): Spearman + Kolmogorov-Smirnov, green / amber / red zones |

## Headline results

Held-out benchmark over **10 independent simulated two-year histories** (seeds 100-109, 199 material incidents, 25 genuine market-stress days). Hyperparameters were chosen on seeds 0-1 only.

| Detector | Average precision | Material breaks caught on the day | False alarms on clean days | Alarms on genuine stress days |
|---|---|---|---|---|
| **Market-conditioned (ours)** | **0.96 ± 0.04** | **91.5% ± 8.7** | 1.4% | **7 / 25** |
| Rule-based threshold (desk practice) | 0.87 ± 0.11 | 72.4% ± 14.9 | 1.1% | 15 / 25 |
| Gaussian mixture density | 0.78 ± 0.16 | 60.1% ± 14.7 | 1.3% | 14 / 25 |
| PCA reconstruction error | 0.74 ± 0.17 | 57.2% ± 15.6 | 1.4% | 11 / 25 |
| Robust Mahalanobis (MCD) | 0.63 ± 0.15 | 37.9% ± 18.6 | 1.8% | 18 / 25 |
| Isolation Forest | 0.18 ± 0.03 | 1.0% ± 2.1 | 1.4% | 18 / 25 |

![benchmark](docs/figures/benchmark.png)

What the numbers say:

1. **Conditioning on the market is what matters, not the algorithm.** Generic detectors fed with all features (PnL + market moves) mostly flag *market* outliers: a crash day is unusual, but its unexplained PnL is not an error. They do worse than the simple threshold.
2. **The market-conditioned model catches 19 percentage points more material breaks on the day** than the threshold rule (91.5% vs 72.4%), at a similar false-alarm rate (1.4% vs 1.1%, both close to the 1% target), and **halves the false alarms on stress days** (7 vs 15 out of 25). That is the day the desk can least afford to waste time on a false alarm.
3. Its gain is concentrated on **small breaks** (below EUR 0.5m) and on **stale market data**, where the error is proportional to the market move and a fixed threshold is blind (single run, seed 42):

| Incident type (seed 42) | Rule-based | Ours | n |
|---|---|---|---|
| stale spot | 0% | 100% | 2 |
| stale vol surface | 80% | 80% | 5 |
| bad vol quote on one node | 75% | 100% | 4 |
| wrong curve pillar | 100% | 100% | 4 |
| missing trade | 100% | 100% | 5 |
| quantity error | 100% | 100% | 4 |

| Break size (seed 42) | Rule-based | Ours | n |
|---|---|---|---|
| < EUR 0.5m | 33% | 83% | 6 |
| EUR 0.5m - 5m | 100% | 100% | 12 |
| > EUR 5m | 100% | 100% | 6 |

## Results on real market data (LSEG / Refinitiv)

The same pipeline also runs on **real market data** exported from LSEG Workspace: EURO STOXX 50 and CAC 40 closes, the VSTOXX implied-vol term structure (1 to 24 months), and the €STR OIS curve (1M to 30Y, bootstrapped into zero rates). The book and the incidents stay simulated, because a detection rate can only be measured when the true incidents are known. This **semi-synthetic** set-up keeps the ground truth while exposing the method to real crashes, real curve moves and real volatility regimes.

Three non-overlapping two-year windows × 4 books = 12 runs, 263 material incidents, 28 real stress days (|EURO STOXX 50 return| ≥ 4%):

| Window | What happens in it |
|---|---|
| Oct 2019 – Sep 2021 | Covid crash (−12.4% on 12 March 2020, VSTOXX at 85.6 on 16 March), negative rates |
| Sep 2021 – Aug 2023 | invasion of Ukraine, ECB hiking cycle (1M €STR OIS from −0.6% to +3.7%) |
| Aug 2023 – Aug 2025 | rates plateau, April 2025 tariff shock |

| Detector | Average precision | Material breaks caught on the day | False alarms on clean days | Alarms on real stress days |
|---|---|---|---|---|
| **Market-conditioned (ours)** | **0.99 ± 0.01** | **97.0% ± 3.7** | 1.0% | **0 / 28** |
| Rule-based threshold (desk practice) | 0.98 ± 0.02 | 76.7% ± 19.1 | 0.8% | 7 / 28 |
| Gaussian mixture density | 0.88 ± 0.05 | 53.5% ± 26.7 | 1.0% | 14 / 28 |
| PCA reconstruction error | 0.77 ± 0.13 | 48.6% ± 15.8 | 1.1% | 13 / 28 |
| Robust Mahalanobis (MCD) | 0.77 ± 0.13 | 27.8% ± 14.8 | 0.7% | 17 / 28 |
| Isolation Forest | 0.27 ± 0.11 | 0.8% ± 1.9 | 1.0% | 12 / 28 |

![real market benchmark](docs/figures/benchmark_real_market.png)

What real data adds:

1. **The ranking found on simulated data holds.** The market-conditioned detector catches 97% of material breaks on the day against 77% for the threshold rule, and it never raised an alarm on any of the 28 real stress days.
2. **Why the rule loses on real data: calibration after a crash.** Its alarm threshold is learned on past unexplained PnL. In the Covid window, that history contains March 2020, so the threshold ends up so high that the rule catches only 46% of material breaks on the day (88% for ours, book seed 100). The rule still *ranks* days well (high average precision); it is its threshold that is wrong for the regime. Conditioning on the day's market moves removes the problem.
3. **Real vol surfaces punish a parallel vega.** On the equity desk, a parallel vega leaves *more* unexplained PnL than no vega at all in the Covid and 2022 windows (116% and 130% of the PnL volatility), because the volatility term structure inverts and moves non-parallel. Bucketed vega brings it down to 8.7%, 2.8% and 1.7% in the three windows.
4. **An honest negative result.** Vanna and volga, approximated with the 1Y ATM vol move, help in two windows (8.7% → 6.0%, 1.7% → 1.2%) but hurt in 2021-2023 (2.8% → 5.5%). On real data the single-maturity proxy is not robust; bucketed cross-Greeks are on the roadmap.
5. **The vendor data has bad prints.** The VaR backtest below exposed one-day spikes in the long VSTOXX sub-indices while every other tenor is flat (the 24-month one goes 21.81 → 26.97 → 20.64 on 16 January 2025). A filter replaces such isolated spikes by the average of the neighbouring quotes (13 corrections since October 2019, listed by `clean_spikes`); every real-data number in this README uses the cleaned quotes.

![real unexplained](docs/figures/real_unexplained_timeline.png)

*Covid window, book seed 100: the shaded period is the initial training window, which includes March 2020.*

What remains modelled in the real-data runs: the skew and smile (VSTOXX gives the term structure, not the strike dimension, so skew moves are absent), VSTOXX used as the ATM level (it is a variance-swap level, slightly above ATM), the CAC 40 vol (VSTOXX scaled by the realised-vol ratio), dividends, the book and the incidents. The data itself is licensed and **not redistributed**: [`scripts/lseg_codebook_export.py`](scripts/lseg_codebook_export.py) re-creates it from any LSEG Workspace account (see [`data/README.md`](data/README.md)).

## 1. The PnL explain

For each trade, sensitivities computed on day *d-1* are applied to the market moves of day *d*:

$$
\text{explained} = \Theta + \Delta\,\delta S + \tfrac12\Gamma\,\delta S^2 + \sum_j \mathcal V_j\,\delta\sigma_j + \text{Vanna}\,\delta S\,\delta\sigma + \tfrac12\text{Volga}\,\delta\sigma^2 + \sum_k \text{DV01}_k\,\delta r_k + \tfrac12\Gamma_r\,\overline{\delta r}^2
$$

$$
\text{unexplained} = \text{full-revaluation PnL} - \text{explained}
$$

Five explain levels are computed from the same sensitivities to show what each risk factor buys:

![explain levels](docs/figures/explain_levels.png)

* The equity desk is delta-hedged, so delta alone explains almost nothing. **Bucketed vega** is the big step (unexplained volatility 60% → 12% of the PnL volatility), then **vanna / volga** (12% → 8.7%).
* The rates desk is DV01-neutral: its PnL comes from curve *shape*, so a parallel DV01 explains nothing, while **key-rate DV01s** bring the unexplained volatility down to 1.6% of the PnL volatility.

On a genuine crash day the explain still holds. Here the equity index fell sharply and implied vols jumped:

![waterfall](docs/figures/attribution_waterfall.png)

## 2. The FRTB P&L attribution test

Last 250 days, final explain level (seed 42):

| Desk | Feed | Spearman | KS | Zone |
|---|---|---|---|---|
| EQD | clean | 0.998 | 0.024 | green |
| EQD | with operational incidents | 0.875 | 0.040 | green |
| RATES | clean | 1.000 | 0.012 | green |
| RATES | with operational incidents | 0.880 | 0.024 | green |

![PLA](docs/figures/pla_scatter.png)

The risk model itself passes comfortably. The finding is elsewhere: **operational errors alone take the Spearman correlation from about 1.00 down to about 0.88**, eating most of the margin to the amber threshold (0.80). Catching breaks early is therefore not only an operational topic: it protects the desk's internal-model approval.

## 3. Detecting the breaks

Each incident corrupts the **front-office feed** for one day: market data (spot, vol surface, vol node, curve pillar) or positions (missing trade, wrong quantity). The **risk system** keeps clean data. Because yesterday's official value is never restated, every break is followed by a reversal the next day.

![timeline](docs/figures/unexplained_timeline.png)

**The market-conditioned detector** answers *"is today's unexplained PnL abnormal given today's market moves?"*:

1. **Mean model.** For each desk, a Huber (outlier-robust) regression predicts the unexplained PnL from the *Taylor-remainder* features: δS², δS³, δS·δσ, skew moves, curve level / slope / curvature.
2. **Scale model.** A ridge regression of log|residual| predicts how large the residual *should* be today. A big residual on a crash day is normal; the same residual on a quiet day is not.
3. **Score.** The standardised residuals of both desks are combined in a robust (MCD) Mahalanobis distance.

Without step 2 and under a Gaussian model, this is exactly the **conditional Mahalanobis distance** of the PnL block given the market block (Schur complement, derivation in the methodology).

**Evaluation discipline**:
- **Walk-forward, expanding window**: refit every 25 days on the past only. A shuffled K-fold would leak future volatility regimes.
- **Out-of-sample thresholds**: alarm thresholds set at the 99% quantile of *out-of-fold* scores of the training window.
- **Confirmed incidents removed from training**, as an analyst would after investigating a break.
- **Only material breaks count** (above EUR 100k at desk level). A bad quote on a vol node the book has no exposure to is neither a hit nor a false alarm.
- **Metrics suited to rare events**: precision-recall rather than accuracy.

![PR curves](docs/figures/pr_curves.png)

### Drill-down

Once a day is flagged, the analyst needs the trades behind it:

```
$ pnl-explain drilldown --seed 42 --day 310
2026-03-12  unexplained by desk:
EQD      696782.0
RATES        30.0

Top trades by unexplained PnL:
        desk                 instrument  years_to_maturity  quantity_risk  quantity_fo  unexplained_eur
EQD-013  EQD    CAC Put K=8,275 T=2.37y               1.14         -936.0       -936.0         333475.0
EQD-019  EQD    CAC Put K=7,925 T=3.00y               1.77         -766.0       -766.0         172973.0
EQD-003  EQD   CAC Call K=8,350 T=2.73y               1.50        -1340.0      -1340.0         168463.0
...
Ground truth (simulation only): vol_point_spike on CAC vol 1.0y x 95% (bad quote -3.3 vol pts)
```

All the top contributors are CAC options with 1 to 2 years left, i.e. priced off the 1Y row of the CAC surface. That points straight to the corrupted quote.

## Quick start

```bash
git clone https://github.com/clement7cr/pnl-explain-engine && cd pnl-explain-engine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                                           # 32 tests, ~1 min
pnl-explain run --seed 42 --out outputs/run --figures docs/figures  # one simulated history, ~30 s
pnl-explain benchmark --seeds 100-109 --figures docs/figures        # held-out benchmark, ~5 min
pnl-explain drilldown --seed 42 --day 310                           # trade-level investigation

# real market data (requires an LSEG Workspace export, see data/README.md)
pnl-explain run --market-data data/raw/refinitiv_compact.csv --start 2019-10-02
pnl-explain benchmark --market-data data/raw/refinitiv_compact.csv --windows 2019-10-02,2021-09-14,2023-08-22 --seeds 100-103
```

`pnl-explain run` writes:

| File | Content |
|---|---|
| `daily_pnl_report.csv` | per day and desk: HPL, theta / delta / gamma / vega / vanna / volga / rates, explained, unexplained, alarm |
| `incidents.csv` | every injected incident, its break size and whether it was caught |
| `detection_metrics.csv`, `detection_by_type.csv`, `detection_by_size.csv` | detector comparison |
| `pla_test.csv`, `explain_levels.csv` | PLA results and explain quality per level |
| `book.csv`, `summary.json` | the book and a machine-readable summary |

## Repository layout

```
src/pnl_explain/
├── config.py                 every parameter of a run (reproducible from config + seed)
├── market/                   zero curve, vol surface grid, market snapshot
├── simulation/               simulated market (GARCH, vol dynamics, Nelson-Siegel) or real LSEG data loader
├── instruments/              Black-Scholes options, index forwards, bonds, swaps
├── portfolio/                trades, book generation with delta and DV01 hedges
├── risk/                     bump-and-reprice Greeks, PnL explain (5 levels), full-reval HPL
├── incidents/                labelled front-office feed corruption
├── detection/                features, 6 detectors, walk-forward scoring, metrics
├── pla/                      FRTB PLA test (MAR32)
├── reporting/                daily report, drill-down, figures
├── pipeline.py               end-to-end orchestration
└── cli.py                    `pnl-explain run | benchmark | drilldown`
scripts/lseg_codebook_export.py  re-creates the real market data from LSEG Workspace (CodeBook)
tests/                        pricing identities, explain accuracy, detectors, no look-ahead, PLA zones, data loader
docs/METHODOLOGY_FR.md        step-by-step derivations (French)
```

## Modelling choices and limitations

Honest list of what is simplified, and why it does not bias the comparison:

* **Simulated book and incidents.** They are synthetic in every run, which is what makes ground truth and a fair benchmark possible. The market can be simulated or real (LSEG data, see above). Licensed data is never committed: `data/raw/` is git-ignored.
* **Static book.** No new trades or expiries over the horizon; trade lifecycle events are a known source of explain breaks not covered here.
* **Single-curve swaps**, floating leg valued at par. The same pricer is used for full revaluation and for the Greeks, so the simplification creates no artificial unexplained PnL.
* **Business-day time** (1/252 per day), sticky-moneyness vol surface, linear interpolation in expiry and log-moneyness.
* **Vanna / volga use the 1Y ATM move** as the vol-move proxy; the remaining skew and term-structure effects are left in the unexplained on purpose. Real explains are never perfect, and this is the residual the detector has to learn.
* **One-day incidents.** Multi-day errors (e.g. a stale price for a week) would need a sequential detector (CUSUM-type).
* **Thresholds** target a 1% false-alarm rate; the materiality level (EUR 100k) is a parameter.

## Roadmap

- [x] LSEG / Refinitiv data loader (index history, €STR OIS curve, VSTOXX term structure), with the simulated mode kept for reproducibility
- [ ] Real skew: historical implied-vol surfaces by strike, and bucketed vanna / volga
- [ ] Trade lifecycle: new trades, expiries, fixings
- [ ] Multi-curve (€STR discounting, Euribor projection)

## Related projects

- [`frtb-sa-engine`](https://github.com/clement7cr/frtb-sa-engine): differentiable FRTB standardised approach (SBM) in JAX, with Euler capital attribution, integrated-gradients explain of capital changes and capital-optimal hedging.
- [`risk-copilot`](https://github.com/clement7cr/risk-copilot): an AI analyst copilot that calls this engine as read-only tools to investigate PnL breaks and write the morning report, under guardrails, evaluated on the labelled incidents. It also computes the FRTB-SA capital of this book, so a booking error shows up in the PnL and in the capital.

## Methodology

The full derivations, in French, are in [docs/METHODOLOGY_FR.md](docs/METHODOLOGY_FR.md). They cover the Taylor expansion and its remainder, finite-difference errors, the conditional Mahalanobis distance, walk-forward validation, the PLA test, and likely interview questions.
