# HRT Algo Arena — Synthetic Market Prediction

Reverse-engineering and Bayesian modeling for the **Hudson River Trading Algo Arena** challenge: predicting the 10-bar market-adjusted return (`bar 49 → bar 59`) of synthetic stocks from OHLC bars (`0..49`) and news headlines (`0..49`), evaluated by annualized Sharpe ratio across `10,000` out-of-sample sessions.

---

## Core Simulator Discoveries

Using strict leak-free cross-validation (fitting only on training folds' `0..99` bars and evaluating strictly on held-out `0..49` data), we uncovered five exact structural properties of the market simulator:

1. **Closed Universe (`100%` `ins` ↔ `oos` overlap)**: Exactly **80 companies** partitioning cleanly into **5 sectors of 16**, and **428 unique headline bodies** collapsing into **50 canonical templates** (dollar amounts, percentages, regions, topics, and partners carry negligible incremental variance).
2. **10-Bar Flat Boxcar Drift**: Headlines arrive at uniform sub-bar time `u ∈ [0, 1)` and inject a steady 10-bar drift (`[0.05, 0.10×9, 0.05]`), so only bars `40..49` directly affect `49 → 59`, while training folds can deconvolve all `0..99` bars jointly.
3. **4-Company Generative Structure**: Each session draws **1 target stock**, **2 same-sector peers**, and **1 random distractor**. Out-of-sector headlines have `~0` impact, while same-sector peers carry `ρ ≈ 0.286` spillover, enabling Bayesian posterior inference over `0..49` to identify the target stock.
4. **Proportional Volatility Law (`impact ∝ σ_i`) & Garman–Klass OHLC Vol**: Garman–Klass volatility on `0..49` correlates `0.8345` with future `50..99` volatility, and headline impacts scale linearly with `σ_i`. Standardizing returns by `σ_hat` and sizing positions by `1 / σ_hat` maximizes Sharpe.
5. **Permanent News vs. Mean-Reverting Noise**: News drift is permanent, whereas price deviations away from headline-implied fundamental (`mis_49 = log(C49)/σ_hat − z_0_49`) mean-revert.

---

## Modeling Implementations & Local 5-Fold CV Results

### 1. Staged Modular Pipeline (`src/`)
| Stage | Model | 5-Fold OOF Sharpe | Fold Mean ± Std | Corr |
| :--- | :--- | :---: | :---: | :---: |
| Stage 0 | `Exp0_keyword_predictor` | `0.5676` | `0.5714 ± 0.1714` | `0.04772` |
| Stage 1 | `Exp1c_tmpl_no_sec_filter` (50 templates + boxcar) | `3.0399` | `3.0406 ± 0.1804` | `0.20957` |
| Stage 1 | `Exp1d_tmpl_sec_filter` (+ majority-sector filter) | `3.2907` | `3.2917 ± 0.2041` | `0.22960` |
| Stage 2 | `Exp2b_StdEM_prior_inv_sigma` (`1/σ` sizing) | `3.3655` | `3.3632 ± 0.2060` | `0.22257` |
| Stage 2 | `Exp2f_StdEM_post_t0.50_inv_sigma` (2nd-moment Bayes EM) | `3.4035` | `3.4020 ± 0.2247` | `0.22715` |
| Stage 3 | `Exp3b_plus_mis49` (+ OU mispricing) | `3.4736` | `3.4743 ± 0.2460` | `0.23046` |
| Stage 4 | `Exp4e_DirectSharpe_Linear` (BFGS Sharpe optimizer) | `3.5081` | `3.5010 ± 0.2954` | `0.23178` |
| **Stage 4** | **`Exp4k_Ensemble_Param_DS_HGBR`** (`0.4 Param + 0.4 DS + 0.2 HGBR`) | **`3.5236`** | **`3.5207 ± 0.2582`** | **`0.23261`** |

### 2. Standalone Forward Market Simulator (`market_simulator.py`)
Single-file Bayesian latent-state inference (`target sector`, `target stock`, `F_49`, `σ_s` under `Uniform` prior) and forward `49 → 59` integration with spike-and-slab template shrinkage and Cauchy–Schwarz Sharpe-optimal sizing `mu / (mu^2 + V)`.

---

## Repository Structure

| File / Folder | Description |
| :--- | :--- |
| `README.md` | Project overview, discoveries, CV results, and quickstart |
| `GEMINI.md` | Challenge rules, research plan, and full experiment log |
| `PRESENTATION_GUIDE.md` | Plain-English 2-minute pitch script, cheat sheet, and Q&A guide |
| `slides.html` | Self-contained 5-slide HTML/SVG pitch deck (keyboard navigation + speaker notes) |
| `algoarena.ipynb` | Challenge starter notebook configured for local execution |
| `sessions.py` | Challenge data loader, backtester, and submission writer |
| `src/parsing.py` | Company/template parser and unsupervised 5-sector co-occurrence recovery |
| `src/cv.py` | Fixed 5-fold CV split, exact Sharpe/correlation metrics, and submission verifier |
| `src/stage1.py` | Stage 0 baseline and Stage 1 deconvolved boxcar ridge experiments |
| `src/bayes_model.py` | Garman–Klass calibration, exact 2nd-moment standardized EM, and `0..49` Bayes inference |
| `src/stage3.py` | Stage 3 feature engineering (`mis_49`, volatility blends) and residual diagnostics |
| `src/stage4.py` | Direct Sharpe BFGS optimizer, Ridge/Huber/HGBR meta-models, and OOS ensemble generator |
| `market_simulator.py` | Standalone Bayesian `49 → 59` forward simulator & submission generator |
| `pyproject.toml` / `uv.lock` | Reproducible Python 3.12 dependency specification (`uv`) |
| `*.parquet` | In-sample (`ins_*`) and out-of-sample (`oos_*`) bars, headlines, and returns |

---

## Quickstart

```bash
# 1. Install dependencies into .venv
uv sync

# 2. Run Stage 4 CV & generate verified predictions.csv (staged ensemble)
.venv/bin/python -c "from src.parsing import load_dataset; from src.cv import get_folds, write_verified_submission; from src.stage4 import generate_top3_submission; ds = load_dataset('.'); folds = get_folds(len(ds.ins_sessions)); _, oos, rep = generate_top3_submission(ds, folds); print(rep.summary_str()); write_verified_submission(ds.oos_sessions, oos)"

# 3. Or run the standalone forward simulator
.venv/bin/python market_simulator.py

# 4. View the 2-minute pitch slide deck in a browser
.venv/bin/python -m http.server 8765 --bind 127.0.0.1
# Open http://127.0.0.1:8765/slides.html (press N for speaker notes)
```
