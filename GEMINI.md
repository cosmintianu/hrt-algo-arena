# Algo Arena

Predict how a simulated stock moves after its news.

Each session is a synthetic stock that trades for 100 bars, with fictional headlines. You see bars 0-49 and their headlines. Predict the return from the close of bar 49 to the close of bar 59, minus the average return across sessions.

The in-sample data has 10,000 sessions with all 100 bars and their returns. The out-of-sample data also has 10,000 sessions with bars 0-49 only: their returns are hidden, and your upload is scored against them.

## What you submit

A CSV file with the header `headline_id,pred` and one row for each out-of-sample session. `headline_id` is the session number and `pred` is your forecast. In the notebook, `sessions.write_submission(...)` writes `predictions.csv`, and Arcade takes it as your submission file: press Submit to send it.

- **File type & size**: `.csv` file, **up to 2 MB**.
- **Header**: `headline_id,pred` (exact column names, no extra index column, `\n` line endings).
- **Rows**: One row per out-of-sample session (10,000 data rows, 10,001 lines total). Note that the Arcade upload box says *"One row per headline, with the header `headline_id,pred`. Up to 2 MB."* — in this challenge, `headline_id` holds the integer OOS session ID and `pred` is the finite float forecast.
- **Example format**:
  ```csv
  headline_id,pred
  0,0.001234
  1,-0.000567
  ...
  ```
- **Generation & pre-upload check**: Use `sessions.write_submission(...)` to generate `predictions.csv` and confirm header `headline_id,pred`, 10,000 unique OOS session rows, all finite numeric `pred` values, and file size ≤ 2 MB.

## How you are scored

Your profit for each session is `pred * returns`, and each session counts as one day. Your score is the annualised Sharpe ratio of that profit: `sqrt(252) * mean(daily_pnl) / stddev(daily_pnl)`. Higher is better, and it can be below zero.

You have only 10 submissions (uploads). Use the in-sample backtest (`sessions.run_ins_backtest`) to decide what is worth submitting.

## The notebook

The notebook is available at https://colab.research.google.com/drive/1r-w0rWHt5SiQ_l3zrUfvj_uc3jSoTkZ6?usp=drive_link. You should make a copy of this notebook and it will automatically download the source-code in cell 1.

If you'd rather run your notebook locally, you can simply download this notebook, and the data here https://drive.google.com/drive/folders/1mYOtE9R-XtdcJ4cPVpQYAxiPLD1Dm4vX?usp=drive_link


---

## Strategy & Research Plan

### Key Empirical Findings from EDA
1. **Closed Universe (100% `ins` ↔ `oos` overlap)**:
   - Exactly **80 companies** partitioned into **5 sectors of 16 companies each** (recovered cleanly from the unsupervised company co-occurrence graph across sessions).
   - Exactly **428 unique headline bodies** (after stripping the leading company name), collapsing cleanly into **50 canonical templates** (slot fillers like `$` amounts, `%` numbers, regions, topics, conferences, executives, and partners show near-zero incremental variance).
2. **4-Company Session Generative Mechanism**:
   - Each session draws **1 target stock**, **2 same-sector peers**, and **1 random distractor** from the remaining 77 companies (`64/77 ≈ 83.1%` out-of-sector → `(3,1)` pattern; `13/77 ≈ 16.9%` same-sector → `(4,)` pattern).
   - **Out-of-sector companies have ~0 return impact**.
   - **Target stock** carries full headline impact `w_self`, while **same-sector peers** carry spillover impact `w_peer` (~0.32–0.35 × `w_self`).
   - Because bars `0..49` reveal price reactions to earlier headlines, **Bayesian inference over bars `0..49`** can estimate `P(c_k = target_stock | bars 0..49, headlines 0..49)`.
3. **10-Bar Boxcar Post-Headline Drift**:
   - Headlines at bar `b` inject a flat 10-bar drift (`~0.5` bar at `b`, `1.0` at `b+1..b+9`, `~0.5` at `b+10`, `0.0` at `b+11+`).
   - Only headlines in `40..49` directly affect `49 → 59`, while all bars `0..99` in training folds can be used to fit template impacts, lag kernels, and EM parameters.
4. **Mean-Reversion & Volatility Regimes**:
   - Price minus fundamental (`noise_0_39`) negatively correlates with future returns (`-0.0475`), and bar-return autocorr is slightly negative beyond lag 10.
   - Session volatility persists strongly (`Corr(vol[1..49], vol[50..99]) = 0.735`). Under the Sharpe objective, optimal sizing scales inversely with predicted variance: `pred*(x) ∝ E[r | x] / Var(r | x)`.
5. **Edge Cases**: `oos` contains 1 session with 0 headlines in `0..49`—all models must handle empty headline lists cleanly.

### Staged Modeling Roadmap & Strict CV Rules
- **Validation Protocol**: Fixed `KFold(n_splits=5, shuffle=True, random_state=42)` over the 10,000 in-sample sessions. Every parameter (template impacts, EM weights, volatility models, regression weights, scaling hyperparameters) is fit **strictly inside each training fold** (using `ins` bars `0..99` only on training folds; validation folds see only bars `0..49` and headlines `0..49`).
- **Stage 0**: Reproduce notebook `keyword_predictor` baseline (~0.57 Sharpe).
- **Stage 1**: Deconvolved template/body ridge regression + sector filtering (`49→59` remaining boxcar drift).
- **Stage 2**: Structural EM (training folds `0..99`) + Bayesian latent target-stock posterior inference (`0..49`).
- **Stage 3**: Volatility scaling (OHLC Parkinson/Garman-Klass + residual vol), OU/mispricing mean reversion, late-headline realized-vs-expected continuation / sub-bar timing, and residual diagnostics (`impact ∝ 1` vs `impact ∝ sigma_i`, non-additivity).
- **Stage 4**: Regularized ML meta-models, direct-Sharpe linear optimization, and out-of-fold ensembling.

## Experiment Log

| Stage | Model / Description | 5-Fold OOF Sharpe | Mean Fold Sharpe ± Std | Corr | Nonzero % | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Stage 0 | `Exp0_keyword_predictor` | 0.5676 | 0.5714 ± 0.1714 | 0.04772 | 75.8% | Notebook baseline |
| Stage 1 | `Exp1a_body_no_sec_filter` | 2.9931 | 2.9938 ± 0.1910 | 0.20539 | 85.3% | 428 raw bodies, deconvolved boxcar |
| Stage 1 | `Exp1b_body_sec_filter` | 3.2645 | 3.2659 ± 0.2152 | 0.22621 | 78.5% | 428 bodies + majority-sector filter |
| Stage 1 | `Exp1c_tmpl_no_sec_filter` | 3.0399 | 3.0406 ± 0.1804 | 0.20957 | 85.3% | 50 canonical templates, no sector filter |
| Stage 1 | `Exp1d_tmpl_sec_filter` | 3.2907 | 3.2917 ± 0.2041 | 0.22960 | 78.5% | 50 templates + majority-sector filter |
| Stage 1 | `Exp1f_tmpl_plus_eb_body_lam20` | 3.2881 | 3.2896 ± 0.2096 | 0.22864 | 78.5% | EB body residual (no gain over 50 templates) |
| Stage 2 | `Exp2b_StdEM_prior_inv_sigma` | 3.3655 | 3.3632 ± 0.2060 | 0.22257 | 78.5% | Standardized `r/sigma_gk`, combinatorial prior, `1/sigma` |
| Stage 2 | `Exp2d_StdEM_post_t1.0_inv_sigma` | 3.3830 | 3.3810 ± 0.2476 | 0.22692 | 78.5% | Exact 2nd-moment EM (`rho=0.2861`), `tau=1.0` |
| Stage 2 | `Exp2f_StdEM_post_t0.50_inv_sigma` | 3.4035 | 3.4020 ± 0.2247 | 0.22715 | 78.5% | Tempered Bayes posterior (`tau=0.50`), `1/sigma` |
| Stage 3 | `Exp3b_plus_mis49` | 3.4736 | 3.4743 ± 0.2460 | 0.23046 | 100.0% | Bayes `z_post` + OU mispricing `mis_49` (`sig_blend`) |
| Stage 4 | `Exp4a_Parametric_Bayes_OU_centered` | 3.4791 | 3.4797 ± 0.2400 | 0.23056 | 100.0% | `z_post` + `mis_49` (`sigma_hat`), centered |
| Stage 4 | `Exp4b_Ridge_Compact` | 3.4862 | 3.4882 ± 0.3027 | 0.23148 | 100.0% | Ridge (`alpha=1.0` inner CV) on 6 structural features |
| Stage 4 | `Exp4d_Huber_Compact` | 3.4893 | 3.4919 ± 0.3086 | 0.23176 | 100.0% | Huber regression on 6 structural features |
| Stage 4 | `Exp4e_DirectSharpe_Linear` | 3.5081 | 3.5010 ± 0.2954 | 0.23178 | 100.0% | Direct BFGS regularized Sharpe optimizer |
| Stage 4 | `Exp4f_HGBR_Shallow` | 3.4547 | 3.4544 ± 0.2740 | 0.22125 | 100.0% | Regularized shallow GBDT (`max_depth=3`) |
| Stage 4 | `Exp4j_Blend_Top3` | 3.5124 | 3.5129 ± 0.2656 | 0.23153 | 100.0% | `0.5 Param + 0.3 Ridge + 0.2 HGBR` |
| **Stage 4** | **`Exp4k_Ensemble_Param_DS_HGBR`** | **3.5236** | **3.5207 ± 0.2582** | **0.23261** | **100.0%** | **5-fold CV ensemble (`0.4 Param_c + 0.4 DirectSharpe + 0.2 HGBR`) → `predictions.csv`** |
