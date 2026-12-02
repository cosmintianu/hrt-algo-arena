# Algo Arena — Complete Learning & Presentation Guide

> **How we went from a `0.5676` Sharpe baseline to `3.5236` 5-fold OOF Sharpe (`Corr = 0.23261`) by reverse-engineering the market simulator rather than treating this as a black-box NLP task.**

---

## 1. The 30-Second Elevator Pitch

Most people look at this challenge and think: *"Feed headline text embeddings or an LLM into a gradient-boosted tree to predict 10-bar returns."*

Instead, we approached it like a quantitative researcher: **we used the full 100-bar in-sample data to reverse-engineer the simulator's data-generating process**. That uncovered five exact structural properties of the synthetic market:

1. **Closed universe**: Exactly **80 companies** in **5 sectors of 16**, and **428 headline bodies** collapsing into **50 canonical templates** (100% overlap between in-sample and out-of-sample).
2. **Exact 10-bar boxcar drift**: Every headline injects a flat 10-bar drift (`[0.05, 0.10×9, 0.05]`), so only bars `40..49` affect `49 → 59`, while *all* `0..99` bars in training folds can be deconvolved together (~10× more training events).
3. **4-company hidden structure (`1 self + 2 same-sector peers + 1 distractor`)**: Out-of-sector headlines have **zero** impact, while same-sector peers carry ~`0.286×` spillover. Using bars `0..49`, a **Bayesian posterior** infers *which* company is the true traded stock.
4. **Proportional volatility scaling (`impact ∝ σ_i`)**: Headline returns scale linearly with the session's volatility regime. Estimating `σ_i` with **Garman–Klass OHLC volatility** (`r = 0.8345` with future volatility) lets us standardize returns during EM and size positions by `1 / σ_i` to maximize Sharpe.
5. **Permanent news vs. mean-reverting noise (OU mispricing)**: Headline moves are permanent, while cumulative price deviations away from headline-implied fundamental revert.

Combining this structural Bayesian model with **Direct Sharpe optimization** and a shallow regularized tree ensemble lifts 5-fold out-of-fold (OOF) Sharpe from **`0.5676` → `3.5236`**.

---

## 2. Problem Setup & Leakage-Free Validation

### The Task
- **Data**: `10,000` in-sample (`ins`) sessions (`100` OHLC bars `0..99` + headlines `0..99`) and `10,000` out-of-sample (`oos`) sessions (`50` OHLC bars `0..49` + headlines `0..49`).
- **Target**: Market-adjusted 10-bar simple return from close of bar `49` to close of bar `59`:
  $$r_i = \left(\frac{C_{i,59}}{C_{i,49}} - 1\right) - \overline{\left(\frac{C_{59}}{C_{49}} - 1\right)}$$
- **Scoring Metric**: Annualized Sharpe ratio of daily PnL `pred_i * r_i`:
  $$\text{Sharpe} = \sqrt{252} \cdot \frac{\text{mean}(\text{pred}_i \cdot r_i)}{\text{std}(\text{pred}_i \cdot r_i)}$$
- **Submission Constraint**: Only **10 OOS uploads** allowed, so every modeling decision must be proven on strict local cross-validation first.

### Our Strict Validation Protocol ([src/cv.py](file:///home/cosmintianu/hrt/src/cv.py))
- Fixed **`KFold(n_splits=5, shuffle=True, random_state=42)`** over all `10,000` `ins` sessions.
- **Zero leakage rule**:
  - **Training folds (8,000 sessions)** may use full bars `0..99` and headlines `0..99` to learn template impacts, EM parameters, volatility calibration, and regression weights.
  - **Validation folds (2,000 sessions)** and **OOS** strictly see **only bars `0..49` and headlines `0..49`**.
  - Inner hyperparameters (`alpha` for Ridge / Direct Sharpe) are tuned strictly inside each training fold via nested 4-fold CV.
- **Edge case verified**: `oos` contains **1 session with 0 headlines** in `0..49` (`session 15577`). Every stage handles empty headline lists cleanly (`pred = +0.1586` in the final model via OU mean-reversion).

---

## 3. The 5 Key Simulator Discoveries

### Discovery 1 — Closed Universe & 50 Canonical Templates ([src/parsing.py](file:///home/cosmintianu/hrt/src/parsing.py))
- Stripping the leading company name from every headline reveals:
  - **80 unique companies** (`100%` overlap between `ins` and `oos`).
  - **428 unique headline bodies** (`100%` overlap between `ins` and `oos`).
- **Exact 5 Sectors**: Building an unsupervised company co-occurrence matrix across sessions and thresholding edges (`cooc > 60`) cleanly splits the 80 companies into **5 disconnected components of exact size 16**.
- **50 Canonical Templates**: Replacing slot fillers (`$180M` → `<AMT>`, `12%` → `<PCT>`, regions → `<REG>`, topics → `<TOPIC>`, partners → `<PARTNER>`, conferences → `<CONF>`, titles → `<EXEC>`) collapses all 428 bodies into **50 canonical templates**.
  - **Hypothesis test**: Within-template 1-way ANOVA across the 42 multi-variant templates gave `p < 0.05` on only **3 / 42** (pure chance at `α = 0.05`), and Empirical-Bayes body residuals (`Exp1f`, Sharpe `3.2881`) did not beat pure 50 templates (`Exp1d`, Sharpe `3.2907`). Slot numbers carry ~zero extra information!

---

### Discovery 2 — Exact 10-Bar Boxcar Drift (`[0.05, 0.10×9, 0.05]`)
Plotting mean 1-bar returns at lags `-3..+20` around positive vs. negative headlines revealed a flat step function:
- `lag < 0`: `~0` bps (no pre-announcement leak)
- `lag = 0`: `+3.40` bps (`0.5×` bar weight)
- `lags +1 .. +9`: `+5.90` to `+6.82` bps (`1.0×` bar weight each)
- `lag = +10`: `+3.39` bps (`0.5×` bar weight)
- `lag ≥ +11`: `~0` bps (drift stops completely; no reversal of news!)

**Why it looks like `[0.05, 0.10×9, 0.05]`**: A headline arrives at a uniform random sub-bar time `u ∈ [0, 1)` during bar `b` and drifts at constant rate for 10.0 bar-lengths (`[b + u, b + u + 10]`). On average, `E[1 - u] = 0.5` bars fall in bar `b` (`0.05`), `1.0` bar in `b+1..b+9` (`0.10` each), and `E[u] = 0.5` bars in `b+10` (`0.05`).

**Modeling payoff**:
- For the `49 → 59` target return, only headlines at bars `b ∈ {40..49}` have remaining drift: `(b - 39.5) / 10` (i.e., `0.05` at bar `40`, `0.15` at `41`, ..., `0.95` at `49`).
- Instead of fitting template weights only on 10,000 target outcomes, **Stage 1** ([src/stage1.py](file:///home/cosmintianu/hrt/src/stage1.py)) deconvolves all `~174k` headlines across bars `0..99` simultaneously via sparse ridge regression — immediately jumping OOF Sharpe from **`0.5676` → `3.0399`**.

---

### Discovery 3 — The 4-Company Generative Structure (`1 Self + 2 Peers + 1 Distractor`)
In full `0..99` sessions, `7,992` sessions have sector counts `(3, 1)` and `1,585` have `(4,)` (among 4-company sessions, `1585 / (7992 + 1585) = 16.55%`, matching `13 / 77 = 16.88%`!). That happens because each session draws:
- **1 target stock** `c_0` from a chosen sector `S*` (weight `1.0`)
- **2 same-sector peers** `c_1, c_2 ∈ S*` (spillover weight `ρ = w_peer / w_self`)
- **1 random distractor** `c_3` from the remaining 77 companies (`64/77` out-of-sector → `(3, 1)`; `13/77` same-sector → `(4,)`).

**Empirical proof**:
1. **Out-of-sector headlines have exact zero impact**: Across `19,546` strong out-of-sector events in `(3, 1)` sessions, mean signed 10-bar return was **`+0.000012`** (vs `+0.003740` for majority-sector companies).
   - Simply zeroing out the minority sector (`Exp1d_tmpl_sec_filter`) jumped OOF Sharpe from **`3.0399` → `3.2907`**.
2. **One of the same-sector companies is `3×` stronger than its peers**: Splitting each `(3, 1)` session cleanly into disjoint halves (`bar ≤ 38` vs `bar ≥ 50`), the within-session split-half covariance ratio `Cov(y1_ws, y2_ws) / mean² = 0.5621` matched `ρ ≈ 0.22–0.29` (whereas equal weights `ρ = 1.0` would give `0.0000`).
3. **Bayesian Posterior Inference ([src/bayes_model.py](file:///home/cosmintianu/hrt/src/bayes_model.py))**: Using exact combinatorial priors (including the possibility that `c_0` had 0 headlines in `0..49` when `< 3` sector companies appeared) plus the Gaussian likelihood of bars `0..49`, we infer `P(c_0 = c | bars 0..49, hl 0..49)` for every candidate company!

---

### Discovery 4 — Volatility Scaling (`impact ∝ σ_i`), Garman–Klass OHLC Vol & Debugging EM
Two major insights came from studying session volatility:

1. **Garman–Klass OHLC Volatility**:
   Comparing `0..49` volatility estimators against future `50..99` close-to-close volatility:
   - Close-to-Close std: `r = 0.73243`
   - Parkinson (High/Low): `r = 0.82358`
   - **Garman–Klass (OHLC)**: **`r = 0.83450`**
2. **Headline impact scales linearly with `σ_i`**:
   Checking `0..49` Garman–Klass vol against `50..89` headline returns (zero circularity) showed `mean_signed_r / vol_gk ≈ 1.50` flat across all 5 volatility quintiles (`1.56, 1.41, 1.56, 1.55, 1.44`).
   - So the simulator generates standardized z-score moves: `r_{i,t} = σ_i · (drift_{i,t} + ε_{i,t})`.
   - Under the Sharpe objective, the Bayes-optimal position scales inversely with variance:
     $$\text{pred}^*(x_i) \propto \frac{\mathbb{E}[r_i \mid x_i]}{\text{Var}(r_i \mid x_i)} = \frac{\sigma_i \cdot \mathbb{E}[z_i \mid x_i]}{\sigma_i^2} = \frac{\mathbb{E}[z_i \mid x_i]}{\sigma_i}$$
     Multiplying `pred_i * r_i` cancels `σ_i`, making PnL homoscedastic across volatility regimes!

> **The Engineering Debug Story (Why Stage 2 initially dropped, then jumped!)**
> Our first EM implementation dropped Sharpe (`3.2867 → 3.1862`) and under-estimated `ρ = 0.1728`. Diagnosing it caught two bugs:
> 1. **EM Second-Moment Bug**: The M-step used `E[A]^T E[A]` instead of the exact expected Hessian `E[A^T A] = Σ_h p_h A_h^T A_h`, inflating `w_tmpl` and pushing `ρ` down.
> 2. **Unstandardized Returns**: Running EM on raw returns without dividing by `σ_i` gave miscalibrated `OLS slope = 0.7704`.
>
> Fixing both in `fit_standardized_em` restored exact **`1.0155` calibration slope**, unbiased **`ρ = 0.2861`**, unit residual variance **`var_z = 1.0085`**, and jumped OOF Sharpe from **`3.2907 → 3.4035`** (with tempered likelihood `ll_temp = 0.50` reducing noisy over-confidence).

---

### Discovery 5 — Permanent News vs. Mean-Reverting Noise (OU Mispricing)
In [src/stage3.py](file:///home/cosmintianu/hrt/src/stage3.py), we separated total standardized log-price change by bar `49` from the Bayesian expected headline fundamental `z_0_49`:
$$\text{mis}_{49} = \frac{\log(C_{49})}{\hat{\sigma}_i} - z_{0..49}$$
Adding `mis_49` (mean coefficient `-0.0225`) lifted OOF Sharpe from **`3.4035` → `3.4736`** (`Exp3b_plus_mis49`), improving **every single fold** (`+0.070` Sharpe overall).

---

## 4. Stage 4 Meta-Models, Direct Sharpe Optimization & Rejected Hypotheses

In [src/stage4.py](file:///home/cosmintianu/hrt/src/stage4.py), we trained diverse models on leak-free OOF structural features (predicting `y / σ_hat`, then sizing by `1 / σ_hat`):

1. **Centered Parametric Bayes + OU (`Exp4a_Parametric_Bayes_OU_centered`, `3.4791`)**: Just 2 structural terms (`z_post`, `mis_49`), centered using training-fold mean.
2. **Compact Ridge / Huber (`Exp4b` `3.4862` / `Exp4d` `3.4893`)**: Adds 4 regularized signals (`recent_3_excess_z`, `late_sum_abs_e`, `vol_gk`, `z_delta`).
3. **Direct-Sharpe Linear Optimizer (`Exp4e_DirectSharpe_Linear`, `3.5081`)**: Uses L-BFGS-B to directly minimize `-Sharpe(pred, y) + α ||w||²` (nested-CV `α`), aligning parameter weights directly with the asymmetric Sharpe denominator.
4. **Shallow Regularized GBDT (`Exp4f_HGBR_Shallow`, `3.4547`)**: `HistGradientBoostingRegressor` (`max_depth=3`, `min_samples_leaf=150`, `l2_regularization=25.0`), adding fold-level diversity (strongest on Fold 4: `3.4401`).
5. **Final 5-Fold CV Ensemble (`Exp4k_Ensemble_Param_DS_HGBR`, `3.5236`)**:
   $$\text{pred} = 0.4 \cdot \tilde{p}_{\text{Param}} + 0.4 \cdot \tilde{p}_{\text{DirectSharpe}} + 0.2 \cdot \tilde{p}_{\text{HGBR}}$$
   (each component normalized by its training-fold std; OOS predictions average all 5 fold ensembles).

### Hypotheses We Tested & Rejected (Scientific Rigor)
Showing what *didn't* work is just as convincing in a presentation:
- **Slot fillers (`$180M`, `12%`, regions, topics)** → Rejected (`Exp1f`: `3.2881` vs `3.2907`; ANOVA `3/42` significant).
- **Non-additive headline saturation** (`z_post_sq_signed`, `late_sum_sq_signed`) → Rejected (`t = +0.13`, `t = +0.16` in residual diagnostics — news impacts are strictly linear/additive).
- **Late-headline sub-bar timing / stochastic amplitude** (`late_bar_b_surprise`, `late_post_b_surprise`) → Rejected (`t = -0.04`, `t = +0.32`).
- **Bar-49 raw OHLC wicks / gaps** (`Exp3c_plus_bar49_ohlc`) → Rejected (dropped Sharpe `3.4620 → 3.4360`).
- **Kitchen-sink 17-feature Ridge** (`Exp4c_Ridge_Full`) → Rejected (`3.4365` vs `3.4862` compact; heavily regularized to `alpha = 1000`).

---

## 5. End-to-End Pipeline & Results Progression

```mermaid
flowchart LR
    A["Bars 0..49 OHLC"] --> B["Calibrated Garman-Klass Vol (sigma_hat)"]
    C["Headlines 0..49"] --> D["Parse 80 Companies & 50 Templates"]
    D --> E["5-Sector Combinatorial Prior"]
    A --> F["Standardized Returns r / sigma_hat"]
    B --> F
    E --> G["Tempered Bayes Posterior (tau = 0.50)"]
    F --> G
    G --> H["Expected Drift z_post & OU Mispricing mis_49"]
    B --> I["Direct-Sharpe + Ridge/Param + HGBR"]
    H --> I
    I --> J["Size by 1 / sigma_hat -> Ensemble (3.5236 Sharpe)"]
```

| Stage | Model | 5-Fold OOF Sharpe | Fold Mean ± Std | Corr | Key Idea Added |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Stage 0 | `Exp0_keyword_predictor` | `0.5676` | `0.5714 ± 0.1714` | `0.04772` | Notebook `"secures"` / `"decline"` baseline |
| Stage 1 | `Exp1c_tmpl_no_sec_filter` | `3.0399` | `3.0406 ± 0.1804` | `0.20957` | 50 templates + `0..99` boxcar deconvolution |
| Stage 1 | `Exp1d_tmpl_sec_filter` | `3.2907` | `3.2917 ± 0.2041` | `0.22960` | Zero out out-of-sector distractors |
| Stage 2 | `Exp2b_StdEM_prior_inv_sigma` | `3.3655` | `3.3632 ± 0.2060` | `0.22257` | `impact ∝ σ_i`, Garman–Klass `1/σ_hat` sizing |
| Stage 2 | `Exp2f_StdEM_post_t0.50_inv_sigma` | `3.4035` | `3.4020 ± 0.2247` | `0.22715` | Exact 2nd-moment EM (`ρ=0.2861`), Bayes `τ=0.50` |
| Stage 3 | `Exp3b_plus_mis49` | `3.4736` | `3.4743 ± 0.2460` | `0.23046` | OU mispricing `log(C49)/σ_hat - z_0_49` |
| Stage 4 | `Exp4e_DirectSharpe_Linear` | `3.5081` | `3.5010 ± 0.2954` | `0.23178` | BFGS Direct Sharpe optimization |
| **Stage 4** | **`Exp4k_Ensemble_Param_DS_HGBR`** | **`3.5236`** | **`3.5207 ± 0.2582`** | **`0.23261`** | **5-fold CV blend (`0.4 Param + 0.4 DS + 0.2 HGBR`)** |

---

## 6. Codebase Map

- [src/parsing.py](file:///home/cosmintianu/hrt/src/parsing.py): Loads parquet files, parses all 80 companies and 50 canonical templates, and recovers the exact 5 sectors of 16 via co-occurrence connected components.
- [src/cv.py](file:///home/cosmintianu/hrt/src/cv.py): Fixed 5-fold CV splitter, exact `sessions.py`-matching Sharpe/correlation metrics, and verified submission writer.
- [src/stage1.py](file:///home/cosmintianu/hrt/src/stage1.py): Stage 0 keyword baseline and Stage 1 deconvolved boxcar ridge regression.
- [src/bayes_model.py](file:///home/cosmintianu/hrt/src/bayes_model.py): Garman–Klass volatility calibration, exact 4-slot second-moment standardized EM (`fit_standardized_em`), and `0..49` Bayesian posterior inference (`infer_standardized_bayes_0_49`).
- [src/stage3.py](file:///home/cosmintianu/hrt/src/stage3.py): Stage 3 feature engineering (`mis_49`, volatility blends, late-headline diagnostics) and residual analysis.
- [src/stage4.py](file:///home/cosmintianu/hrt/src/stage4.py): Direct Sharpe optimizer, regularized Ridge/Huber/HGBR meta-models, OOF blending, and `generate_top3_submission`.
- [GEMINI.md](file:///home/cosmintianu/hrt/GEMINI.md): Full research plan and experiment log.
- [predictions.csv](file:///home/cosmintianu/hrt/predictions.csv): Verified 10,000-row OOS submission (`258,798` bytes, zero NaNs, distribution aligned with OOF).

---

## 7. 5-Minute Presentation Script & Q&A Cheat Sheet

### Slide-by-Slide Outline (5 Minutes)
1. **Slide 1 — Framing (30s)**: State the task (predict `49 → 59` market-adjusted return, scored by Sharpe, 10-upload budget) and why we prioritized simulator reverse-engineering + leak-free 5-fold CV over blind ML.
2. **Slide 2 — Data Structure & Deconvolution (1m)**: Show the closed universe (80 companies in 5 sectors of 16, 50 templates) and the `[0.05, 0.10×9, 0.05]` boxcar impulse response (`0.5676 → 3.0399`).
3. **Slide 3 — The 4-Company Secret & Bayesian Inference (1m)**: Explain `1 self + 2 peers + 1 distractor`, zero out-of-sector impact (`3.2907`), and how Bayesian inference over `0..49` separates the target stock from its peers.
4. **Slide 4 — Volatility Law & Debugging EM (1m)**: Highlight `impact ∝ σ_i`, Garman–Klass `r = 0.8345`, the `E[A^T A]` EM fix (`3.1862 → 3.4035`), and `1 / σ_i` Sharpe sizing.
5. **Slide 5 — Mean Reversion, Direct Sharpe & Ensemble (1m)**: Show `mis_49` (`3.4736`), Direct Sharpe optimization (`3.5081`), rejected hypotheses (saturation, sub-bar timing), and final `3.5236` ensemble.
6. **Slide 6 — Validation & Sanity Checks (30s)**: Per-fold stability (`3.5207 ± 0.2582`), `OOF` vs `OOS` distribution match, and clean handling of the 0-headline OOS session.

### Likely Q&A Questions & Sharp Answers
- **Q1: Why didn't you use pretrained NLP / LLMs on the headlines?**
  - Every OOS headline body is 100% present in `ins`, and all 428 bodies collapse into 50 canonical templates with `~3,000–45,000` training observations per template. Exact deconvolution on `0..99` estimates template impacts with `t`-stats up to `34.8`, beating any generic text prior.
- **Q2: How did you guarantee zero leakage from bars `50..99`?**
  - Training folds (`tr`) are allowed to use `0..99` to learn static structural parameters (`z_tmpl`, `ρ`, `vol_cal_weights`, meta-weights). Validation folds (`va`) and OOS only ever pass `[:, :50]` OHLC arrays and `bar_ix <= 49` headlines into `infer_standardized_bayes_0_49` and `extract_stage3_features`.
- **Q3: Why divide `z_hat` by `σ_hat` instead of `σ_hat²`?**
  - Because `z_hat` is already in standardized units (`E[r / σ]`), so `E[r] = σ · z_hat` and `Var(r) ∝ σ²`. Thus `E[r] / Var(r) = (σ · z_hat) / σ² = z_hat / σ`.
- **Q4: Why did tempered Bayesian likelihood (`τ = 0.50`) beat `τ = 1.0` (`3.4035` vs `3.3830`)?**
  - Slightly tempering the log-likelihood accounts for unmodeled bar-to-bar return autocorrelation (OU mean reversion) and imperfect `σ_hat` estimation, preventing overconfident `0/1` posteriors when a peer happens to get a lucky noise draw.
- **Q5: What did you learn from the Stage 2 EM bug?**
  - Replacing `E[A^T A]` with `E[A]^T E[A]` in a latent-variable regression shrinks the Hessian and causes EM to overestimate parameters and collapse `ρ`. Checking the calibration slope (`OLS(y/σ ~ z_hat) ≈ 1.0`) immediately caught it.
- **Q6: What would you try next after checking the first Arcade OOS score?**
  - (1) Check if `z_tmpl` or `ρ` differs slightly in `3-company` vs `4-company` sessions or `(4,)` vs `(3,1)` regimes; (2) jointly include the OU parameter inside the Bayesian likelihood `0..49` rather than adding `mis_49` post-hoc; (3) test separate self vs. peer lag kernels inside standardized EM.
