# Algo Arena — 2-Minute Pitch & Easy Guide

> **The short version:** We went from **`0.57`** to **`3.52`** local Sharpe by playing detective on how the simulated market works, instead of throwing a black-box AI at headline text.

---

## 1. How to Open & Present [slides.html](file:///home/cosmintianu/hrt/slides.html)
- Double-click [slides.html](file:///home/cosmintianu/hrt/slides.html) (opens offline in any browser — 5 clean visual slides, paced for 2 minutes).
- **Controls**: `→` / `Space` for next slide, `←` for previous slide, **`N`** to show/hide your exact timed speaker notes, and **`Ctrl+P` → Save as PDF** if you want a PDF deck.

---

## 2. Your 2-Minute Plain-English Script (Matched to Slides 1–5)

### Slide 1 (`0:00–0:20`) — The Game & The Result
> "We see a stock's price and news headlines for bars 0 to 49, and have to predict whether the stock beats the market over bars 49 to 59. We're scored on consistency—the Sharpe ratio—and we only get 10 tries on the hidden test set. Instead of throwing a black-box AI at the text, we played detective and uncovered how the simulator actually works—lifting our local score from `0.57` to **`3.52`**."

### Slide 2 (`0:20–0:45`) — Clues #1 & #2: 50 Story Types + 10-Bar Echo (`0.57 → 3.04`)
> "First, every single headline comes from just **50 recurring story types**—like 'wins a contract' or 'misses revenue'—and the exact dollar or percentage numbers inside didn't change the price move.  
> Second, when news drops, the price **drifts steadily for exactly 10 bars**, then stops. So only headlines from bars 40 to 49 are still pushing after bar 49—and during training, we can learn from all 100 bars, giving us 10 times more examples. Just that jumped our score from `0.57` to **`3.04`**."

### Slide 3 (`0:45–1:15`) — Clue #3: Spotting the Real Stock (`3.04 → 3.29`)
> "Third, every session mixes headlines from **4 companies** and hides which one we're trading. We discovered the 80 companies form **5 industries of 16**, and every session has **3 companies from the stock's industry plus 1 random outsider**.  
> The outsider moves our stock **zero percent**—ignoring it jumped us to **`3.29`**. And among the 3 industry companies, the **real stock moves ~3.5× harder** than its two peers—so we check bars 0 to 49 to spotlight which company actually moved the price."

### Slide 4 (`1:15–1:40`) — Clues #4 & #5: Wildness + Rubber-Band Snapback (`3.29 → 3.47`)
> "Fourth, some sessions are calm and some are wild, which we measure accurately from bar highs and lows. Because Sharpe rewards consistency, we bet **more on calm stocks and less on wild stocks**, reaching **`3.40`**.  
> Fifth, real news moves **stay permanent**, while random price noise acts like a stretched rubber band and **snaps back**. Measuring how far the price drifted from its news value improved every single fold—reaching **`3.47`**."

### Slide 5 (`1:40–2:00`) — Final Blend & Ready to Submit (`3.52`)
> "Finally, we threw out noisy ideas that failed cross-validation—like headline saturation and bar-49 wicks—and blended our clean rules model with two lightweight ML models tuned directly for Sharpe. That reached **`3.52`**, verified with zero data leakage and ready for our first live upload."

---

## 3. Pocket Cheat Sheet (Plain English ↔ Technical Term)

If anyone asks for the technical details behind a slide, translate using these 5 lines:

| Plain-English Phrase on Slide | Technical Quant Term | Exact Verified Fact |
| :--- | :--- | :--- |
| "50 recurring story types" | 50 canonical headline templates | 428 bodies → 50 templates (`100%` `ins`↔`oos` overlap) |
| "Drifts steadily for 10 bars" | 10-bar flat boxcar impulse `[0.05, 0.10×9, 0.05]` | Jointly deconvolved across `0..99` via ridge regression |
| "Spotting the real stock in the crowd" | 5 sectors + Standardized Bayes EM | `0%` outsider impact; peer spillover `ρ = 0.2861`, `τ = 0.50` |
| "Bet more on calm, less on wild" | Garman–Klass OHLC vol + `1 / σ` Sharpe sizing | `r = 0.8345` with future vol; impact scales linearly with `σ` |
| "Rubber-band snapback" | Ornstein–Uhlenbeck (OU) mispricing | `mis_49 = log(C49)/σ_hat − z_0_49` (`3.4035 → 3.4736`) |

---

## 4. Appendix: Quick Judge Q&A & Codebase Links

- **Why not use an LLM on headlines?** All `428` OOS bodies exist in `ins` and collapse to `50` templates (`3,000–45,000` events each), so exact deconvolution beats generic embeddings.
- **How did you prevent data leakage?** Fixed 5-fold CV (`KFold(n_splits=5, shuffle=True, random_state=42)`): training folds use `0..99`; validation folds and OOS strictly use `0..49`. The 0-headline OOS edge case (`session 15577`) is handled cleanly (`pred = +0.1586`).
- **Why `1 / σ` instead of `1 / σ²`?** Because our forecast `z_hat` is already standardized (`E[r / σ]`), so `E[r] / Var(r) = (σ · z_hat) / σ² = z_hat / σ`.
- **Full scorecard & code**: [GEMINI.md](file:///home/cosmintianu/hrt/GEMINI.md) · [src/parsing.py](file:///home/cosmintianu/hrt/src/parsing.py) · [src/cv.py](file:///home/cosmintianu/hrt/src/cv.py) · [src/stage1.py](file:///home/cosmintianu/hrt/src/stage1.py) · [src/bayes_model.py](file:///home/cosmintianu/hrt/src/bayes_model.py) · [src/stage3.py](file:///home/cosmintianu/hrt/src/stage3.py) · [src/stage4.py](file:///home/cosmintianu/hrt/src/stage4.py) · [predictions.csv](file:///home/cosmintianu/hrt/predictions.csv) (`3.5236` OOF Sharpe, `3.5207 ± 0.2582`, `Corr = 0.23261`).
