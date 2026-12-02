"""Stage 3: Volatility calibration, OU mispricing, late-headline timing/amplitude, and residual diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.bayes_model import (
    BayesStandardizedOutputs,
    StandardizedEMModel,
    _compute_bar_returns,
    build_session_hypotheses,
    fit_standardized_em,
    infer_standardized_bayes_0_49,
)
from src.cv import CVReport, compute_sharpe, evaluate_oof, get_folds
from src.parsing import ArenaDataset


def extract_stage3_features(
    ds: ArenaDataset,
    model: StandardizedEMModel,
    out: BayesStandardizedOutputs,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
    hl_df: pd.DataFrame,
    sess_indices: np.ndarray,
) -> pd.DataFrame:
    """Build strictly leak-free (0..49 only) feature matrix for Stage 3 & Stage 4."""
    n = len(sess_indices)
    sig = out.sigma_hat
    vf = out.vol_features
    open50 = open_arr[:, :50]
    high50 = high_arr[:, :50]
    low50 = low_arr[:, :50]
    close50 = close_arr[:, :50]

    # Residual bar volatility (after removing Bayes expected drift)
    resid_bar = out.r50_tilde_dm - out.mu_exp_tilde
    vol_resid_z = np.std(resid_bar, axis=1)
    vol_resid = vol_resid_z * sig

    # Price levels / cumulative returns (in sigma units)
    logc_49 = np.log(close50[:, 49])
    logc_39 = np.log(close50[:, 39])
    logc_49_z = logc_49 / sig
    logc_39_z = logc_39 / sig

    # Mispricing (price move minus expected fundamental drift in sigma units)
    mis_49 = logc_49_z - out.z_0_49
    mis_39 = logc_39_z - out.z_0_39
    mis_40_49 = (logc_49 - logc_39) / sig - out.z_40_49

    # Late-headline (40..49) detailed realized-vs-expected & saturation features
    sh = build_session_hypotheses(hl_df, sess_indices, max_bar=49)
    # Recompute posterior slot weights cleanly via infer's mu_exp_tilde? Better: compute directly from E-step
    from src.bayes_model import _build_slot_drifts, _e_step_standardized

    Z_slot = _build_slot_drifts(sh, model.z_tmpl, model.kernel, n_bars=50)
    post, _ = _e_step_standardized(sh, out.r50_tilde_dm, Z_slot, rho=model.rho, var_z=model.var_z, ll_temp=0.50)
    hyp_slot_w = sh.hyp_is_self_slot.astype(np.float64) + model.rho * sh.hyp_is_peer_slot.astype(np.float64)
    w_slot_post = np.zeros((n, 4), dtype=np.float64)
    np.add.at(w_slot_post, sh.hyp_sess, post[:, None] * hyp_slot_w)

    # Per-headline expected 10-bar standardized drift
    e_hl = w_slot_post[sh.hl_local_sess, sh.hl_slot] * model.z_tmpl[sh.hl_tmpl]
    late_mask = sh.hl_bar >= 40
    ls_l = sh.hl_local_sess[late_mask]
    b_l = sh.hl_bar[late_mask]
    e_l = e_hl[late_mask]

    # Realized standardized excess on bar b itself and on bars b+1..49
    excess_mat = out.r50_tilde_dm - out.mu_exp_tilde  # (n, 50)
    # Cumulative excess from bar b+1..49 = cum_excess[:, 49] - cum_excess[:, b]
    cum_excess = np.cumsum(excess_mat, axis=1)
    bar_b_excess = excess_mat[ls_l, b_l]
    post_b_excess = cum_excess[ls_l, 49] - cum_excess[ls_l, b_l]

    # Weighted by e_l (or sign(e_l))
    late_bar_b_surprise = np.zeros(n, dtype=np.float64)
    late_post_b_surprise = np.zeros(n, dtype=np.float64)
    late_cnt_40_49 = np.zeros(n, dtype=np.float64)
    late_sum_abs_e = np.zeros(n, dtype=np.float64)
    late_sum_sq_signed = np.zeros(n, dtype=np.float64)
    max_abs_rem = np.zeros(n, dtype=np.float64)

    rem_weight = np.zeros(50, dtype=np.float64)
    for b in range(40, 50):
        rem_weight[b] = sum(model.kernel[t - b] for t in range(50, 60) if 0 <= t - b < len(model.kernel))
    e_rem = e_l * rem_weight[b_l]

    np.add.at(late_bar_b_surprise, ls_l, np.sign(e_l) * bar_b_excess)
    np.add.at(late_post_b_surprise, ls_l, np.sign(e_l) * post_b_excess)
    np.add.at(late_cnt_40_49, ls_l, 1.0)
    np.add.at(late_sum_abs_e, ls_l, np.abs(e_rem))
    # Signed squared sum for testing saturation / convexity
    np.add.at(late_sum_sq_signed, ls_l, np.sign(e_rem) * (e_rem ** 2))

    # OHLC bar-49 & bar-48..49 cues (standardized by sigma_hat)
    bar49_co_z = np.log(close50[:, 49] / open50[:, 49]) / sig
    bar49_hl_z = np.log(high50[:, 49] / low50[:, 49]) / sig
    bar49_pos_in_range = (close50[:, 49] - low50[:, 49]) / np.maximum(high50[:, 49] - low50[:, 49], 1e-8) - 0.5
    gap49_z = np.log(open50[:, 49] / close50[:, 48]) / sig
    recent_3_ret_z = np.log(close50[:, 49] / close50[:, 46]) / sig
    recent_3_excess_z = np.sum(excess_mat[:, 47:50], axis=1)

    # Number of total headlines in 0..49 & distinct companies observed
    cnt_0_49 = np.bincount(sh.hl_local_sess, minlength=n).astype(np.float64)
    n_obs_comp = np.sum(sh.sess_comps >= 0, axis=1).astype(np.float64)

    # Expected bar-b surprise weighted by e_rem (more direct test of timing vs amplitude)
    late_bar_b_e_prod = np.zeros(n, dtype=np.float64)
    late_post_b_e_prod = np.zeros(n, dtype=np.float64)
    np.add.at(late_bar_b_e_prod, ls_l, e_rem * bar_b_excess)
    np.add.at(late_post_b_e_prod, ls_l, e_rem * post_b_excess)

    return pd.DataFrame(
        {
            "sigma_hat": sig,
            "vol_gk": vf["vol_gk"],
            "vol_park": vf["vol_park"],
            "vol_cc": vf["vol_cc"],
            "vol_gk_rec": vf["vol_gk_rec"],
            "vol_resid": vol_resid,
            "vol_resid_z": vol_resid_z,
            "z_prior": out.z_prior_49_59,
            "z_post": out.z_post_49_59,
            "z_delta": out.z_post_49_59 - out.z_prior_49_59,
            "z_0_39": out.z_0_39,
            "z_40_49": out.z_40_49,
            "z_0_49": out.z_0_49,
            "logc_39_z": logc_39_z,
            "logc_49_z": logc_49_z,
            "mis_39": mis_39,
            "mis_49": mis_49,
            "mis_40_49": mis_40_49,
            "late_bar_b_surprise": late_bar_b_surprise,
            "late_post_b_surprise": late_post_b_surprise,
            "late_bar_b_e_prod": late_bar_b_e_prod,
            "late_post_b_e_prod": late_post_b_e_prod,
            "late_cnt_40_49": late_cnt_40_49,
            "late_sum_abs_e": late_sum_abs_e,
            "late_sum_sq_signed": late_sum_sq_signed,
            "z_post_sq_signed": np.sign(out.z_post_49_59) * (out.z_post_49_59 ** 2),
            "z_post_x_ent": out.z_post_49_59 * out.post_entropy,
            "bar49_co_z": bar49_co_z,
            "bar49_hl_z": bar49_hl_z,
            "bar49_pos": bar49_pos_in_range,
            "gap49_z": gap49_z,
            "recent_3_ret_z": recent_3_ret_z,
            "recent_3_excess_z": recent_3_excess_z,
            "post_entropy": out.post_entropy,
            "max_post_prob": out.max_post_prob,
            "cnt_0_49": cnt_0_49,
            "n_obs_comp": n_obs_comp,
        }
    )


def build_oof_stage3_dataset(
    ds: ArenaDataset,
    folds: list[tuple[np.ndarray, np.ndarray]],
    ll_temp: float = 0.50,
) -> tuple[pd.DataFrame, list[StandardizedEMModel]]:
    """Generate strictly out-of-fold Stage 2+3 features for all 10,000 ins sessions."""
    models: list[StandardizedEMModel] = []
    dfs: list[pd.DataFrame] = []
    idx_order: list[np.ndarray] = []

    for tr, va in folds:
        em = fit_standardized_em(ds, tr, n_iters=10, l2_tmpl=1e-2)
        models.append(em)
        out = infer_standardized_bayes_0_49(
            em, ds.ins_open[va], ds.ins_close[va], ds.ins_high[va], ds.ins_low[va], ds.ins_hl, va, ll_temp=ll_temp
        )
        feat_va = extract_stage3_features(
            ds, em, out, ds.ins_open[va], ds.ins_high[va], ds.ins_low[va], ds.ins_close[va], ds.ins_hl, va
        )
        feat_va["_orig_idx"] = va
        dfs.append(feat_va)
        idx_order.append(va)

    full = pd.concat(dfs, ignore_index=True).sort_values("_orig_idx").drop(columns=["_orig_idx"]).reset_index(drop=True)
    return full, models


def run_stage3_experiments(ds: ArenaDataset, folds: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[CVReport], pd.DataFrame]:
    """Run incremental Stage 3 CV experiments and residual diagnostics."""
    X_df, _ = build_oof_stage3_dataset(ds, folds, ll_temp=0.50)
    y = ds.ins_returns
    reports: list[CVReport] = []

    # --- Exp 3a: Volatility Estimator & Sizing exponent/shrinkage ---
    # Test different sigma denominators (all derived from 0..49 only!)
    sig_gk = X_df["sigma_hat"].to_numpy()
    z_post = X_df["z_post"].to_numpy()
    reports.append(evaluate_oof("Exp3a_base_zpost_inv_sig", z_post / sig_gk, y, folds))

    # In-fold tuned Ridge volatility model predicting future |r_49_59| (or future bar vol) using 0..49 vol features
    vol_cols = ["vol_gk", "vol_park", "vol_cc", "vol_gk_rec", "vol_resid"]
    oof_sig_blend = np.zeros(len(y))
    for tr, va in folds:
        # Target: future bar vol over 50..99 (available on training folds!)
        r_50_99 = np.diff(np.log(ds.ins_close[tr, 49:]), axis=1)
        fvol = np.std(r_50_99, axis=1)
        reg = Ridge(alpha=1e-4).fit(X_df.loc[tr, vol_cols], fvol)
        oof_sig_blend[va] = np.maximum(reg.predict(X_df.loc[va, vol_cols]), 1e-4)

    print(f"Vol corr with |y|: sigma_hat={np.corrcoef(sig_gk, np.abs(y))[0,1]:.5f}, sig_blend={np.corrcoef(oof_sig_blend, np.abs(y))[0,1]:.5f}")
    reports.append(evaluate_oof("Exp3a_zpost_inv_sig_blend", z_post / oof_sig_blend, y, folds))

    # Test (gamma, lam) grid evaluated via nested in-fold selection
    oof_tuned_pow = np.zeros(len(y))
    chosen_params = []
    for tr, va in folds:
        best_s = -1e9
        best_p = (1.0, 0.0)
        for gamma in [0.75, 0.9, 1.0, 1.1, 1.25]:
            for lam in [0.0, 0.0003, 0.0006, 0.001]:
                s = compute_sharpe(z_post[tr] / ((oof_sig_blend[tr] + lam) ** gamma), y[tr])
                if s > best_s:
                    best_s = s
                    best_p = (gamma, lam)
        chosen_params.append(best_p)
        oof_tuned_pow[va] = z_post[va] / ((oof_sig_blend[va] + best_p[1]) ** best_p[0])
    print("Exp3a nested-CV chosen (gamma, lam):", chosen_params)
    reports.append(evaluate_oof("Exp3a_zpost_tuned_sigma_pow", oof_tuned_pow, y, folds))

    # --- Exp 3b: OU / Mispricing Mean-Reversion ---
    y_z = y / oof_sig_blend
    ou_sets = [
        ("Exp3b_plus_mis49", ["z_post", "mis_49"]),
        ("Exp3b_plus_mis39_49", ["z_post", "mis_39", "mis_40_49"]),
        ("Exp3b_plus_logc49_z049", ["z_post", "logc_49_z", "z_0_49"]),
        ("Exp3b_plus_logc39_z039_4049", ["z_post", "logc_39_z", "z_0_39", "mis_40_49"]),
    ]
    for name, cols in ou_sets:
        oof_p = np.zeros(len(y))
        coefs = []
        for tr, va in folds:
            reg = Ridge(alpha=10.0).fit(X_df.loc[tr, cols], y_z[tr])
            coefs.append(np.round(reg.coef_, 4))
            oof_p[va] = reg.predict(X_df.loc[va, cols]) / oof_sig_blend[va]
        print(f"  {name} mean coefs: {np.round(np.mean(coefs, axis=0), 4)}")
        reports.append(evaluate_oof(name, oof_p, y, folds))

    # --- Exp 3c: Late-Headline Realized-vs-Expected & OHLC Sub-bar Timing ---
    late_cols_base = ["z_post", "mis_39", "mis_40_49"]
    late_tests = [
        ("Exp3c_plus_late_bar_b_surp", late_cols_base + ["late_bar_b_surprise"]),
        ("Exp3c_plus_late_post_b_surp", late_cols_base + ["late_post_b_surprise"]),
        ("Exp3c_plus_late_e_prods", late_cols_base + ["late_bar_b_e_prod", "late_post_b_e_prod"]),
        ("Exp3c_plus_bar49_ohlc", late_cols_base + ["bar49_co_z", "gap49_z", "recent_3_excess_z"]),
        ("Exp3c_all_verified", late_cols_base + ["late_bar_b_surprise", "late_post_b_surprise", "bar49_co_z", "gap49_z", "recent_3_excess_z"]),
    ]
    for name, cols in late_tests:
        oof_p = np.zeros(len(y))
        coefs = []
        for tr, va in folds:
            reg = Ridge(alpha=10.0).fit(X_df.loc[tr, cols], y_z[tr])
            coefs.append(reg.coef_)
            oof_p[va] = reg.predict(X_df.loc[va, cols]) / oof_sig_blend[va]
        print(f"  {name} mean coefs: {np.round(np.mean(coefs, axis=0), 4)}")
        reports.append(evaluate_oof(name, oof_p, y, folds))

    # --- Exp 3d: Residual Diagnostics ---
    best_cols = ["z_post", "mis_39", "mis_40_49"]
    oof_z_pred = np.zeros(len(y))
    for tr, va in folds:
        reg = Ridge(alpha=10.0).fit(X_df.loc[tr, best_cols], y_z[tr])
        oof_z_pred[va] = reg.predict(X_df.loc[va, best_cols])
    resid_z = y_z - oof_z_pred

    print("\n=== Exp 3d: RESIDUAL DIAGNOSTICS (resid_z = y/sigma - z_pred) ===")
    diag_cols = [
        "z_delta", "z_post_sq_signed", "z_post_x_ent", "late_sum_sq_signed",
        "late_cnt_40_49", "late_sum_abs_e", "late_bar_b_surprise", "late_post_b_surprise",
        "late_bar_b_e_prod", "late_post_b_e_prod", "bar49_co_z", "bar49_hl_z", "bar49_pos",
        "gap49_z", "recent_3_ret_z", "recent_3_excess_z", "post_entropy", "max_post_prob",
        "cnt_0_49", "vol_gk", "vol_resid_z",
    ]
    n_sqrt = np.sqrt(len(resid_z))
    for col in diag_cols:
        arr = X_df[col].to_numpy()
        if np.std(arr) < 1e-12:
            continue
        c = float(np.corrcoef(arr, resid_z)[0, 1])
        t = c * n_sqrt / np.sqrt(max(1.0 - c * c, 1e-12))
        if abs(t) >= 2.0:
            print(f"  {col:24s}: corr={c:+.5f}, t={t:+6.2f}  <-- SIGNIFICANT")
        else:
            print(f"  {col:24s}: corr={c:+.5f}, t={t:+6.2f}")

    # Also check residual mean by majority sector!
    hl049 = ds.ins_hl[ds.ins_hl["bar_ix"] <= 49]
    sc = hl049[["sess_idx", "comp_id", "sector"]].drop_duplicates()
    maj_sec = sc.groupby(["sess_idx", "sector"]).size().rename("cnt").reset_index().sort_values(["sess_idx", "cnt"], ascending=[True, False]).drop_duplicates("sess_idx")
    maj_sec_arr = maj_sec.set_index("sess_idx")["sector"].reindex(np.arange(len(y)), fill_value=-1).to_numpy()
    print("  Residual mean by majority sector:")
    for s in range(5):
        m = maj_sec_arr == s
        print(f"    sector {s} (n={m.sum()}): mean resid_z={resid_z[m].mean():+.5f}, se={resid_z[m].std()/np.sqrt(m.sum()):.5f}")

    return reports, X_df
