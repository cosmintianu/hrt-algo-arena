"""Stage 4: Regularized ML meta-models, Direct-Sharpe optimization, and ensembling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler

from src.bayes_model import fit_standardized_em, infer_standardized_bayes_0_49
from src.cv import CVReport, compute_sharpe, evaluate_oof, get_folds
from src.parsing import ArenaDataset
from src.stage3 import build_oof_stage3_dataset, extract_stage3_features


def _fit_direct_sharpe_linear(
    X_tr: np.ndarray,
    sig_tr: np.ndarray,
    y_tr: np.ndarray,
    l2_alpha: float,
    w_init: np.ndarray,
) -> np.ndarray:
    """Optimize linear weights w in pred = (X @ w) / sig directly for regularized Sharpe."""
    # Standardize columns 1..p to unit std for uniform L2 regularization; keep col 0 (z_post) unpenalized around 1.0
    means = X_tr.mean(axis=0)
    stds = np.maximum(X_tr.std(axis=0), 1e-8)
    # Do not shift z_post; keep exact centering on intercept separately or let y_tr demean handle it
    X_sc = (X_tr - means) / stds
    X_sc[:, 0] = X_tr[:, 0] / stds[0]  # keep zero at 0 for z_post

    # Map w_init into scaled space
    w0 = np.zeros(X_tr.shape[1] + 1, dtype=np.float64)  # [w_features..., bias]
    w0[:-1] = w_init * stds
    w0[-1] = 0.0

    def obj(params: np.ndarray) -> float:
        w = params[:-1]
        b = params[-1]
        pred = (X_sc @ w + b) / sig_tr
        pnl = pred * y_tr
        mu = np.mean(pnl)
        sd = np.std(pnl, ddof=1) + 1e-12
        sharpe = mu / sd * np.sqrt(252.0)
        # Regularize non-primary weights + bias toward 0, and anchor norm of w
        reg = l2_alpha * (np.sum(w[1:] ** 2) + b * b + 0.1 * (w[0] - w0[0]) ** 2)
        return float(-sharpe + reg)

    res = minimize(obj, w0, method="BFGS", options={"maxiter": 200})
    w_scaled = res.x[:-1]
    b_scaled = res.x[-1]

    # Convert back to original feature space: X_sc @ w + b = X @ (w/stds) + (b - sum_{j>=1} w_j*means_j/stds_j)
    w_orig = w_scaled / stds
    b_orig = b_scaled - float(np.sum(w_scaled[1:] * means[1:] / stds[1:]))
    return np.append(w_orig, b_orig)


def run_stage4_experiments(
    ds: ArenaDataset,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[list[CVReport], dict[str, np.ndarray], pd.DataFrame]:
    """Run all Stage 4 models strictly inside 5-fold CV."""
    # Check ll_temp fine grid on z_post + mis_49 first!
    y = ds.ins_returns
    reports: list[CVReport] = []
    oof_dict: dict[str, np.ndarray] = {}

    for temp in [0.35, 0.50, 0.65]:
        X_tmp, _ = build_oof_stage3_dataset(ds, folds, ll_temp=temp)
        sig = X_tmp["sigma_hat"].to_numpy()
        y_z = y / sig
        oof_p = np.zeros(len(y))
        for tr, va in folds:
            reg = Ridge(alpha=10.0).fit(X_tmp.loc[tr, ["z_post", "mis_49"]], y_z[tr])
            oof_p[va] = reg.predict(X_tmp.loc[va, ["z_post", "mis_49"]]) / sig[va]
        rep = evaluate_oof(f"Exp4a_Parametric_Bayes_OU_t{temp:.2f}", oof_p, y, folds)
        reports.append(rep)
        oof_dict[rep.name] = oof_p
        if temp == 0.50:
            X_df = X_tmp

    sig = X_df["sigma_hat"].to_numpy()
    y_z = y / sig

    # Exp4a_centered: test subtracting training-fold mean prediction
    oof_centered = np.zeros(len(y))
    for tr, va in folds:
        reg = Ridge(alpha=10.0).fit(X_df.loc[tr, ["z_post", "mis_49"]], y_z[tr])
        p_tr = reg.predict(X_df.loc[tr, ["z_post", "mis_49"]]) / sig[tr]
        p_va = reg.predict(X_df.loc[va, ["z_post", "mis_49"]]) / sig[va]
        oof_centered[va] = p_va - np.mean(p_tr)
    reports.append(evaluate_oof("Exp4a_Parametric_Bayes_OU_centered", oof_centered, y, folds))
    oof_dict["Exp4a_Parametric_Bayes_OU_centered"] = oof_centered

    # Exp4b: Regularized Ridge on compact curated structural features (inner-CV alpha)
    compact_cols = ["z_post", "mis_49", "recent_3_excess_z", "late_sum_abs_e", "vol_gk", "z_delta"]
    full_cols = [
        "z_post", "z_prior", "z_delta", "mis_49", "mis_39", "mis_40_49",
        "recent_3_excess_z", "late_sum_abs_e", "late_cnt_40_49",
        "vol_gk", "vol_park", "vol_cc", "vol_resid_z",
        "post_entropy", "max_post_prob", "bar49_co_z", "gap49_z",
    ]
    for name, cols in [("Exp4b_Ridge_Compact", compact_cols), ("Exp4c_Ridge_Full", full_cols)]:
        oof_r = np.zeros(len(y))
        chosen_alphas = []
        for tr, va in folds:
            # Inner 4-fold CV for alpha
            inner_folds = get_folds(len(tr), n_splits=4, seed=123)
            best_a, best_s = 10.0, -1e9
            X_tr_raw = X_df.loc[tr, cols].to_numpy()
            X_va_raw = X_df.loc[va, cols].to_numpy()
            for alpha in [1.0, 10.0, 50.0, 200.0, 1000.0]:
                in_oof = np.zeros(len(tr))
                for itr, iva in inner_folds:
                    sc = StandardScaler().fit(X_tr_raw[itr])
                    reg = Ridge(alpha=alpha).fit(sc.transform(X_tr_raw[itr]), y_z[tr[itr]])
                    in_oof[iva] = reg.predict(sc.transform(X_tr_raw[iva])) / sig[tr[iva]]
                s = compute_sharpe(in_oof, y[tr])
                if s > best_s:
                    best_s = s
                    best_a = alpha
            chosen_alphas.append(best_a)
            sc = StandardScaler().fit(X_tr_raw)
            reg = Ridge(alpha=best_a).fit(sc.transform(X_tr_raw), y_z[tr])
            oof_r[va] = reg.predict(sc.transform(X_va_raw)) / sig[va]
        print(f"  {name} inner-CV alphas: {chosen_alphas}")
        reports.append(evaluate_oof(name, oof_r, y, folds))
        oof_dict[name] = oof_r

    # Exp4d: HuberRegressor on compact_cols (robust against heavy-tailed return days)
    oof_hub = np.zeros(len(y))
    for tr, va in folds:
        sc = StandardScaler().fit(X_df.loc[tr, compact_cols])
        reg = HuberRegressor(alpha=50.0, epsilon=1.5, max_iter=300).fit(sc.transform(X_df.loc[tr, compact_cols]), y_z[tr])
        oof_hub[va] = reg.predict(sc.transform(X_df.loc[va, compact_cols])) / sig[va]
    reports.append(evaluate_oof("Exp4d_Huber_Compact", oof_hub, y, folds))
    oof_dict["Exp4d_Huber_Compact"] = oof_hub

    # Exp4e: Direct-Sharpe Linear Optimizer on ["z_post", "mis_49", "recent_3_excess_z", "late_sum_abs_e", "vol_gk"]
    ds_cols = ["z_post", "mis_49", "recent_3_excess_z", "late_sum_abs_e", "vol_gk"]
    oof_ds = np.zeros(len(y))
    chosen_ds_alphas = []
    for tr, va in folds:
        X_tr_raw = X_df.loc[tr, ds_cols].to_numpy()
        X_va_raw = X_df.loc[va, ds_cols].to_numpy()
        inner_folds = get_folds(len(tr), n_splits=4, seed=123)
        best_a, best_s = 0.05, -1e9
        for l2_a in [0.01, 0.05, 0.2, 1.0]:
            in_oof = np.zeros(len(tr))
            for itr, iva in inner_folds:
                w_init = Ridge(alpha=10.0).fit(X_tr_raw[itr], y_z[tr[itr]]).coef_
                wb = _fit_direct_sharpe_linear(X_tr_raw[itr], sig[tr[itr]], y[tr[itr]], l2_a, w_init)
                in_oof[iva] = (X_tr_raw[iva] @ wb[:-1] + wb[-1]) / sig[tr[iva]]
            s = compute_sharpe(in_oof, y[tr])
            if s > best_s:
                best_s = s
                best_a = l2_a
        chosen_ds_alphas.append(best_a)
        w_init = Ridge(alpha=10.0).fit(X_tr_raw, y_z[tr]).coef_
        wb = _fit_direct_sharpe_linear(X_tr_raw, sig[tr], y[tr], best_a, w_init)
        oof_ds[va] = (X_va_raw @ wb[:-1] + wb[-1]) / sig[va]
    print(f"  Exp4e_DirectSharpe_Linear inner-CV l2_alphas: {chosen_ds_alphas}")
    reports.append(evaluate_oof("Exp4e_DirectSharpe_Linear", oof_ds, y, folds))
    oof_dict["Exp4e_DirectSharpe_Linear"] = oof_ds

    # Exp4f: Regularized HistGradientBoostingRegressor predicting y_z
    hgbr_cols = [
        "z_post", "z_prior", "mis_49", "mis_39", "mis_40_49",
        "recent_3_excess_z", "late_sum_abs_e", "late_cnt_40_49",
        "vol_gk", "vol_resid_z", "post_entropy", "max_post_prob",
    ]
    oof_hgbr = np.zeros(len(y))
    for tr, va in folds:
        est = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.03,
            max_iter=150,
            min_samples_leaf=150,
            l2_regularization=25.0,
            random_state=42,
        )
        est.fit(X_df.loc[tr, hgbr_cols], y_z[tr])
        oof_hgbr[va] = est.predict(X_df.loc[va, hgbr_cols]) / sig[va]
    reports.append(evaluate_oof("Exp4f_HGBR_Shallow", oof_hgbr, y, folds))
    oof_dict["Exp4f_HGBR_Shallow"] = oof_hgbr

    # Exp4g: Blends (normalize each component to unit OOF/train-fold std so scales match!)
    base_key = "Exp4a_Parametric_Bayes_OU_t0.50"
    for name, components in [
        ("Exp4g_Blend_Param_Ridge", [(base_key, 0.6), ("Exp4b_Ridge_Compact", 0.4)]),
        ("Exp4h_Blend_Param_DirectSharpe", [(base_key, 0.5), ("Exp4e_DirectSharpe_Linear", 0.5)]),
        ("Exp4i_Blend_Param_HGBR", [(base_key, 0.8), ("Exp4f_HGBR_Shallow", 0.2)]),
        ("Exp4j_Blend_Top3", [(base_key, 0.5), ("Exp4b_Ridge_Compact", 0.3), ("Exp4f_HGBR_Shallow", 0.2)]),
        ("Exp4k_Blend_Param_DS_HGBR", [("Exp4a_Parametric_Bayes_OU_centered", 0.4), ("Exp4e_DirectSharpe_Linear", 0.4), ("Exp4f_HGBR_Shallow", 0.2)]),
    ]:
        oof_b = np.zeros(len(y))
        for tr, va in folds:
            p_va = np.zeros(len(va))
            for k, wt in components:
                arr = oof_dict[k]
                sd = float(np.std(arr[tr])) + 1e-12
                p_va += wt * (arr[va] / sd)
            oof_b[va] = p_va
        reports.append(evaluate_oof(name, oof_b, y, folds))
        oof_dict[name] = oof_b

    return reports, oof_dict, X_df


def fit_and_predict_oos_ensemble(
    ds: ArenaDataset,
    folds: list[tuple[np.ndarray, np.ndarray]],
    ll_temp: float = 0.50,
    use_ridge_compact: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit 5-fold CV ensemble of training models and predict on OOS (and return OOF for distribution check)."""
    n_ins = len(ds.ins_sessions)
    n_oos = len(ds.oos_sessions)
    oof = np.zeros(n_ins, dtype=np.float64)
    oos_preds_folds = np.zeros((len(folds), n_oos), dtype=np.float64)

    cols = ["z_post", "mis_49"] if not use_ridge_compact else ["z_post", "mis_49", "recent_3_excess_z", "late_sum_abs_e", "vol_gk", "z_delta"]

    for fold_id, (tr, va) in enumerate(folds):
        em = fit_standardized_em(ds, tr, n_iters=10, l2_tmpl=1e-2)
        out_tr = infer_standardized_bayes_0_49(
            em, ds.ins_open[tr], ds.ins_close[tr], ds.ins_high[tr], ds.ins_low[tr], ds.ins_hl, tr, ll_temp=ll_temp
        )
        X_tr = extract_stage3_features(
            ds, em, out_tr, ds.ins_open[tr], ds.ins_high[tr], ds.ins_low[tr], ds.ins_close[tr], ds.ins_hl, tr
        )
        out_va = infer_standardized_bayes_0_49(
            em, ds.ins_open[va], ds.ins_close[va], ds.ins_high[va], ds.ins_low[va], ds.ins_hl, va, ll_temp=ll_temp
        )
        X_va = extract_stage3_features(
            ds, em, out_va, ds.ins_open[va], ds.ins_high[va], ds.ins_low[va], ds.ins_close[va], ds.ins_hl, va
        )

        sig_tr = X_tr["sigma_hat"].to_numpy()
        y_z_tr = ds.ins_returns[tr] / sig_tr

        if use_ridge_compact:
            sc = StandardScaler().fit(X_tr[cols])
            reg = Ridge(alpha=50.0).fit(sc.transform(X_tr[cols]), y_z_tr)
            oof[va] = reg.predict(sc.transform(X_va[cols])) / X_va["sigma_hat"].to_numpy()
        else:
            reg = Ridge(alpha=10.0).fit(X_tr[cols], y_z_tr)
            oof[va] = reg.predict(X_va[cols]) / X_va["sigma_hat"].to_numpy()

        oos_idx = np.arange(n_oos)
        out_oos = infer_standardized_bayes_0_49(
            em, ds.oos_open, ds.oos_close, ds.oos_high, ds.oos_low, ds.oos_hl, oos_idx, ll_temp=ll_temp
        )
        X_oos = extract_stage3_features(
            ds, em, out_oos, ds.oos_open, ds.oos_high, ds.oos_low, ds.oos_close, ds.oos_hl, oos_idx
        )
        if use_ridge_compact:
            oos_preds_folds[fold_id] = reg.predict(sc.transform(X_oos[cols])) / X_oos["sigma_hat"].to_numpy()
        else:
            oos_preds_folds[fold_id] = reg.predict(X_oos[cols]) / X_oos["sigma_hat"].to_numpy()

    return oof, oos_preds_folds.mean(axis=0)


def generate_top3_submission(
    ds: ArenaDataset,
    folds: list[tuple[np.ndarray, np.ndarray]],
    ll_temp: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, CVReport]:
    """Fit 5-fold CV ensemble of (0.4 Param_centered + 0.4 DirectSharpe + 0.2 HGBR) and predict OOS."""
    n_ins = len(ds.ins_sessions)
    n_oos = len(ds.oos_sessions)
    oos_idx = np.arange(n_oos)

    param_cols = ["z_post", "mis_49"]
    ds_cols = ["z_post", "mis_49", "recent_3_excess_z", "late_sum_abs_e", "vol_gk"]
    hgbr_cols = [
        "z_post", "z_prior", "mis_49", "mis_39", "mis_40_49",
        "recent_3_excess_z", "late_sum_abs_e", "late_cnt_40_49",
        "vol_gk", "vol_resid_z", "post_entropy", "max_post_prob",
    ]

    oof_blend = np.zeros(n_ins, dtype=np.float64)
    oos_folds = np.zeros((len(folds), n_oos), dtype=np.float64)

    for fold_id, (tr, va) in enumerate(folds):
        em = fit_standardized_em(ds, tr, n_iters=10, l2_tmpl=1e-2)
        out_tr = infer_standardized_bayes_0_49(
            em, ds.ins_open[tr], ds.ins_close[tr], ds.ins_high[tr], ds.ins_low[tr], ds.ins_hl, tr, ll_temp=ll_temp
        )
        X_tr = extract_stage3_features(
            ds, em, out_tr, ds.ins_open[tr], ds.ins_high[tr], ds.ins_low[tr], ds.ins_close[tr], ds.ins_hl, tr
        )
        out_va = infer_standardized_bayes_0_49(
            em, ds.ins_open[va], ds.ins_close[va], ds.ins_high[va], ds.ins_low[va], ds.ins_hl, va, ll_temp=ll_temp
        )
        X_va = extract_stage3_features(
            ds, em, out_va, ds.ins_open[va], ds.ins_high[va], ds.ins_low[va], ds.ins_close[va], ds.ins_hl, va
        )
        out_oos = infer_standardized_bayes_0_49(
            em, ds.oos_open, ds.oos_close, ds.oos_high, ds.oos_low, ds.oos_hl, oos_idx, ll_temp=ll_temp
        )
        X_oos = extract_stage3_features(
            ds, em, out_oos, ds.oos_open, ds.oos_high, ds.oos_low, ds.oos_close, ds.oos_hl, oos_idx
        )

        sig_tr = X_tr["sigma_hat"].to_numpy()
        sig_va = X_va["sigma_hat"].to_numpy()
        sig_oos = X_oos["sigma_hat"].to_numpy()
        y_tr = ds.ins_returns[tr]
        y_z_tr = y_tr / sig_tr

        # 1. Parametric Bayes + OU (centered)
        reg_p = Ridge(alpha=10.0).fit(X_tr[param_cols], y_z_tr)
        p_tr_1 = reg_p.predict(X_tr[param_cols]) / sig_tr
        mu_p1 = float(np.mean(p_tr_1))
        p_tr_1 = p_tr_1 - mu_p1
        p_va_1 = reg_p.predict(X_va[param_cols]) / sig_va - mu_p1
        p_oos_1 = reg_p.predict(X_oos[param_cols]) / sig_oos - mu_p1

        # 2. Direct-Sharpe Linear (inner-CV alpha)
        X_tr_ds = X_tr[ds_cols].to_numpy()
        X_va_ds = X_va[ds_cols].to_numpy()
        X_oos_ds = X_oos[ds_cols].to_numpy()
        inner_folds = get_folds(len(tr), n_splits=4, seed=123)
        best_a, best_s = 0.05, -1e9
        for l2_a in [0.01, 0.05, 0.2, 1.0]:
            in_oof = np.zeros(len(tr))
            for itr, iva in inner_folds:
                w_init = Ridge(alpha=10.0).fit(X_tr_ds[itr], y_z_tr[itr]).coef_
                wb = _fit_direct_sharpe_linear(X_tr_ds[itr], sig_tr[itr], y_tr[itr], l2_a, w_init)
                in_oof[iva] = (X_tr_ds[iva] @ wb[:-1] + wb[-1]) / sig_tr[iva]
            s = compute_sharpe(in_oof, y_tr)
            if s > best_s:
                best_s = s
                best_a = l2_a
        w_init = Ridge(alpha=10.0).fit(X_tr_ds, y_z_tr).coef_
        wb = _fit_direct_sharpe_linear(X_tr_ds, sig_tr, y_tr, best_a, w_init)
        p_tr_2 = (X_tr_ds @ wb[:-1] + wb[-1]) / sig_tr
        p_va_2 = (X_va_ds @ wb[:-1] + wb[-1]) / sig_va
        p_oos_2 = (X_oos_ds @ wb[:-1] + wb[-1]) / sig_oos

        # 3. Regularized HGBR
        est = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.03,
            max_iter=150,
            min_samples_leaf=150,
            l2_regularization=25.0,
            random_state=42,
        )
        est.fit(X_tr[hgbr_cols], y_z_tr)
        p_tr_3 = est.predict(X_tr[hgbr_cols]) / sig_tr
        p_va_3 = est.predict(X_va[hgbr_cols]) / sig_va
        p_oos_3 = est.predict(X_oos[hgbr_cols]) / sig_oos

        # Normalize each component to training-fold unit std before blending
        sd1 = float(np.std(p_tr_1)) + 1e-12
        sd2 = float(np.std(p_tr_2)) + 1e-12
        sd3 = float(np.std(p_tr_3)) + 1e-12

        oof_blend[va] = 0.4 * (p_va_1 / sd1) + 0.4 * (p_va_2 / sd2) + 0.2 * (p_va_3 / sd3)
        oos_folds[fold_id] = 0.4 * (p_oos_1 / sd1) + 0.4 * (p_oos_2 / sd2) + 0.2 * (p_oos_3 / sd3)

    report = evaluate_oof("Exp4k_Ensemble_Param_DS_HGBR", oof_blend, ds.ins_returns, folds)
    return oof_blend, oos_folds.mean(axis=0), report

