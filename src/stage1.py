"""Stage 0 and Stage 1 baseline experiments (deconvolved boxcar + sector filtering)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.cv import CVReport, evaluate_oof, get_folds
from src.parsing import ArenaDataset


def run_exp0_keyword_baseline(ds: ArenaDataset, folds: list[tuple[np.ndarray, np.ndarray]]) -> CVReport:
    """Reproduce the notebook keyword_predictor baseline on the 5-fold split."""
    hl049 = ds.ins_hl[ds.ins_hl["bar_ix"] <= 49]
    pos = hl049["headline"].str.contains("secures", regex=False).astype(np.float64)
    neg = hl049["headline"].str.contains("decline", regex=False).astype(np.float64)
    scores = (pos - neg).groupby(hl049["sess_idx"]).sum()
    preds = scores.reindex(np.arange(len(ds.ins_sessions)), fill_value=0.0).to_numpy()
    return evaluate_oof("Exp0_keyword_predictor", preds, ds.ins_returns, folds)


def _fit_deconvolved_effects(
    ds: ArenaDataset,
    train_idx: np.ndarray,
    use_body: bool = False,
    filter_majority_sector: bool = True,
    l2_reg: float = 1e-3,
    eb_shrink_lambda: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fit per-template (or per-body) 10-bar impact and lag kernel strictly on train_idx bars 0..99."""
    train_mask = np.zeros(len(ds.ins_sessions), dtype=bool)
    train_mask[train_idx] = True

    # Bar log-returns (n_train, 99): r[:, t-1] = log(close[t]/close[t-1]) for t=1..99
    close = ds.ins_close[train_idx]
    r = np.diff(np.log(close), axis=1)  # shape (N_tr, 99), col k is bar k+1
    # Demean across training sessions per bar
    r_dm = r - r.mean(axis=0, keepdims=True)

    # Map session -> local train row
    local_map = np.full(len(ds.ins_sessions), -1, dtype=np.int32)
    local_map[train_idx] = np.arange(len(train_idx), dtype=np.int32)

    hl = ds.ins_hl[train_mask[ds.ins_hl["sess_idx"].to_numpy()]].copy()
    hl["tr_row"] = local_map[hl["sess_idx"].to_numpy()]

    if filter_majority_sector:
        # Infer majority sector using ONLY bars 0..49 or full?
        # On training folds, using 0..99 gives cleaner deconvolution; at test time we only see 0..49.
        # Compute observed sector counts in 0..99 for training deconvolution
        sc = hl[["tr_row", "comp_id", "sector"]].drop_duplicates()
        sec_cnt = sc.groupby(["tr_row", "sector"]).size().rename("sec_cnt").reset_index()
        max_sec = sec_cnt.groupby("tr_row")["sec_cnt"].transform("max")
        sec_cnt["is_maj"] = sec_cnt["sec_cnt"] == max_sec
        # Keep companies in majority sector (tie -> keep all tied)
        hl = hl.merge(sec_cnt[["tr_row", "sector", "is_maj"]], on=["tr_row", "sector"], how="left")
        hl = hl[hl["is_maj"]].copy()

    # Fixed boxcar weights for bar lag k=0..10: [0.05, 0.1, ..., 0.1, 0.05]
    kernel = np.array([0.05] + [0.10] * 9 + [0.05], dtype=np.float64)

    # First estimate template-level (or body-level) impact via 10-bar forward returns (fast & exact initialization),
    # then refine via joint deconvolution on bar returns (r_dm = sum_h w_{tmpl(h)} * kernel[t - b_h] + eps)
    n_tr = len(train_idx)
    n_items = len(ds.bodies) if use_body else len(ds.templates)
    col_id = hl["body_id"].to_numpy() if use_body else hl["tmpl_id"].to_numpy()
    tr_row = hl["tr_row"].to_numpy()
    bar_ix = hl["bar_ix"].to_numpy()

    # Build sparse design matrix X_tr of shape (n_tr * 99, n_items) or solve normal equations X^T X w = X^T y
    # Since each headline touches at most 11 bars, building normal equations in vectorized form is super fast!
    from scipy.sparse import coo_matrix

    rows_list = []
    cols_list = []
    vals_list = []
    for lag, kw in enumerate(kernel):
        t = bar_ix + lag
        valid = (t >= 1) & (t <= 99)
        rows_list.append(tr_row[valid] * 99 + (t[valid] - 1))
        cols_list.append(col_id[valid])
        vals_list.append(np.full(valid.sum(), kw, dtype=np.float64))

    X = coo_matrix(
        (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate(cols_list))),
        shape=(n_tr * 99, n_items),
    ).tocsr()
    y = r_dm.ravel()

    XtX = (X.T @ X).toarray()
    Xty = X.T @ y
    # Solve ridge regression
    w = np.linalg.solve(XtX + l2_reg * np.eye(n_items), Xty)

    # Optionally estimate empirical lag kernel K(0..10) holding w fixed
    # K_lag = (sum_{h} w_h * r_dm[s_h, b_h + lag]) / (sum_h w_h^2) via 11x11 normal equations
    if eb_shrink_lambda > 0.0 and not use_body:
        # Empirical Bayes body residual on top of template score
        n_bodies = len(ds.bodies)
        b_id = hl["body_id"].to_numpy()
        # Residual bar return after removing template prediction
        r_pred_tmpl = (X @ w).reshape(n_tr, 99)
        r_resid = (r_dm - r_pred_tmpl).ravel()
        Xb = coo_matrix(
            (np.concatenate(vals_list), (np.concatenate(rows_list), np.concatenate([b_id[(bar_ix + lag >= 1) & (bar_ix + lag <= 99)] for lag in range(11)]))),
            shape=(n_tr * 99, n_bodies),
        ).tocsr()
        XbTXb = (Xb.T @ Xb).toarray()
        Xbt_r = Xb.T @ r_resid
        w_body_resid = np.linalg.solve(XbTXb + eb_shrink_lambda * np.eye(n_bodies), Xbt_r)
        return w, kernel, w_body_resid

    return w, kernel, None


def _predict_stage1(
    ds: ArenaDataset,
    sess_indices: np.ndarray,
    hl_df: pd.DataFrame,
    w: np.ndarray,
    kernel: np.ndarray,
    use_body: bool = False,
    filter_majority_sector: bool = True,
    w_body_resid: np.ndarray | None = None,
) -> np.ndarray:
    """Predict 49->59 return using ONLY bars 0..49 headlines."""
    # Remaining kernel weight over bars 50..59 for a headline at bar b in 40..49:
    # sum_{t=50..59} kernel[t - b]
    rem_weight = np.zeros(50, dtype=np.float64)
    for b in range(40, 50):
        rem_weight[b] = sum(kernel[t - b] for t in range(50, 60) if 0 <= t - b < len(kernel))

    sess_mask = np.zeros(max(int(sess_indices.max()) + 1, 10000), dtype=bool)
    sess_mask[sess_indices] = True

    hl = hl_df[sess_mask[hl_df["sess_idx"].to_numpy()] & (hl_df["bar_ix"] <= 49)].copy()

    if filter_majority_sector:
        # Using ONLY bars 0..49 headlines, infer sector weight per company
        sc = hl[["sess_idx", "comp_id", "sector"]].drop_duplicates()
        sec_cnt = sc.groupby(["sess_idx", "sector"]).size().rename("sec_cnt").reset_index()
        max_sec = sec_cnt.groupby("sess_idx")["sec_cnt"].transform("max")
        # If max_sec >= 2, only keep majority sector(s); if max_sec == 1 (e.g. (1,1) or (1,)), keep all
        sec_cnt["keep_w"] = np.where(max_sec >= 2, (sec_cnt["sec_cnt"] == max_sec).astype(np.float64), 1.0)
        hl = hl.merge(sec_cnt[["sess_idx", "sector", "keep_w"]], on=["sess_idx", "sector"], how="left")
    else:
        hl["keep_w"] = 1.0

    hl["rem_w"] = rem_weight[hl["bar_ix"].to_numpy()]
    item_score = w[hl["body_id"].to_numpy()] if use_body else w[hl["tmpl_id"].to_numpy()]
    if w_body_resid is not None:
        item_score = item_score + w_body_resid[hl["body_id"].to_numpy()]
    hl["contrib"] = item_score * hl["rem_w"] * hl["keep_w"]

    pred_series = hl.groupby("sess_idx")["contrib"].sum()
    preds = pred_series.reindex(sess_indices, fill_value=0.0).to_numpy(dtype=np.float64)
    return preds


def run_stage1_experiments(ds: ArenaDataset, folds: list[tuple[np.ndarray, np.ndarray]]) -> list[CVReport]:
    """Compare raw body vs canonical template, sector filtering, and EB shrinkage."""
    configs = [
        ("Exp1a_body_no_sec_filter", True, False, 1e-2, 0.0),
        ("Exp1b_body_sec_filter", True, True, 1e-2, 0.0),
        ("Exp1c_tmpl_no_sec_filter", False, False, 1e-3, 0.0),
        ("Exp1d_tmpl_sec_filter", False, True, 1e-3, 0.0),
        ("Exp1e_tmpl_plus_eb_body_lam5", False, True, 1e-3, 5.0),
        ("Exp1f_tmpl_plus_eb_body_lam20", False, True, 1e-3, 20.0),
    ]
    reports = []
    for name, use_body, sec_filt, l2, eb_lam in configs:
        oof = np.zeros(len(ds.ins_sessions), dtype=np.float64)
        for tr, va in folds:
            w, kernel, w_br = _fit_deconvolved_effects(
                ds, tr, use_body=use_body, filter_majority_sector=sec_filt, l2_reg=l2, eb_shrink_lambda=eb_lam
            )
            oof[va] = _predict_stage1(
                ds, va, ds.ins_hl, w, kernel, use_body=use_body, filter_majority_sector=sec_filt, w_body_resid=w_br
            )
        reports.append(evaluate_oof(name, oof, ds.ins_returns, folds))
    return reports
