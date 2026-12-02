"""Stage 2: Standardized Structural EM (training 0..99) + Bayesian latent-stock inference (0..49)."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, csr_matrix, diags

from src.cv import CVReport, evaluate_oof
from src.parsing import ArenaDataset

_P_31 = 64.0 / 77.0
_P_4 = 13.0 / 77.0
_LN2 = float(np.log(2.0))


def compute_ohlc_vol_features(
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute OHLC volatility estimators strictly over the passed bar window."""
    n = close_arr.shape[0]
    n_bars = close_arr.shape[1]
    r = np.empty((n, n_bars), dtype=np.float64)
    r[:, 0] = np.log(close_arr[:, 0] / open_arr[:, 0])
    r[:, 1:] = np.diff(np.log(close_arr), axis=1)

    vol_cc = np.std(r, axis=1)
    hl_log = np.log(np.maximum(high_arr, 1e-12) / np.maximum(low_arr, 1e-12))
    co_log = np.log(np.maximum(close_arr, 1e-12) / np.maximum(open_arr, 1e-12))

    park_var = np.mean(hl_log * hl_log, axis=1) / (4.0 * _LN2)
    gk_var = np.mean(0.5 * hl_log * hl_log - (2.0 * _LN2 - 1.0) * co_log * co_log, axis=1)
    vol_park = np.sqrt(np.maximum(park_var, 1e-10))
    vol_gk = np.sqrt(np.maximum(gk_var, 1e-10))

    # Recent-window GK vol (last 15 bars) for potential vol mean-reversion/persistence
    hl_rec = hl_log[:, -15:]
    co_rec = co_log[:, -15:]
    gk_rec_var = np.mean(0.5 * hl_rec * hl_rec - (2.0 * _LN2 - 1.0) * co_rec * co_rec, axis=1)
    vol_gk_rec = np.sqrt(np.maximum(gk_rec_var, 1e-10))

    return {
        "vol_cc": vol_cc,
        "vol_park": vol_park,
        "vol_gk": vol_gk,
        "vol_gk_rec": vol_gk_rec,
    }


@dataclass
class SessionHypotheses:
    """Precomputed candidate hypotheses (sector S, target company c or unobserved) for a batch of sessions."""

    n_sessions: int
    n_hyps: int
    hyp_sess: np.ndarray
    hyp_sector: np.ndarray
    hyp_target_comp: np.ndarray
    hyp_prior: np.ndarray
    sess_start: np.ndarray
    sess_end: np.ndarray
    sess_comps: np.ndarray
    sess_comp_sectors: np.ndarray
    hyp_is_self_slot: np.ndarray
    hyp_is_peer_slot: np.ndarray
    hl_local_sess: np.ndarray
    hl_slot: np.ndarray
    hl_bar: np.ndarray
    hl_tmpl: np.ndarray


def _comb_prior_weights(obs_by_sector: list[list[int]], n_obs_total: int) -> list[tuple[int, int, float]]:
    hyps: list[tuple[int, int, float]] = []
    for s in range(5):
        in_s = obs_by_sector[s]
        n_s = len(in_s)
        n_out = n_obs_total - n_s
        if n_out > 1:
            continue
        if n_out == 1:
            if n_s > 3:
                continue
            w_single = _P_31 * (1.0 / 3.0) * (comb(16 - n_s, 3 - n_s) / (comb(16, 3) * 64.0))
            for c in in_s:
                hyps.append((s, c, w_single))
            if n_s < 3:
                hyps.append((s, -1, (3 - n_s) * w_single))
        else:
            w_31_single = _P_31 * (1.0 / 3.0) * (comb(16 - n_s, 3 - n_s) / comb(16, 3)) if n_s <= 3 else 0.0
            w_4_single = _P_4 * (1.0 / 4.0) * (comb(16 - n_s, 4 - n_s) / comb(16, 4)) if n_s <= 4 else 0.0
            w_single = w_31_single + w_4_single
            for c in in_s:
                hyps.append((s, c, w_single))
            w_unobs = (3 - n_s) * w_31_single if n_s < 3 else 0.0
            if n_s < 4:
                w_unobs += (4 - n_s) * w_4_single
            if w_unobs > 0.0:
                hyps.append((s, -1, w_unobs))
    return hyps


def build_session_hypotheses(
    hl_df: pd.DataFrame,
    sess_indices: np.ndarray,
    max_bar: int,
) -> SessionHypotheses:
    """Build candidate target-stock hypotheses for `sess_indices` using only headlines with bar_ix <= max_bar."""
    n_sessions = len(sess_indices)
    local_map = np.full(int(max(sess_indices.max(), 10000)) + 1, -1, dtype=np.int32)
    local_map[sess_indices] = np.arange(n_sessions, dtype=np.int32)

    s_idx_all = hl_df["sess_idx"].to_numpy()
    valid_mask = (hl_df["bar_ix"].to_numpy() <= max_bar) & (s_idx_all < len(local_map))
    local_s_all = np.where(valid_mask, local_map[np.minimum(s_idx_all, len(local_map) - 1)], -1)
    keep = local_s_all >= 0
    sub = hl_df.iloc[keep]
    hl_local_sess = local_s_all[keep].astype(np.int32)
    hl_comp = sub["comp_id"].to_numpy(dtype=np.int32)
    hl_sec = sub["sector"].to_numpy(dtype=np.int32)
    hl_bar = sub["bar_ix"].to_numpy(dtype=np.int32)
    hl_tmpl = sub["tmpl_id"].to_numpy(dtype=np.int32)

    sess_comps = np.full((n_sessions, 4), -1, dtype=np.int32)
    sess_comp_sectors = np.full((n_sessions, 4), -1, dtype=np.int32)
    hl_slot = np.zeros(len(hl_local_sess), dtype=np.int32)

    order = np.argsort(hl_local_sess, kind="mergesort")
    ls_ord = hl_local_sess[order]
    c_ord = hl_comp[order]
    sec_ord = hl_sec[order]

    bounds = np.searchsorted(ls_ord, np.arange(n_sessions + 1))
    hyp_sess_list: list[int] = []
    hyp_sec_list: list[int] = []
    hyp_tgt_list: list[int] = []
    hyp_pri_list: list[float] = []
    hyp_self_list: list[list[bool]] = []
    hyp_peer_list: list[list[bool]] = []
    sess_start = np.zeros(n_sessions, dtype=np.int32)
    sess_end = np.zeros(n_sessions, dtype=np.int32)

    for i in range(n_sessions):
        a, b = bounds[i], bounds[i + 1]
        sess_start[i] = len(hyp_sess_list)
        if a == b:
            hyp_sess_list.append(i)
            hyp_sec_list.append(0)
            hyp_tgt_list.append(-1)
            hyp_pri_list.append(1.0)
            hyp_self_list.append([False, False, False, False])
            hyp_peer_list.append([False, False, False, False])
            sess_end[i] = len(hyp_sess_list)
            continue

        cs = c_ord[a:b]
        ss = sec_ord[a:b]
        uniq_c, first_idx = np.unique(cs, return_index=True)
        uniq_s = ss[first_idx]
        n_obs = len(uniq_c)
        assert n_obs <= 4, f"Session local {i} has {n_obs} > 4 companies!"
        sess_comps[i, :n_obs] = uniq_c
        sess_comp_sectors[i, :n_obs] = uniq_s
        hl_slot[order[a:b]] = np.searchsorted(uniq_c, cs)

        obs_by_sector: list[list[int]] = [[] for _ in range(5)]
        for c_val, s_val in zip(uniq_c, uniq_s):
            obs_by_sector[int(s_val)].append(int(c_val))

        hyps = _comb_prior_weights(obs_by_sector, n_obs)
        tot_w = sum(w for _, _, w in hyps)
        for s_cand, tgt_c, w in hyps:
            hyp_sess_list.append(i)
            hyp_sec_list.append(s_cand)
            hyp_tgt_list.append(tgt_c)
            hyp_pri_list.append(w / tot_w)
            is_self = [int(uniq_c[k]) == tgt_c if k < n_obs else False for k in range(4)]
            is_peer = [
                (int(uniq_s[k]) == s_cand and int(uniq_c[k]) != tgt_c) if k < n_obs else False
                for k in range(4)
            ]
            hyp_self_list.append(is_self)
            hyp_peer_list.append(is_peer)
        sess_end[i] = len(hyp_sess_list)

    return SessionHypotheses(
        n_sessions=n_sessions,
        n_hyps=len(hyp_sess_list),
        hyp_sess=np.asarray(hyp_sess_list, dtype=np.int32),
        hyp_sector=np.asarray(hyp_sec_list, dtype=np.int32),
        hyp_target_comp=np.asarray(hyp_tgt_list, dtype=np.int32),
        hyp_prior=np.asarray(hyp_pri_list, dtype=np.float64),
        sess_start=sess_start,
        sess_end=sess_end,
        sess_comps=sess_comps,
        sess_comp_sectors=sess_comp_sectors,
        hyp_is_self_slot=np.asarray(hyp_self_list, dtype=bool),
        hyp_is_peer_slot=np.asarray(hyp_peer_list, dtype=bool),
        hl_local_sess=hl_local_sess,
        hl_slot=hl_slot,
        hl_bar=hl_bar,
        hl_tmpl=hl_tmpl,
    )


def _compute_bar_returns(open_arr: np.ndarray, close_arr: np.ndarray) -> np.ndarray:
    n, t_len = close_arr.shape
    r = np.empty((n, t_len), dtype=np.float64)
    r[:, 0] = np.log(close_arr[:, 0] / open_arr[:, 0])
    r[:, 1:] = np.diff(np.log(close_arr), axis=1)
    return r


def _build_slot_matrices(
    sh: SessionHypotheses,
    kernel: np.ndarray,
    n_bars: int,
    n_tmpl: int,
) -> list[csr_matrix]:
    """Build 4 sparse matrices S_k of shape (n_sessions * n_bars, n_tmpl) for slot k=0..3."""
    mats: list[csr_matrix] = []
    for k in range(4):
        m_slot = sh.hl_slot == k
        rows_l, cols_l, vals_l = [], [], []
        ls_k = sh.hl_local_sess[m_slot]
        b_k = sh.hl_bar[m_slot]
        t_k = sh.hl_tmpl[m_slot]
        for lag, kw in enumerate(kernel):
            if kw == 0.0:
                continue
            t = b_k + lag
            valid = (t >= 0) & (t < n_bars)
            rows_l.append(ls_k[valid] * n_bars + t[valid])
            cols_l.append(t_k[valid])
            vals_l.append(np.full(valid.sum(), kw, dtype=np.float64))
        if rows_l:
            S_k = coo_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(sh.n_sessions * n_bars, n_tmpl),
            ).tocsr()
        else:
            S_k = csr_matrix((sh.n_sessions * n_bars, n_tmpl), dtype=np.float64)
        mats.append(S_k)
    return mats


def _build_slot_drifts(
    sh: SessionHypotheses,
    z_tmpl: np.ndarray,
    kernel: np.ndarray,
    n_bars: int,
) -> np.ndarray:
    n_sess = sh.n_sessions
    Z = np.zeros((n_sess, 4, n_bars), dtype=np.float64)
    z_hl = z_tmpl[sh.hl_tmpl]
    for lag, kw in enumerate(kernel):
        if kw == 0.0:
            continue
        t = sh.hl_bar + lag
        valid = (t >= 0) & (t < n_bars)
        np.add.at(Z, (sh.hl_local_sess[valid], sh.hl_slot[valid], t[valid]), z_hl[valid] * kw)
    return Z


def _e_step_standardized(
    sh: SessionHypotheses,
    r_tilde_dm: np.ndarray,  # (n_sessions, n_bars)
    Z_slot: np.ndarray,  # (n_sessions, 4, n_bars)
    rho: float,
    var_z: float,
    ll_temp: float = 1.0,
    max_ll_bar: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact posterior P(H_k | r_tilde, hl) and expected standardized drifts."""
    hs = sh.hyp_sess
    Z_h_self = np.einsum("hk,hkt->ht", sh.hyp_is_self_slot.astype(np.float64), Z_slot[hs])
    Z_h_peer = np.einsum("hk,hkt->ht", sh.hyp_is_peer_slot.astype(np.float64), Z_slot[hs])
    mu_h = Z_h_self + rho * Z_h_peer

    t_end = r_tilde_dm.shape[1] if max_ll_bar is None else min(max_ll_bar + 1, r_tilde_dm.shape[1])
    resid_h = r_tilde_dm[hs, :t_end] - mu_h[:, :t_end]
    sse_h = np.sum(resid_h * resid_h, axis=1)
    log_post = np.log(np.maximum(sh.hyp_prior, 1e-300)) - ll_temp * 0.5 * sse_h / max(var_z, 1e-6)

    post = np.zeros(sh.n_hyps, dtype=np.float64)
    for i in range(sh.n_sessions):
        a, b = sh.sess_start[i], sh.sess_end[i]
        lp = log_post[a:b]
        lp = lp - np.max(lp)
        e = np.exp(lp)
        post[a:b] = e / np.sum(e)

    mu_exp = np.zeros_like(r_tilde_dm)
    np.add.at(mu_exp, hs, post[:, None] * mu_h)
    return post, mu_exp


@dataclass
class StandardizedEMModel:
    """Fitted standardized generative parameters from training fold bars 0..99."""

    bar_mean_tilde: np.ndarray  # (100,) mean standardized bar return
    z_tmpl: np.ndarray  # (50,) self 10-bar template impact in sigma units
    kernel: np.ndarray  # (11,) lag kernel summing to 1.0
    rho: float  # peer / self spillover ratio
    var_z: float  # standardized residual bar variance (~1.0)
    vol_cal_weights: np.ndarray  # [w_gk, w_park, w_cc, intercept] calibrating 0..49 -> future vol_cc
    gk_to_cc_full: float  # scalar calibrating 0..99 GK vol -> 0..99 CC residual scale


def fit_standardized_em(
    ds: ArenaDataset,
    train_idx: np.ndarray,
    n_iters: int = 10,
    l2_tmpl: float = 1e-2,
) -> StandardizedEMModel:
    """Fit volatility calibration + exact second-moment standardized EM on train_idx."""
    # 1. Calibrate 0..49 OHLC vol predictors -> future 50..99 close-to-close bar vol
    vf_0_49 = compute_ohlc_vol_features(
        ds.ins_open[train_idx, :50],
        ds.ins_high[train_idx, :50],
        ds.ins_low[train_idx, :50],
        ds.ins_close[train_idx, :50],
    )
    r_50_99 = np.diff(np.log(ds.ins_close[train_idx, 49:]), axis=1)  # 50 bars: 50..99
    future_vol_cc = np.std(r_50_99, axis=1)

    X_vol = np.column_stack([vf_0_49["vol_gk"], vf_0_49["vol_park"], vf_0_49["vol_cc"], np.ones(len(train_idx))])
    vol_cal_weights, *_ = np.linalg.lstsq(X_vol, future_vol_cc, rcond=None)

    # Full 0..99 GK vol calibrated onto the exact same CC vol scale for training EM
    vf_0_99 = compute_ohlc_vol_features(
        ds.ins_open[train_idx],
        ds.ins_high[train_idx],
        ds.ins_low[train_idx],
        ds.ins_close[train_idx],
    )
    r_all = _compute_bar_returns(ds.ins_open[train_idx], ds.ins_close[train_idx])
    gk_to_cc_full = float(np.mean(future_vol_cc) / np.mean(vf_0_99["vol_gk"]))
    sigma_tr = np.maximum(vf_0_99["vol_gk"] * gk_to_cc_full, 1e-4)

    r_tilde = r_all / sigma_tr[:, None]
    bar_mean_tilde = r_tilde.mean(axis=0)
    r_tilde_dm = r_tilde - bar_mean_tilde[None, :]
    r_flat = r_tilde_dm.ravel()

    sh = build_session_hypotheses(ds.ins_hl, train_idx, max_bar=99)
    kernel = np.array([0.05] + [0.10] * 9 + [0.05], dtype=np.float64)
    n_tmpl = len(ds.templates)
    n_tr = len(train_idx)

    # Precompute 4 sparse slot design matrices ONCE
    S_mats = _build_slot_matrices(sh, kernel, n_bars=100, n_tmpl=n_tmpl)
    # Precompute S_k^T @ S_l is NOT constant because C[i,k,l] varies by session, so we use diags(repeat(C[:,k,l], 100))

    rho = 0.33
    var_z = float(np.mean(r_tilde_dm * r_tilde_dm))
    post = sh.hyp_prior.copy()
    hs = sh.hyp_sess
    is_self_f = sh.hyp_is_self_slot.astype(np.float64)
    is_peer_f = sh.hyp_is_peer_slot.astype(np.float64)

    z_tmpl = np.zeros(n_tmpl, dtype=np.float64)
    for _ in range(n_iters):
        hyp_a = is_self_f + rho * is_peer_f  # (n_hyps, 4)

        # First moment E[a_{i,k}] (n_tr, 4)
        E_a = np.zeros((n_tr, 4), dtype=np.float64)
        np.add.at(E_a, hs, post[:, None] * hyp_a)

        # Exact second moment C_{i,k,l} = sum_h post[h] * a_{h,k} * a_{h,l} (n_tr, 4, 4)
        hyp_aa = hyp_a[:, :, None] * hyp_a[:, None, :]  # (n_hyps, 4, 4)
        C = np.zeros((n_tr, 4, 4), dtype=np.float64)
        np.add.at(C, hs, post[:, None, None] * hyp_aa)

        # Build exact RHS & LHS for 50x50 template solve
        rhs = np.zeros(n_tmpl, dtype=np.float64)
        lhs = l2_tmpl * np.eye(n_tmpl, dtype=np.float64)
        for k in range(4):
            w_k = np.repeat(E_a[:, k], 100)
            rhs += S_mats[k].T @ (w_k * r_flat)
            for l in range(k, 4):
                w_kl = np.repeat(C[:, k, l], 100)
                block = (S_mats[k].T @ diags(w_kl) @ S_mats[l]).toarray()
                lhs += block
                if l != k:
                    lhs += block.T

        z_tmpl = np.linalg.solve(lhs, rhs)
        Z_slot = _build_slot_drifts(sh, z_tmpl, kernel, n_bars=100)

        # E-step
        post, _ = _e_step_standardized(sh, r_tilde_dm, Z_slot, rho=rho, var_z=var_z)

        # Exact M-step for rho
        Z_h_self = np.einsum("hk,hkt->ht", is_self_f, Z_slot[hs])
        Z_h_peer = np.einsum("hk,hkt->ht", is_peer_f, Z_slot[hs])
        num = np.sum(post * np.sum(Z_h_peer * (r_tilde_dm[hs] - Z_h_self), axis=1))
        den = np.sum(post * np.sum(Z_h_peer * Z_h_peer, axis=1)) + 1e-12
        rho = float(np.clip(num / den, 0.0, 1.0))

        # Exact M-step for var_z
        resid_h = r_tilde_dm[hs] - (Z_h_self + rho * Z_h_peer)
        var_z = float(np.sum(post * np.sum(resid_h * resid_h, axis=1)) / (n_tr * 100.0))

    return StandardizedEMModel(
        bar_mean_tilde=bar_mean_tilde,
        z_tmpl=z_tmpl,
        kernel=kernel,
        rho=rho,
        var_z=var_z,
        vol_cal_weights=vol_cal_weights,
        gk_to_cc_full=gk_to_cc_full,
    )


def predict_calibrated_sigma(
    model: StandardizedEMModel,
    open_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    close_arr: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Predict calibrated bar sigma strictly from bars 0..49."""
    vf = compute_ohlc_vol_features(open_arr[:, :50], high_arr[:, :50], low_arr[:, :50], close_arr[:, :50])
    X_vol = np.column_stack([vf["vol_gk"], vf["vol_park"], vf["vol_cc"], np.ones(len(open_arr))])
    sigma_hat = np.maximum(X_vol @ model.vol_cal_weights, 1e-4)
    return sigma_hat, vf


@dataclass
class BayesStandardizedOutputs:
    sigma_hat: np.ndarray
    vol_features: dict[str, np.ndarray]
    z_prior_49_59: np.ndarray
    z_post_49_59: np.ndarray
    z_0_49: np.ndarray
    z_0_39: np.ndarray
    z_40_49: np.ndarray
    r50_tilde_dm: np.ndarray  # (N, 50)
    mu_exp_tilde: np.ndarray  # (N, 50)
    post_entropy: np.ndarray
    max_post_prob: np.ndarray


def infer_standardized_bayes_0_49(
    model: StandardizedEMModel,
    open_arr: np.ndarray,
    close_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    hl_df: pd.DataFrame,
    sess_indices: np.ndarray,
    ll_temp: float = 1.0,
    max_ll_bar: int | None = None,
) -> BayesStandardizedOutputs:
    """Run standardized Bayesian inference strictly using bars 0..49 and hl 0..49."""
    sigma_hat, vf = predict_calibrated_sigma(model, open_arr, high_arr, low_arr, close_arr)
    r50 = _compute_bar_returns(open_arr[:, :50], close_arr[:, :50])
    r50_tilde_dm = r50 / sigma_hat[:, None] - model.bar_mean_tilde[:50][None, :]

    sh = build_session_hypotheses(hl_df, sess_indices, max_bar=49)
    Z_slot = _build_slot_drifts(sh, model.z_tmpl, model.kernel, n_bars=50)

    post, mu_exp_tilde = _e_step_standardized(
        sh, r50_tilde_dm, Z_slot, rho=model.rho, var_z=model.var_z, ll_temp=ll_temp, max_ll_bar=max_ll_bar
    )

    n_sess = sh.n_sessions
    hyp_slot_w = sh.hyp_is_self_slot.astype(np.float64) + model.rho * sh.hyp_is_peer_slot.astype(np.float64)

    w_slot_post = np.zeros((n_sess, 4), dtype=np.float64)
    np.add.at(w_slot_post, sh.hyp_sess, post[:, None] * hyp_slot_w)

    w_slot_prior = np.zeros((n_sess, 4), dtype=np.float64)
    np.add.at(w_slot_prior, sh.hyp_sess, sh.hyp_prior[:, None] * hyp_slot_w)

    rem_weight = np.zeros(50, dtype=np.float64)
    for b in range(40, 50):
        rem_weight[b] = sum(model.kernel[t - b] for t in range(50, 60) if 0 <= t - b < len(model.kernel))

    z_hl_base = model.z_tmpl[sh.hl_tmpl]
    rem_hl = rem_weight[sh.hl_bar]

    z_post_49_59 = np.zeros(n_sess, dtype=np.float64)
    z_prior_49_59 = np.zeros(n_sess, dtype=np.float64)
    np.add.at(z_post_49_59, sh.hl_local_sess, w_slot_post[sh.hl_local_sess, sh.hl_slot] * z_hl_base * rem_hl)
    np.add.at(z_prior_49_59, sh.hl_local_sess, w_slot_prior[sh.hl_local_sess, sh.hl_slot] * z_hl_base * rem_hl)

    z_0_39 = np.sum(mu_exp_tilde[:, :40], axis=1)
    z_40_49 = np.sum(mu_exp_tilde[:, 40:50], axis=1)
    z_0_49 = z_0_39 + z_40_49

    post_entropy = np.zeros(n_sess, dtype=np.float64)
    max_post_prob = np.zeros(n_sess, dtype=np.float64)
    for i in range(n_sess):
        p = post[sh.sess_start[i] : sh.sess_end[i]]
        max_post_prob[i] = float(np.max(p))
        p_pos = p[p > 1e-12]
        post_entropy[i] = float(-np.sum(p_pos * np.log(p_pos)))

    return BayesStandardizedOutputs(
        sigma_hat=sigma_hat,
        vol_features=vf,
        z_prior_49_59=z_prior_49_59,
        z_post_49_59=z_post_49_59,
        z_0_49=z_0_49,
        z_0_39=z_0_39,
        z_40_49=z_40_49,
        r50_tilde_dm=r50_tilde_dm,
        mu_exp_tilde=mu_exp_tilde,
        post_entropy=post_entropy,
        max_post_prob=max_post_prob,
    )


def run_stage2_experiments(ds: ArenaDataset, folds: list[tuple[np.ndarray, np.ndarray]]) -> list[CVReport]:
    """Run fixed Standardized EM + Bayesian inference CV experiments."""
    n = len(ds.ins_sessions)
    preds = {
        "Exp2a_StdEM_prior_unscaled": np.zeros(n),
        "Exp2b_StdEM_prior_inv_sigma": np.zeros(n),
        "Exp2c_StdEM_post_t1.0_unscaled": np.zeros(n),
        "Exp2d_StdEM_post_t1.0_inv_sigma": np.zeros(n),
        "Exp2e_StdEM_post_t0.75_inv_sigma": np.zeros(n),
        "Exp2f_StdEM_post_t0.50_inv_sigma": np.zeros(n),
        "Exp2g_StdEM_post_039only_inv_sigma": np.zeros(n),
    }

    rhos = []
    var_zs = []
    for tr, va in folds:
        em = fit_standardized_em(ds, tr, n_iters=10, l2_tmpl=1e-2)
        rhos.append(em.rho)
        var_zs.append(em.var_z)

        out10 = infer_standardized_bayes_0_49(
            em, ds.ins_open[va], ds.ins_close[va], ds.ins_high[va], ds.ins_low[va], ds.ins_hl, va, ll_temp=1.0
        )
        out075 = infer_standardized_bayes_0_49(
            em, ds.ins_open[va], ds.ins_close[va], ds.ins_high[va], ds.ins_low[va], ds.ins_hl, va, ll_temp=0.75
        )
        out050 = infer_standardized_bayes_0_49(
            em, ds.ins_open[va], ds.ins_close[va], ds.ins_high[va], ds.ins_low[va], ds.ins_hl, va, ll_temp=0.50
        )
        out039 = infer_standardized_bayes_0_49(
            em, ds.ins_open[va], ds.ins_close[va], ds.ins_high[va], ds.ins_low[va], ds.ins_hl, va, ll_temp=1.0, max_ll_bar=39
        )

        sig = out10.sigma_hat
        preds["Exp2a_StdEM_prior_unscaled"][va] = out10.z_prior_49_59 * sig
        preds["Exp2b_StdEM_prior_inv_sigma"][va] = out10.z_prior_49_59 / sig
        preds["Exp2c_StdEM_post_t1.0_unscaled"][va] = out10.z_post_49_59 * sig
        preds["Exp2d_StdEM_post_t1.0_inv_sigma"][va] = out10.z_post_49_59 / sig
        preds["Exp2e_StdEM_post_t0.75_inv_sigma"][va] = out075.z_post_49_59 / sig
        preds["Exp2f_StdEM_post_t0.50_inv_sigma"][va] = out050.z_post_49_59 / sig
        preds["Exp2g_StdEM_post_039only_inv_sigma"][va] = out039.z_post_49_59 / sig

        # Print calibration diagnostic on fold 0
        if va[0] == folds[0][1][0]:
            y_z = ds.ins_returns[va] / sig
            s_pri = np.cov(out10.z_prior_49_59, y_z)[0, 1] / np.var(out10.z_prior_49_59)
            s_pos = np.cov(out10.z_post_49_59, y_z)[0, 1] / np.var(out10.z_post_49_59)
            print(f"Fold 0 calibration: OLS slope(y/sig ~ z_prior)={s_pri:.4f}, slope(y/sig ~ z_post)={s_pos:.4f}")
            print(f"Fold 0 z-corr: prior={np.corrcoef(out10.z_prior_49_59, y_z)[0,1]:.5f}, post={np.corrcoef(out10.z_post_49_59, y_z)[0,1]:.5f}")

    print(f"Recovered exact EM rho: {[round(x, 4) for x in rhos]} | mean={np.mean(rhos):.4f}")
    print(f"Recovered var_z: {[round(x, 4) for x in var_zs]} | mean={np.mean(var_zs):.4f}")
    return [evaluate_oof(name, arr, ds.ins_returns, folds) for name, arr in preds.items()]
