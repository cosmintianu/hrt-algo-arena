"""Fixed 5-fold CV harness, exact Sharpe evaluation, and submission utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import sessions


def compute_sharpe(preds: np.ndarray, returns: np.ndarray) -> float:
    """Exact annualized Sharpe ratio matching sessions.py."""
    preds = np.asarray(preds, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    pnl = preds * returns
    return float(pnl.mean() / (pnl.std(ddof=1) + 1e-12) * np.sqrt(252.0))


def compute_corr(preds: np.ndarray, returns: np.ndarray) -> float:
    """Exact population correlation matching sessions.py."""
    x = np.asarray(preds, dtype=np.float64)
    y = np.asarray(returns, dtype=np.float64)
    xc = x - x.mean()
    yc = y - y.mean()
    cov_xy = float((xc * yc).mean())
    cov_xx = float((xc * xc).mean())
    cov_yy = float((yc * yc).mean())
    return float(cov_xy / np.sqrt(cov_xx * cov_yy + 1e-12))


@dataclass
class CVReport:
    name: str
    oof_sharpe: float
    fold_sharpes: list[float]
    fold_mean: float
    fold_std: float
    corr: float
    nonzero_frac: float
    mean_ret_pos: float
    mean_ret_neg: float

    def summary_str(self) -> str:
        folds = ", ".join(f"{s:.4f}" for s in self.fold_sharpes)
        return (
            f"[{self.name}] OOF Sharpe={self.oof_sharpe:.4f} | "
            f"Fold={self.fold_mean:.4f}±{self.fold_std:.4f} ({folds}) | "
            f"Corr={self.corr:.5f} | Nonzero={self.nonzero_frac:.3f}"
        )


def get_folds(n_samples: int = 10000, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic 5-fold split over in-sample sessions."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    idx = np.arange(n_samples)
    return [(tr, va) for tr, va in kf.split(idx)]


def evaluate_oof(
    name: str,
    oof_preds: np.ndarray,
    returns: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> CVReport:
    """Compute exact OOF Sharpe, per-fold Sharpe stats, correlation, and directional accuracy."""
    oof_preds = np.where(np.isfinite(oof_preds), oof_preds, 0.0).astype(np.float64)
    if folds is None:
        folds = get_folds(len(returns))
    fold_sharpes = [compute_sharpe(oof_preds[va], returns[va]) for _, va in folds]
    pos_mask = oof_preds > 0
    neg_mask = oof_preds < 0
    return CVReport(
        name=name,
        oof_sharpe=compute_sharpe(oof_preds, returns),
        fold_sharpes=fold_sharpes,
        fold_mean=float(np.mean(fold_sharpes)),
        fold_std=float(np.std(fold_sharpes, ddof=0)),
        corr=compute_corr(oof_preds, returns),
        nonzero_frac=float((oof_preds != 0).mean()),
        mean_ret_pos=float(returns[pos_mask].mean()) if pos_mask.any() else float("nan"),
        mean_ret_neg=float(returns[neg_mask].mean()) if neg_mask.any() else float("nan"),
    )


def write_verified_submission(
    oos_sessions: np.ndarray,
    oos_preds: np.ndarray,
    path: str | Path = "predictions.csv",
) -> Path:
    """Validate and write OOS predictions via sessions.write_submission."""
    oos_preds = np.asarray(oos_preds, dtype=np.float64)
    assert oos_preds.shape == (len(oos_sessions),), f"Shape mismatch: {oos_preds.shape}"
    assert np.all(np.isfinite(oos_preds)), "Non-finite OOS predictions detected!"
    df = pd.DataFrame({"session": oos_sessions, "pred": oos_preds})
    out_path = sessions.write_submission(prediction_df=df, path=path)
    # Double-check generated CSV
    written = pd.read_csv(out_path)
    assert list(written.columns) == ["headline_id", "pred"]
    assert len(written) == 10000
    assert written["pred"].isna().sum() == 0
    return out_path
