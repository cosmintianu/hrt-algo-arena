"""Data loading, headline parsing, canonical templates, and sector recovery."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

_REGIONS = (
    "Latin America",
    "North America",
    "Asia Pacific",
    "Southeast Asia",
    "Middle East",
    "Central Europe",
    "Scandinavia",
    "Europe",
)
_EXECS = (
    "Chief Operating Officer",
    "Chief Strategy Officer",
    "CEO",
    "CFO",
    "CTO",
)
_TOPICS = (
    "supply chain optimization",
    "precision manufacturing",
    "wireless connectivity",
    "renewable storage",
    "data analytics",
    "enterprise software",
    "cloud infrastructure",
    "cloud computing",
    "digital payments",
    "process automation",
    "automated logistics",
)
_PARTNERS = (
    "a major logistics provider",
    "a top-tier research institute",
    "a multinational manufacturer",
    "an international consortium",
    "a global retailer",
    "a leading cloud platform",
    "a national infrastructure operator",
    "a national infrastructure agency",
)
_LEADING_NON_COMPANY = frozenset({"Chief", "CEO", "CFO", "CTO", "COO", "Q1", "Q2", "Q3", "Q4"})


def split_company_body(headline: str) -> tuple[str, str]:
    """Split a headline into (company_name, body_text)."""
    words = headline.split()
    for i, w in enumerate(words):
        if i >= 2 and (w[0].islower() or w in _LEADING_NON_COMPANY):
            return " ".join(words[:i]), " ".join(words[i:])
    return " ".join(words[:2]), " ".join(words[2:])


def canonicalize_body(body: str) -> str:
    """Collapse slot fillers (amounts, percentages, regions, topics, partners) to 50 templates."""
    s = re.sub(r"\$\d+(?:\.\d+)?[BMK]?", "<AMT>", body)
    s = re.sub(r"\b\d+(?:\.\d+)?%", "<PCT>", s)
    for r in _REGIONS:
        s = s.replace(r, "<REG>")
    for e in _EXECS:
        s = s.replace(e, "<EXEC>")
    for t in _TOPICS:
        s = s.replace(t, "<TOPIC>")
    for p in _PARTNERS:
        s = s.replace(p, "<PARTNER>")
    if s.startswith("confirms participation in "):
        s = "confirms participation in <CONF>"
    elif s.startswith("to present at "):
        s = "to present at <CONF>"
    return s


@dataclass
class ArenaDataset:
    """Pre-parsed vectorized container for in-sample and out-of-sample sessions."""

    ins_sessions: np.ndarray  # (10000,)
    oos_sessions: np.ndarray  # (10000,)
    ins_open: np.ndarray  # (10000, 100)
    ins_high: np.ndarray  # (10000, 100)
    ins_low: np.ndarray  # (10000, 100)
    ins_close: np.ndarray  # (10000, 100)
    oos_open: np.ndarray  # (10000, 50)
    oos_high: np.ndarray  # (10000, 50)
    oos_low: np.ndarray  # (10000, 50)
    oos_close: np.ndarray  # (10000, 50)
    ins_returns: np.ndarray  # (10000,) market-adjusted return 49 -> 59
    companies: list[str]  # length 80
    comp_to_id: dict[str, int]
    comp_sector: np.ndarray  # (80,) values in {0..4}
    templates: list[str]  # length 50
    tmpl_to_id: dict[str, int]
    bodies: list[str]  # length 428
    body_to_id: dict[str, int]
    ins_hl: pd.DataFrame  # columns: session, sess_idx, bar_ix, headline, company, comp_id, sector, body, body_id, template, tmpl_id
    oos_hl: pd.DataFrame


def _pivot_bars(bars_df: pd.DataFrame, sessions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    arrays = []
    for col in ("open", "high", "low", "close"):
        wide = bars_df.pivot(index="session", columns="bar_ix", values=col).reindex(sessions)
        arrays.append(wide.to_numpy(dtype=np.float64))
    return tuple(arrays)  # type: ignore[return-value]


def _parse_hl_df(
    hl_df: pd.DataFrame,
    sess_to_idx: dict[int, int],
    comp_to_id: dict[str, int],
    comp_sector: np.ndarray,
    body_to_id: dict[str, int],
    tmpl_to_id: dict[str, int],
) -> pd.DataFrame:
    df = hl_df.copy()
    parsed = df["headline"].map(split_company_body)
    df["company"] = [p[0] for p in parsed]
    df["body"] = [p[1] for p in parsed]
    df["template"] = df["body"].map(canonicalize_body)
    df["sess_idx"] = df["session"].map(sess_to_idx).astype(np.int32)
    df["comp_id"] = df["company"].map(comp_to_id).astype(np.int32)
    df["sector"] = comp_sector[df["comp_id"].to_numpy()].astype(np.int32)
    df["body_id"] = df["body"].map(body_to_id).astype(np.int32)
    df["tmpl_id"] = df["template"].map(tmpl_to_id).astype(np.int32)
    return df


def load_dataset(data_dir: str | Path = ".") -> ArenaDataset:
    """Load parquet files, recover exact 5 sectors, and parse all headlines into integer IDs."""
    root = Path(data_dir)
    ins_bars = pd.read_parquet(root / "ins_bars.parquet")
    oos_bars = pd.read_parquet(root / "oos_bars.parquet")
    ins_hl_raw = pd.read_parquet(root / "ins_headlines.parquet")
    oos_hl_raw = pd.read_parquet(root / "oos_headlines.parquet")
    ins_ret_df = pd.read_parquet(root / "ins_returns.parquet").sort_values("session")

    ins_sessions = ins_ret_df["session"].to_numpy(dtype=np.int64)
    oos_sessions = np.sort(oos_bars["session"].unique()).astype(np.int64)
    ins_returns = ins_ret_df["returns"].to_numpy(dtype=np.float64)

    ins_open, ins_high, ins_low, ins_close = _pivot_bars(ins_bars, ins_sessions)
    oos_open, oos_high, oos_low, oos_close = _pivot_bars(oos_bars, oos_sessions)

    # Parse companies/bodies/templates across both datasets (unsupervised)
    ins_parsed = ins_hl_raw["headline"].map(split_company_body)
    oos_parsed = oos_hl_raw["headline"].map(split_company_body)

    companies = sorted({p[0] for p in ins_parsed} | {p[0] for p in oos_parsed})
    comp_to_id = {c: i for i, c in enumerate(companies)}
    bodies = sorted({p[1] for p in ins_parsed} | {p[1] for p in oos_parsed})
    body_to_id = {b: i for i, b in enumerate(bodies)}
    templates = sorted({canonicalize_body(b) for b in bodies})
    tmpl_to_id = {t: i for i, t in enumerate(templates)}

    # Recover exact 5 sectors from unsupervised session co-occurrence
    n_comp = len(companies)
    cooc = np.zeros((n_comp, n_comp), dtype=np.int32)
    for raw_df, parsed in ((ins_hl_raw, ins_parsed), (oos_hl_raw, oos_parsed)):
        tmp = pd.DataFrame({"session": raw_df["session"].to_numpy(), "cid": [comp_to_id[p[0]] for p in parsed]})
        for arr in tmp.groupby("session")["cid"].unique():
            for a in arr:
                for b in arr:
                    if a != b:
                        cooc[a, b] += 1

    n_sectors, labels = connected_components((cooc > 60).astype(np.int8), directed=False)
    assert n_sectors == 5, f"Expected 5 sectors, found {n_sectors}"
    counts = np.bincount(labels)
    assert np.all(counts == 16), f"Expected 5 sectors of size 16, got {counts}"
    comp_sector = labels.astype(np.int32)

    ins_sess_to_idx = {int(s): i for i, s in enumerate(ins_sessions)}
    oos_sess_to_idx = {int(s): i for i, s in enumerate(oos_sessions)}

    ins_hl = _parse_hl_df(ins_hl_raw, ins_sess_to_idx, comp_to_id, comp_sector, body_to_id, tmpl_to_id)
    oos_hl = _parse_hl_df(oos_hl_raw, oos_sess_to_idx, comp_to_id, comp_sector, body_to_id, tmpl_to_id)

    return ArenaDataset(
        ins_sessions=ins_sessions,
        oos_sessions=oos_sessions,
        ins_open=ins_open,
        ins_high=ins_high,
        ins_low=ins_low,
        ins_close=ins_close,
        oos_open=oos_open,
        oos_high=oos_high,
        oos_low=oos_low,
        oos_close=oos_close,
        ins_returns=ins_returns,
        companies=companies,
        comp_to_id=comp_to_id,
        comp_sector=comp_sector,
        templates=templates,
        tmpl_to_id=tmpl_to_id,
        bodies=bodies,
        body_to_id=body_to_id,
        ins_hl=ins_hl,
        oos_hl=oos_hl,
    )
