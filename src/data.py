"""Step 0: load, validate, and construct the panel target."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hash of a file's contents.

    Read the file in binary mode in 1 MiB chunks to avoid loading the
    entire file into memory. The file is opened read-only and is not
    modified.

    Args:
        path: Path to the file, provided as a string or a Path object.

    Returns:
        The SHA-256 digest as a 64-character lowercase hexadecimal string.
    """

    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_and_validate(path: str | Path, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Read the untouched CSV and enforce its declared schema."""
    date_col, stock_col, ivol_col = cfg["date_col"], cfg["stock_col"], cfg["ivol_col"]
    features = list(cfg["feature_cols"])
    expected = [date_col, stock_col, ivol_col, *features]
    df = pd.read_csv(path, na_values=cfg.get("na_values", []), keep_default_na=True)
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Required columns are missing: {missing_cols}")
        
    if len(features) != 40 or len(set(features)) != 40:
        raise ValueError("feature_cols must contain exactly 40 unique variables")
    
    df[date_col] = pd.to_datetime(df[date_col], errors="raise")
    if df[[stock_col, date_col]].isna().any().any():
        raise ValueError("Panel keys cannot be missing")

    duplicates = int(df.duplicated([stock_col, date_col]).sum())
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate stock-date keys")

    for col in [ivol_col, *features]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    report = {
        "rows": len(df),
        "stocks": int(df[stock_col].nunique()),
        "dates": int(df[date_col].nunique()),
        "date_min": str(df[date_col].min().date()),
        "date_max": str(df[date_col].max().date()),
        "duplicate_keys": duplicates,
        "missing_by_column": {k: int(v) for k, v in df[expected].isna().sum().items()},
        "sha256": file_sha256(path),
    }
    return df.sort_values([stock_col, date_col]).reset_index(drop=True), report


_IVOL_TRANSFORMS = {"level", "log"}


def prepare_ivol(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """Return the intraday-volatility series used for both target and predictor.

    The transform is applied *before* differencing, so with ``ivol_transform:
    log`` the target is ``log ivol[t+1] - log ivol[t]`` and the day-t
    predictor is ``log ivol[t]``. Rows listed in ``ivol_exclude`` are set to
    NaN; ``construct_target`` then excludes both the listed day
    (``missing_current_ivol``) and the previous day of the same stock
    (``missing_next_ivol_or_panel_end``), because both targets contain it.

    Args:
        df: Panel with stock, date and ivol columns.
        cfg: Data configuration. Optional keys: ``ivol_transform`` (``level``
            default, or ``log``) and ``ivol_exclude`` (list of
            ``[stock, date]`` pairs).

    Returns:
        Transformed ivol Series aligned to ``df.index``.

    Raises:
        ValueError: If the transform is unknown or log receives nonpositive
            values.
    """
    date_col, stock_col, ivol_col = cfg["date_col"], cfg["stock_col"], cfg["ivol_col"]
    ivol = df[ivol_col].astype(float).copy()
    for stock, day in cfg.get("ivol_exclude") or []:
        ivol[(df[stock_col] == stock) & (df[date_col] == pd.Timestamp(day))] = np.nan
    transform = cfg.get("ivol_transform", "level")
    if transform not in _IVOL_TRANSFORMS:
        raise ValueError(f"Unknown ivol_transform: {transform}")
    if transform == "log":
        if (ivol <= 0).any():
            raise ValueError("ivol_transform='log' requires strictly positive volatility")
        ivol = np.log(ivol)
    return ivol


def construct_target(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct next-date changes in intraday volatility and record exclusions.

    The ivol column is first replaced by :func:`prepare_ivol` (optional log
    transform and exclusions), so the target and the day-t ivol predictor are
    always on the same scale.

    Sort a copy of the input by stock and date, then build a shared calendar
    from all distinct non-missing dates in the input. Within each stock,
    retrieve the next observed date and its intraday volatility.

    Compute target = next_ivol - current_ivol for rows that pass the
    exclusion checks. Assign NaN otherwise. Exclusion reasons are assigned
    in the following order, with only the first applicable reason retained:
    missing current volatility; missing next volatility or no next record;
    and a next observed date that differs from the next shared-calendar
    date when both dates are available.

    The shared calendar reflects dates observed in the input, not an
    external exchange calendar. It can identify stock-specific gaps but
    cannot detect a trading session omitted for every stock.

    The input is expected to contain one row per stock and date, non-missing
    stock identifiers and dates, chronologically sortable date values, and
    numeric volatility values that are finite when present. These
    conditions are not validated here. The input DataFrame is not modified.

    Args:
        df: Stock-date panel containing the stock identifier, observation
            date, and intraday volatility columns.
        cfg: Configuration dictionary with keys "stock_col", "date_col",
            and "ivol_col", whose values identify the corresponding
            columns in df.

    Returns:
        A tuple (out, exclusions).

        out: A copy of df sorted by stock and date, retaining all input
            rows and their original index labels, with these columns
            added or overwritten:
            - feature_date: The current observation date.
            - label_end_date: The same stock's next observed date, retained
              even when the corresponding target is excluded.
            - ivol_next: Volatility from the same stock's next record.
            - target_exclusion_reason: The first applicable exclusion
              reason, or pd.NA if none applies.
            - target: Next volatility minus current volatility for rows
              without an exclusion reason, and NaN otherwise.

        exclusions: A DataFrame containing only excluded rows, with the
            configured stock identifier column, feature_date,
            label_end_date, and target_exclusion_reason. Its index is
            reset to consecutive integers.
    """

    date_col, stock_col, ivol_col = cfg["date_col"], cfg["stock_col"], cfg["ivol_col"]
    out = df.sort_values([stock_col, date_col]).copy()
    out[ivol_col] = prepare_ivol(out, cfg)
    calendar = pd.Index(sorted(out[date_col].dropna().unique()))
    next_date = dict(zip(calendar[:-1], calendar[1:]))

    #TODO: 'feature_date' seems like redundant with 'date_col'
    out["feature_date"] = out[date_col]
    out["label_end_date"] = out.groupby(stock_col, sort=False)[date_col].shift(-1)
    out["ivol_next"] = out.groupby(stock_col, sort=False)[ivol_col].shift(-1)
    expected_next = out[date_col].map(next_date)
    out["target_exclusion_reason"] = pd.NA
    out.loc[out[ivol_col].isna(), "target_exclusion_reason"] = "missing_current_ivol"
    out.loc[out["ivol_next"].isna() & out["target_exclusion_reason"].isna(), "target_exclusion_reason"] = "missing_next_ivol_or_panel_end"
    gap = out["label_end_date"].notna() & expected_next.notna() & out["label_end_date"].ne(expected_next)
    out.loc[gap & out["target_exclusion_reason"].isna(), "target_exclusion_reason"] = "not_next_panel_trading_date"
    valid = out["target_exclusion_reason"].isna()
    out["target"] = np.where(valid, out["ivol_next"] - out[ivol_col], np.nan)
    exclusions = (
        out.loc[~valid, [stock_col, "feature_date", "label_end_date", "target_exclusion_reason"]]
        .reset_index(drop=True)
    )
    return out, exclusions
