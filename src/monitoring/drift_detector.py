"""Detection de drift via KS-test et PSI."""
import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-8


def _to_dataframe(data):
    """Normalize input into a pandas DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, pd.Series):
        return data.to_frame()
    arr = np.asarray(data)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("Expected 1D/2D array-like or DataFrame.")
    cols = [f"feature_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


def compute_psi(reference, current, n_bins=10):
    """
    Compute Population Stability Index (PSI).

    Interpretation:
    - PSI < 0.1: stable
    - 0.1 <= PSI <= 0.2: moderate drift
    - PSI > 0.2: significant drift
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]

    if ref.size == 0 or cur.size == 0:
        return {"psi": np.nan, "level": "insufficient_data", "is_drift": False}

    # Use reference quantiles to build robust bins.
    quantiles = np.linspace(0, 1, n_bins + 1)
    bins = np.unique(np.quantile(ref, quantiles))
    if bins.size < 2:
        # Constant reference distribution.
        diff = abs(np.nanmean(cur) - np.nanmean(ref))
        psi_val = float(diff)
        return {
            "psi": psi_val,
            "level": "stable" if psi_val < 0.1 else ("moderate" if psi_val <= 0.2 else "drift"),
            "is_drift": psi_val > 0.2,
        }

    ref_hist, _ = np.histogram(ref, bins=bins)
    cur_hist, _ = np.histogram(cur, bins=bins)

    ref_pct = ref_hist / max(ref_hist.sum(), 1)
    cur_pct = cur_hist / max(cur_hist.sum(), 1)

    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)

    psi_val = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    if psi_val < 0.1:
        level = "stable"
    elif psi_val <= 0.2:
        level = "moderate"
    else:
        level = "drift"

    return {"psi": psi_val, "level": level, "is_drift": psi_val > 0.2}


def detect_data_drift(reference, current, threshold=0.05):
    """
    KS-test + PSI per feature.

    Returns:
      {
        "threshold": float,
        "n_features": int,
        "drifted_features": int,
        "is_drift": bool,
        "features": {
          "<feature>": {
            "ks_statistic": float,
            "p_value": float,
            "is_drift": bool,
            "psi": float,
            "psi_level": str,
            "psi_is_drift": bool
          }, ...
        }
      }
    """
    ref_df = _to_dataframe(reference)
    cur_df = _to_dataframe(current)

    common_cols = [c for c in ref_df.columns if c in cur_df.columns]
    if not common_cols:
        raise ValueError("No common columns between reference and current data.")

    features = {}
    drift_count = 0

    for col in common_cols:
        ref_col = pd.to_numeric(ref_df[col], errors="coerce").to_numpy()
        cur_col = pd.to_numeric(cur_df[col], errors="coerce").to_numpy()
        ref_col = ref_col[np.isfinite(ref_col)]
        cur_col = cur_col[np.isfinite(cur_col)]

        if ref_col.size == 0 or cur_col.size == 0:
            features[col] = {
                "ks_statistic": np.nan,
                "p_value": np.nan,
                "is_drift": False,
                "psi": np.nan,
                "psi_level": "insufficient_data",
                "psi_is_drift": False,
            }
            continue

        ks_stat, p_value = stats.ks_2samp(ref_col, cur_col)
        psi_info = compute_psi(ref_col, cur_col, n_bins=10)
        is_drift = bool(p_value < threshold)

        if is_drift:
            drift_count += 1

        features[col] = {
            "ks_statistic": float(ks_stat),
            "p_value": float(p_value),
            "is_drift": is_drift,
            "psi": float(psi_info["psi"]) if not np.isnan(psi_info["psi"]) else np.nan,
            "psi_level": psi_info["level"],
            "psi_is_drift": bool(psi_info["is_drift"]),
        }

    return {
        "threshold": threshold,
        "n_features": len(common_cols),
        "drifted_features": drift_count,
        "is_drift": drift_count > 0,
        "features": features,
    }
