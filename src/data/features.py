"""
Feature Engineering NASA C-MAPSS FD001 (Étape 1.3)

- Rolling mean/std sur fenêtres 10, 20, 50
- Delta cycle-à-cycle
- Normalisation StandardScaler (fit sur train uniquement)
- Fenêtrage séquentiel (50 cycles) -> X_seq (3D) + y_seq
- Sauvegardes Parquet + scaler + arrays numpy
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

from src.config import FEATURE_DIR


WINDOWS = (10, 20, 50)
SEQ_LEN = 50

INPUT_PARQUET = FEATURE_DIR / "fd001_train.parquet"
OUT_FEATURED_PARQUET = FEATURE_DIR / "train_FD001_featured.parquet"
SCALER_PATH = FEATURE_DIR / "scaler.pkl"
X_SEQ_PATH = FEATURE_DIR / "X_seq.npy"
Y_SEQ_PATH = FEATURE_DIR / "y_seq.npy"
SEQ_META_PATH = FEATURE_DIR / "seq_meta.json"


def _sensor_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("sensor_")]


def add_rolling_features(df: pd.DataFrame, windows=WINDOWS) -> pd.DataFrame:
    df = df.sort_values(["unit_id", "cycle"]).copy()
    sensors = _sensor_cols(df)

    # Rolling mean/std par capteur et par moteur
    for w in windows:
        for col in sensors:
            g = df.groupby("unit_id")[col]
            df[f"{col}_mean_{w}"] = g.transform(lambda x: x.rolling(w, min_periods=1).mean())
            df[f"{col}_std_{w}"] = g.transform(lambda x: x.rolling(w, min_periods=1).std())

    # std -> NaN au début (min_periods=1) peut donner NaN si 1 valeur => on met 0
    std_cols = [c for c in df.columns if c.endswith(tuple([f"_std_{w}" for w in windows]))]
    df[std_cols] = df[std_cols].fillna(0.0)

    return df


def add_delta_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["unit_id", "cycle"]).copy()
    sensors = _sensor_cols(df)

    for col in sensors:
        df[f"{col}_delta"] = df.groupby("unit_id")[col].diff().fillna(0.0)

    return df


def fit_scaler_and_transform(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Fit StandardScaler sur le train (ici FD001 train), puis transform.
    On ne scale PAS: unit_id, cycle, RUL
    """
    df = df.copy()

    exclude = {"unit_id", "cycle", "RUL"}
    feature_cols = [c for c in df.columns if c not in exclude]

    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols].values)

    # sauvegarde scaler
    joblib.dump({"scaler": scaler, "feature_cols": feature_cols}, SCALER_PATH)

    return df, feature_cols


def create_sequences(df: pd.DataFrame, feature_cols: list[str], seq_len: int = SEQ_LEN):
    """
    Fenêtrage: pour chaque unit_id, on construit des séquences de longueur seq_len
    Target: RUL au dernier pas de temps de la fenêtre (cycle t+seq_len-1)
    Sortie:
    - X: (n_seq, seq_len, n_features)
    - y: (n_seq,)
    """
    df = df.sort_values(["unit_id", "cycle"]).copy()

    X_list = []
    y_list = []

    for uid, g in df.groupby("unit_id", sort=False):
        g = g.reset_index(drop=True)
        n = len(g)
        if n < seq_len:
            continue

        feats = g[feature_cols].to_numpy(dtype=np.float32)
        rul = g["RUL"].to_numpy(dtype=np.float32)

        for start in range(0, n - seq_len + 1):
            end = start + seq_len
            X_list.append(feats[start:end])
            y_list.append(rul[end - 1])

    X = np.stack(X_list, axis=0) if X_list else np.empty((0, seq_len, len(feature_cols)), dtype=np.float32)
    y = np.array(y_list, dtype=np.float32) if y_list else np.empty((0,), dtype=np.float32)

    return X, y


def run_fd001_features():
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_PARQUET.exists():
        raise FileNotFoundError(
            f"Input introuvable: {INPUT_PARQUET}. "
            "Lance d'abord l'étape 1.2 (ingestion) pour générer fd001_train.parquet."
        )

    df = pd.read_parquet(INPUT_PARQUET)

    # 1) Rolling
    df = add_rolling_features(df, windows=WINDOWS)

    # 2) Delta
    df = add_delta_features(df)

    # 3) StandardScaler (fit sur train)
    df_scaled, feature_cols = fit_scaler_and_transform(df)

    # 4) Sauvegarde features tabulaires
    df_scaled.to_parquet(OUT_FEATURED_PARQUET, index=False)

    # 5) Fenêtrage séquentiel
    X_seq, y_seq = create_sequences(df_scaled, feature_cols, seq_len=SEQ_LEN)
    np.save(X_SEQ_PATH, X_seq)
    np.save(Y_SEQ_PATH, y_seq)

    # Meta utile (dimensions, colonnes)
    meta = {
        "input_parquet": str(INPUT_PARQUET),
        "featured_parquet": str(OUT_FEATURED_PARQUET),
        "seq_len": int(SEQ_LEN),
        "n_sequences": int(X_seq.shape[0]),
        "n_features": int(X_seq.shape[2]) if X_seq.ndim == 3 else 0,
        "feature_cols": feature_cols,
    }
    SEQ_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("✅ Feature engineering terminé")
    print(f"➡ Parquet: {OUT_FEATURED_PARQUET}")
    print(f"➡ Scaler:  {SCALER_PATH}")
    print(f"➡ X_seq:   {X_SEQ_PATH} shape={X_seq.shape}")
    print(f"➡ y_seq:   {Y_SEQ_PATH} shape={y_seq.shape}")
    print(f"➡ Meta:    {SEQ_META_PATH}")


def main():
    print("Feature Engineering NASA C-MAPSS FD001 (Étape 1.3)")
    run_fd001_features()


if __name__ == "__main__":
    main()