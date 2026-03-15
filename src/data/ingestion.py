import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import COLUMN_NAMES, RAW_DIR, FEATURE_DIR, RUL_CLIP, DROP_SENSORS


def compute_file_checksum(filepath: Path) -> str:
    return hashlib.md5(filepath.read_bytes()).hexdigest()


def load_raw_file(filepath: Path) -> pd.DataFrame:
    """
    Lire le fichier (sep=espaces, pas de header),
    garder 26 colonnes, renommer avec COLUMN_NAMES,
    caster unit_id et cycle en int.
    """
    # C-MAPSS: fichiers espace-séparés, parfois avec colonnes vides en fin de ligne
    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        header=None,
        engine="python",
    )

    # On garde uniquement les 26 premières colonnes utiles (2 + 3 + 21)
    # (Certains dumps peuvent contenir des colonnes "vides" supplémentaires)
    df = df.iloc[:, :26].copy()

    if len(COLUMN_NAMES) != 26:
        raise ValueError(f"COLUMN_NAMES doit contenir 26 noms, trouvé: {len(COLUMN_NAMES)}")

    df.columns = COLUMN_NAMES

    # Cast types
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)

    return df


def add_rul(df: pd.DataFrame, clip: int = RUL_CLIP) -> pd.DataFrame:
    """
    Pour chaque moteur, RUL = max_cycle - cycle.
    Clipper à 125 (RUL_CLIP).
    """
    df = df.copy()

    # max cycle par moteur
    max_cycle = df.groupby("unit_id")["cycle"].max().rename("max_cycle")
    df = df.merge(max_cycle, on="unit_id", how="left")

    df["RUL"] = (df["max_cycle"] - df["cycle"]).astype(int)

    if clip is not None:
        df["RUL"] = df["RUL"].clip(upper=int(clip))

    df = df.drop(columns=["max_cycle"])
    return df


def validate_dataframe(df: pd.DataFrame) -> dict:
    """
    Verifier:
    - n_rows
    - n_units
    - missing_pct
    - duplicate_rows (sur unit_id, cycle)
    - cycles_monotonic (par unit_id)
    - sensors zero variance (global)
    """
    info: dict = {}

    info["n_rows"] = int(len(df))
    info["n_units"] = int(df["unit_id"].nunique())

    # % de manquants global (toutes colonnes)
    missing_pct = float(df.isna().mean().mean() * 100.0)
    info["missing_pct"] = missing_pct

    # doublons sur (unit_id, cycle)
    dup = int(df.duplicated(subset=["unit_id", "cycle"]).sum())
    info["duplicate_rows"] = dup

    # cycles monotones croissants par moteur (après tri)
    def _is_monotonic(group: pd.DataFrame) -> bool:
        g = group.sort_values("cycle")
        return bool(g["cycle"].is_monotonic_increasing)

    cycles_ok = df.groupby("unit_id", sort=False).apply(_is_monotonic).all()
    info["cycles_monotonic"] = bool(cycles_ok)

    # capteurs à variance nulle (ou quasi nulle) — on reporte ceux à 0 exact
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    if sensor_cols:
        variances = df[sensor_cols].var(numeric_only=True)
        zero_var = variances[variances.fillna(0) == 0].index.tolist()
    else:
        zero_var = []

    info["zero_variance_sensors"] = zero_var

    return info


def drop_low_variance_sensors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Supprimer les colonnes listées dans DROP_SENSORS.
    (On ignore celles qui n'existent pas pour éviter de planter.)
    """
    df = df.copy()
    to_drop = [c for c in DROP_SENSORS if c in df.columns]
    return df.drop(columns=to_drop, errors="ignore")


def ingest_fd001():
    """
    Pipeline complet :
    - charger train_FD001.txt
    - ajouter RUL
    - drop capteurs low variance (liste)
    - valider
    - sauver Parquet + manifest (MD5 + stats)
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)

    train_path = RAW_DIR / "train_FD001.txt"
    if not train_path.exists():
        raise FileNotFoundError(f"Fichier introuvable: {train_path}")

    df = load_raw_file(train_path)
    df = add_rul(df, clip=RUL_CLIP)
    df = drop_low_variance_sensors(df)

    # Validation + seuils simples (à ajuster si vous avez une convention projet)
    checks = validate_dataframe(df)

    # Exemple de règles minimales cohérentes avec l'énoncé
    # - pas de doublons
    # - cycles monotones
    # - < 0.1% de manquants
    if checks["duplicate_rows"] != 0:
        raise ValueError(f"Validation échouée: doublons détectés = {checks['duplicate_rows']}")
    if not checks["cycles_monotonic"]:
        raise ValueError("Validation échouée: cycles non monotones pour au moins un moteur")
    if checks["missing_pct"] >= 0.1:
        raise ValueError(f"Validation échouée: missing_pct trop élevé = {checks['missing_pct']:.4f}%")

    # Sauvegarde
    out_parquet = FEATURE_DIR / "fd001_train.parquet"
    df.to_parquet(out_parquet, index=False)

    # Manifest (checksum + stats + checks)
    manifest = {
        "input": {
            "path": str(train_path),
            "md5": compute_file_checksum(train_path),
        },
        "output": {
            "path": str(out_parquet),
            "md5": compute_file_checksum(out_parquet),
        },
        "schema": {
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        },
        "checks": checks,
        "rul_clip": int(RUL_CLIP),
        "dropped_sensors": [c for c in DROP_SENSORS if c in COLUMN_NAMES],
    }

    manifest_path = FEATURE_DIR / "fd001_train.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"✅ Parquet écrit: {out_parquet}")
    print(f"✅ Manifest écrit: {manifest_path}")
    print(f"ℹ️ Checks: {json.dumps(checks, indent=2)}")


def main():
    print("Ingestion NASA C-MAPSS FD001")
    ingest_fd001()


if __name__ == "__main__":
    main()