# tests/test_ingestion.py
"""
Tests ingestion. Completez au moins 3 tests.
"""
from pathlib import Path
import pandas as pd
import pytest

from src.data.ingestion import load_raw_file, add_rul, validate_dataframe
from src.config import RAW_DIR, COLUMN_NAMES, RUL_CLIP


def test_load_raw_file():
    """Le loader lit bien FD001, renomme, garde 26 colonnes et caste unit_id/cycle en int."""
    path = RAW_DIR / "train_FD001.txt"
    assert path.exists(), f"Fichier introuvable: {path}"

    df = load_raw_file(path)

    # 26 colonnes attendues (2 + 3 + 21)
    assert df.shape[1] == 26
    assert list(df.columns) == list(COLUMN_NAMES)

    # types
    assert pd.api.types.is_integer_dtype(df["unit_id"])
    assert pd.api.types.is_integer_dtype(df["cycle"])

    # sanity check
    assert df["unit_id"].min() >= 1
    assert df["cycle"].min() >= 1


def test_add_rul():
    """RUL = max_cycle - cycle (par unit), dernier cycle = 0, et clip <= RUL_CLIP."""
    path = RAW_DIR / "train_FD001.txt"
    df = load_raw_file(path)

    df_rul = add_rul(df, clip=RUL_CLIP)

    assert "RUL" in df_rul.columns
    assert df_rul["RUL"].min() >= 0
    assert df_rul["RUL"].max() <= RUL_CLIP

    # pour quelques moteurs, vérifier que le dernier cycle a RUL=0 (avant clip, c’est toujours vrai)
    for uid in df_rul["unit_id"].unique()[:5]:
        unit = df_rul[df_rul["unit_id"] == uid]
        last_row = unit.loc[unit["cycle"].idxmax()]
        assert int(last_row["RUL"]) == 0


def test_validate_dataframe():
    """La validation retourne les champs attendus et détecte doublons si on en injecte."""
    path = RAW_DIR / "train_FD001.txt"
    df = add_rul(load_raw_file(path), clip=RUL_CLIP)

    report = validate_dataframe(df)

    # champs attendus
    assert "n_rows" in report
    assert "n_units" in report
    assert "missing_pct" in report
    assert "duplicate_rows" in report
    assert "cycles_monotonic" in report
    assert "zero_variance_sensors" in report

    # dataset propre → pas de doublons (normalement)
    assert report["duplicate_rows"] == 0
    assert report["cycles_monotonic"] is True

    # On force un doublon pour vérifier que ça le détecte
    df_bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    report_bad = validate_dataframe(df_bad)
    assert report_bad["duplicate_rows"] >= 1

def test_rul_is_zero_at_max_cycle_for_all_units():
    """Sur tous les moteurs, le max cycle doit avoir RUL=0."""
    path = RAW_DIR / "train_FD001.txt"
    df = add_rul(load_raw_file(path), clip=RUL_CLIP)

    idx = df.groupby("unit_id")["cycle"].idxmax()
    last_rows = df.loc[idx]
    assert (last_rows["RUL"] == 0).all()