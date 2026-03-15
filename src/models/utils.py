"""
Fonctions utilitaires pour l'évaluation des modèles.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true, y_pred):
    """
    Calcule les métriques demandées :
    - MAE
    - RMSE
    - R2
    - sMAPE
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # sMAPE (Symmetric Mean Absolute Percentage Error)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    smape = np.mean(
        np.where(
            denominator == 0,
            0,
            np.abs(y_true - y_pred) / denominator
        )
    ) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "smape": float(smape),
    }