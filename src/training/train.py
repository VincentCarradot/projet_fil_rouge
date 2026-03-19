import argparse
import time
from pathlib import Path

import mlflow
import mlflow.lightgbm
import mlflow.sklearn
import mlflow.tensorflow
import mlflow.xgboost
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from sklearn.base import clone
from sklearn.model_selection import KFold, train_test_split

from src.config import RANDOM_SEED
from src.models.factory import get_model, list_models
from src.models.deep_learning import get_dl_callbacks
from src.models.utils import compute_metrics


FEATURES_PATH = Path("data/features/train_FD001_featured.parquet")
EXPERIMENT_NAME = "NASA_FD001_RUL"
MLFLOW_TRACKING_URI = "http://localhost:5000"
MODEL_NAME = "rul_fd001_model"
CV_FOLDS = 3


def _measure_latency_ms(model, x_sample: np.ndarray, n_runs: int = 200) -> float:
    """Simple average inference latency on a sample."""
    _ = model.predict(x_sample)

    start = time.perf_counter()
    for _ in range(n_runs):
        _ = model.predict(x_sample)
    end = time.perf_counter()

    return ((end - start) / n_runs) * 1000.0


def _build_sequences(df: pd.DataFrame, seq_len: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Build sliding windows by engine (unit_id) for DL models."""
    feature_cols = [c for c in df.columns if c not in ["RUL", "unit_id", "cycle"]]
    x_seq = []
    y_seq = []

    for _, group in df.sort_values(["unit_id", "cycle"]).groupby("unit_id"):
        xg = group[feature_cols].to_numpy()
        yg = group["RUL"].to_numpy(dtype=float)

        if len(group) < seq_len:
            continue

        for i in range(len(group) - seq_len + 1):
            j = i + seq_len
            x_seq.append(xg[i:j])
            y_seq.append(float(yg[j - 1]))

    if not x_seq:
        raise ValueError(f"Aucune sequence construite pour seq_len={seq_len}.")

    return np.asarray(x_seq), np.asarray(y_seq)


def _fit_tabular_model(model_name: str, model, x_train, y_train, x_val, y_val):
    """Train a tabular model with the right validation strategy."""
    if model_name == "xgboost":
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
    elif model_name == "lightgbm":
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            eval_metric="rmse",
        )
    else:
        model.fit(x_train, y_train)

    return model


def _cross_validate_tabular_model(
    model_name: str,
    x_data: pd.DataFrame,
    y_data: pd.Series,
    n_splits: int = CV_FOLDS,
) -> dict:
    """Run K-Fold cross-validation on tabular models and aggregate metrics."""
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    fold_metrics = []

    for train_idx, val_idx in kfold.split(x_data):
        x_fold_train = x_data.iloc[train_idx]
        x_fold_val = x_data.iloc[val_idx]
        y_fold_train = y_data.iloc[train_idx]
        y_fold_val = y_data.iloc[val_idx]

        fold_model = clone(get_model(model_name))
        _fit_tabular_model(
            model_name,
            fold_model,
            x_fold_train,
            y_fold_train,
            x_fold_val,
            y_fold_val,
        )

        y_fold_pred = fold_model.predict(x_fold_val)
        fold_metrics.append(compute_metrics(y_fold_val.to_numpy(), np.asarray(y_fold_pred)))

    cv_metrics = {}
    for metric_name in fold_metrics[0]:
        values = [fold[metric_name] for fold in fold_metrics]
        cv_metrics[f"cv_{metric_name}_mean"] = float(np.mean(values))
        cv_metrics[f"cv_{metric_name}_std"] = float(np.std(values))

    return cv_metrics


def _log_model_with_legacy_fallback(model_name: str, model) -> None:
    """Fallback when MLflow client uses logged-model endpoints unsupported by server."""
    try:
        if model_name == "xgboost":
            mlflow.xgboost.log_model(
                model,
                artifact_path="model",
                registered_model_name=MODEL_NAME,
            )
        elif model_name == "lightgbm":
            mlflow.lightgbm.log_model(
                model,
                artifact_path="model",
                registered_model_name=MODEL_NAME,
            )
        elif model_name in ["lstm", "cnn1d"]:
            mlflow.tensorflow.log_model(
                model,
                artifact_path="model",
                registered_model_name=MODEL_NAME,
            )
        else:
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                registered_model_name=MODEL_NAME,
            )
        return
    except MlflowException as exc:
        msg = str(exc)
        if "logged-models" not in msg or "404" not in msg:
            raise

    print(
        "WARNING: MLflow client/server mismatch detected on /logged-models. "
        "Using legacy logging fallback."
    )
    if model_name == "xgboost":
        Model._log_v2(
            artifact_path="model",
            flavor=mlflow.xgboost,
            registered_model_name=MODEL_NAME,
            xgb_model=model,
        )
    elif model_name == "lightgbm":
        Model._log_v2(
            artifact_path="model",
            flavor=mlflow.lightgbm,
            registered_model_name=MODEL_NAME,
            lgb_model=model,
        )
    elif model_name in ["lstm", "cnn1d"]:
        Model._log_v2(
            artifact_path="model",
            flavor=mlflow.tensorflow,
            registered_model_name=MODEL_NAME,
            model=model,
        )
    else:
        Model._log_v2(
            artifact_path="model",
            flavor=mlflow.sklearn,
            registered_model_name=MODEL_NAME,
            sk_model=model,
        )


def train_model(model_name: str) -> dict:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Features introuvables: {FEATURES_PATH}. "
            "As-tu lance l'etape 1.3 (feature engineering) ?"
        )

    df = pd.read_parquet(FEATURES_PATH)

    x_tab = df.drop(columns=["RUL", "unit_id", "cycle"])
    y_tab = df["RUL"].astype(float)

    x_train, x_val, y_train, y_val = train_test_split(
        x_tab,
        y_tab,
        test_size=0.2,
        random_state=RANDOM_SEED,
    )

    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("n_rows", len(df))
        mlflow.log_param("n_features", x_tab.shape[1])
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_seed", RANDOM_SEED)
        mlflow.log_param("cv_folds", CV_FOLDS if model_name not in ["lstm", "cnn1d"] else 0)

        start_time = time.time()
        cv_metrics = {}

        if model_name in ["lstm", "cnn1d"]:
            x_seq, y_seq = _build_sequences(df, seq_len=50)
            x_train_dl, x_val_dl, y_train_dl, y_val_dl = train_test_split(
                x_seq,
                y_seq,
                test_size=0.2,
                random_state=RANDOM_SEED,
            )

            mlflow.log_param("sequence_length", x_seq.shape[1])
            mlflow.log_param("n_sequences", x_seq.shape[0])

            model = get_model(model_name, n_features=x_seq.shape[2], seq_len=x_seq.shape[1])

            history = model.fit(
                x_train_dl,
                y_train_dl,
                validation_data=(x_val_dl, y_val_dl),
                epochs=20,
                batch_size=128,
                verbose=1,
                callbacks=get_dl_callbacks(patience=3, max_minutes=5),
            )

            y_pred = model.predict(x_val_dl).reshape(-1)
            y_true_eval = y_val_dl

            if hasattr(history, "history"):
                if "loss" in history.history:
                    mlflow.log_metric("train_loss_last", float(history.history["loss"][-1]))
                if "val_loss" in history.history:
                    mlflow.log_metric("val_loss_last", float(history.history["val_loss"][-1]))

            _log_model_with_legacy_fallback(model_name, model)
            latency_ms = _measure_latency_ms(model, x_val_dl[:1], n_runs=20)

        else:
            cv_metrics = _cross_validate_tabular_model(model_name, x_train, y_train)
            model = get_model(model_name)
            _fit_tabular_model(model_name, model, x_train, y_train, x_val, y_val)
            best_iter = getattr(model, "best_iteration", None)
            if best_iter is not None:
                mlflow.log_param("best_iteration", int(best_iter))

            y_pred = model.predict(x_val)
            y_true_eval = y_val.values

            _log_model_with_legacy_fallback(model_name, model)
            latency_ms = _measure_latency_ms(model, x_val.iloc[:1].to_numpy(), n_runs=100)

        train_time = time.time() - start_time

        metrics = compute_metrics(y_true_eval, np.asarray(y_pred))

        for k, v in metrics.items():
            mlflow.log_metric(k, float(v))
        for k, v in cv_metrics.items():
            mlflow.log_metric(k, float(v))

        mlflow.log_metric("train_time_s", float(train_time))
        mlflow.log_metric("inference_latency_ms", float(latency_ms))

        print(f"Resultats {model_name}: {metrics}")
        if cv_metrics:
            print(f"Cross-validation {model_name}: {cv_metrics}")
        print(f"train_time_s={train_time:.2f} | latency_ms={latency_ms:.3f}")

        out = dict(metrics)
        out.update(cv_metrics)
        out["train_time_s"] = float(train_time)
        out["inference_latency_ms"] = float(latency_ms)
        return out


def _expand_requested_models(raw_models: list[str]) -> list[str]:
    requested = []
    for item in raw_models:
        requested.extend([part.strip() for part in item.split(",") if part.strip()])
    if len(requested) == 1 and requested[0].lower() == "all":
        return list_models()
    return requested


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        nargs="+",
        required=True,
        help="Un ou plusieurs modeles (ex: xgboost lightgbm) ou 'all'.",
    )
    args = parser.parse_args()

    models_to_run = _expand_requested_models(args.model)
    available = set(list_models())
    invalid = [name for name in models_to_run if name not in available]
    if invalid:
        raise ValueError(
            f"Modele(s) inconnu(s): {', '.join(invalid)}. "
            f"Disponibles: {', '.join(sorted(available))}"
        )

    summary = {}
    for model_name in models_to_run:
        print(f"\n===== Training: {model_name} =====")
        summary[model_name] = train_model(model_name)

    if len(summary) > 1:
        print("\n===== Summary =====")
        for model_name, metrics in summary.items():
            print(
                f"{model_name}: "
                f"rmse={metrics.get('rmse'):.4f}, "
                f"mae={metrics.get('mae'):.4f}, "
                f"r2={metrics.get('r2'):.4f}, "
                f"smape={metrics.get('smape'):.4f}"
            )
