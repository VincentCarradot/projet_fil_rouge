"""Benchmark complet des modeles du projet."""
from datetime import datetime
from time import perf_counter

import pandas as pd

# Import side effect: enregistre "lstm" et "cnn1d" dans MODELS_REGISTRY.
import src.models.deep_learning  # noqa: F401
from src.config import FEATURE_DIR
from src.training.train import train_model

BENCHMARK_MODELS = ["random_forest", "xgboost", "lightgbm", "lstm", "cnn1d"]


def run_benchmark():
    """Lance les modeles, collecte les metriques et sauve un CSV comparatif."""
    rows = []

    for model_name in BENCHMARK_MODELS:
        print(f"\n===== Benchmark: {model_name} =====")
        started_at = datetime.utcnow().isoformat()
        t0 = perf_counter()
        row = {
            "model": model_name,
            "status": "success",
            "started_at_utc": started_at,
            "duration_s": None,
            "mae": None,
            "rmse": None,
            "r2": None,
            "smape": None,
            "cv_mae_mean": None,
            "cv_mae_std": None,
            "cv_rmse_mean": None,
            "cv_rmse_std": None,
            "cv_r2_mean": None,
            "cv_r2_std": None,
            "cv_smape_mean": None,
            "cv_smape_std": None,
            "train_time_s": None,
            "inference_latency_ms": None,
            "error": "",
        }

        try:
            metrics = train_model(model_name)
            row["mae"] = metrics.get("mae")
            row["rmse"] = metrics.get("rmse")
            row["r2"] = metrics.get("r2")
            row["smape"] = metrics.get("smape")
            row["cv_mae_mean"] = metrics.get("cv_mae_mean")
            row["cv_mae_std"] = metrics.get("cv_mae_std")
            row["cv_rmse_mean"] = metrics.get("cv_rmse_mean")
            row["cv_rmse_std"] = metrics.get("cv_rmse_std")
            row["cv_r2_mean"] = metrics.get("cv_r2_mean")
            row["cv_r2_std"] = metrics.get("cv_r2_std")
            row["cv_smape_mean"] = metrics.get("cv_smape_mean")
            row["cv_smape_std"] = metrics.get("cv_smape_std")
            row["train_time_s"] = metrics.get("train_time_s")
            row["inference_latency_ms"] = metrics.get("inference_latency_ms")
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
            print(f"FAILED {model_name}: {exc}")
        finally:
            row["duration_s"] = round(perf_counter() - t0, 3)
            rows.append(row)

    df = pd.DataFrame(rows)

    success_mask = df["status"] == "success"
    if success_mask.any():
        df.loc[success_mask, "rank_rmse"] = (
            df.loc[success_mask, "rmse"].rank(method="min", ascending=True)
        )
    else:
        df["rank_rmse"] = None

    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FEATURE_DIR / "benchmark_results.csv"
    df.to_csv(output_path, index=False)

    print(f"\nCSV comparatif genere: {output_path}")
    print(df)
    return df


if __name__ == "__main__":
    run_benchmark()
