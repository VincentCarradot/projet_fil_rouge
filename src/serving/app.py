"""API FastAPI pour prediction RUL."""
from contextlib import asynccontextmanager
import logging
import os
import time
from pathlib import Path

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from src.monitoring.drift_detector import detect_data_drift
from src.serving.schemas import HealthResponse, PredictionResponse, SensorInput


logger = logging.getLogger(__name__)

PREDICT_FEATURE_COLUMNS = [
    "setting_1",
    "setting_2",
    "setting_3",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]

PREDICTION_COUNT = Counter("prediction_count", "Nombre total de predictions")
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Latence des predictions")
PREDICTION_ERRORS = Counter("prediction_errors", "Nombre d erreurs")
DRIFT_RUN_COUNT = Counter("drift_run_count", "Nombre de runs de detection de drift")
DRIFT_RUN_ERRORS = Counter("drift_run_errors", "Nombre d erreurs drift detector")
DRIFT_LAST_RUN_TS = Gauge("drift_last_run_timestamp_seconds", "Timestamp UNIX du dernier run drift")
DRIFT_GLOBAL_FLAG = Gauge("drift_global_flag", "1 si drift detecte globalement, sinon 0")
DRIFT_DRIFTED_FEATURES = Gauge("drift_drifted_features_count", "Nombre de features en drift (KS)")
DRIFT_FEATURE_KS = Gauge("drift_feature_ks_statistic", "KS statistic par feature", ["feature"])
DRIFT_FEATURE_PVALUE = Gauge("drift_feature_p_value", "KS p-value par feature", ["feature"])
DRIFT_FEATURE_PSI = Gauge("drift_feature_psi", "PSI par feature", ["feature"])
DRIFT_FEATURE_FLAG = Gauge("drift_feature_flag", "1 si feature en drift KS, sinon 0", ["feature"])

model = None
model_version = None


class DriftRunRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    reference_path: str = Field(default="data/features/train_FD001_featured.parquet")
    current_path: str = Field(default="data/features/current_FD001_featured.parquet")
    threshold: float = Field(default=0.05, gt=0.0, lt=1.0)


def _build_model_uri() -> str:
    model_uri = os.getenv("MODEL_URI")
    if model_uri:
        return model_uri

    model_name = os.getenv("MODEL_NAME", "rul_fd001_model")
    model_stage = os.getenv("MODEL_STAGE", "Production")
    return f"models:/{model_name}/{model_stage}"


def _latest_model_version_uri(model_name: str) -> str | None:
    try:
        client = mlflow.tracking.MlflowClient()
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            return None
        latest = max(versions, key=lambda mv: int(mv.version))
        return f"models:/{model_name}/{latest.version}"
    except Exception as exc:
        logger.warning("Impossible de recuperer la derniere version pour %s: %s", model_name, exc)
        return None


def _resolve_model_version(uri: str) -> str | None:
    if not uri.startswith("models:/"):
        return None

    path = uri.replace("models:/", "", 1)
    parts = path.split("/", maxsplit=1)
    if len(parts) != 2:
        return None

    model_name, selector = parts[0], parts[1]
    if selector.isdigit():
        return selector

    try:
        client = mlflow.tracking.MlflowClient()
        latest = client.get_latest_versions(model_name, stages=[selector])
        if latest:
            return str(latest[0].version)
    except Exception as exc:
        logger.warning("Impossible de recuperer la version du modele: %s", exc)

    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modele MLflow au demarrage."""
    global model, model_version

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)
    uri = _build_model_uri()

    candidate_uris = [uri]
    model_name = os.getenv("MODEL_NAME", "rul_fd001_model")
    latest_uri = _latest_model_version_uri(model_name)
    if latest_uri and latest_uri not in candidate_uris:
        candidate_uris.append(latest_uri)

    model = None
    model_version = None
    for candidate in candidate_uris:
        try:
            model = mlflow.pyfunc.load_model(candidate)
            model_version = _resolve_model_version(candidate)
            logger.info("Modele charge depuis %s (version=%s)", candidate, model_version)
            break
        except Exception as exc:
            logger.exception("Echec de chargement du modele MLflow (%s): %s", candidate, exc)

    yield


app = FastAPI(title="Turbofan RUL Prediction API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"detail": exc.errors()})


@app.post("/predict", response_model=PredictionResponse)
async def predict(payload: SensorInput):
    """Reçoit les capteurs et retourne la RUL predite."""
    if model is None:
        PREDICTION_ERRORS.inc()
        raise HTTPException(status_code=503, detail="Model unavailable")

    try:
        with PREDICTION_LATENCY.time():
            x = pd.DataFrame(
                [{col: getattr(payload, col) for col in PREDICT_FEATURE_COLUMNS}],
                columns=PREDICT_FEATURE_COLUMNS,
            )
            y_pred = model.predict(x)
            predicted_rul = float(y_pred[0])
        PREDICTION_COUNT.inc()
        return PredictionResponse(
            unit_id=payload.unit_id,
            predicted_rul=predicted_rul,
            model_version=model_version,
        )
    except HTTPException:
        raise
    except Exception as exc:
        PREDICTION_ERRORS.inc()
        logger.exception("Erreur inference: %s", exc)
        raise HTTPException(status_code=503, detail="Prediction service unavailable")


@app.get("/health", response_model=HealthResponse)
async def health():
    """Liveness probe."""
    return HealthResponse(
        status="ok" if model is not None else "degraded",
        model_loaded=model is not None,
        model_version=model_version,
    )


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest(), media_type="text/plain")


@app.get("/model/version")
async def get_model_version():
    """Retourne la version du modele actif."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model unavailable")
    return {"model_version": model_version}


@app.post("/monitoring/drift/run")
async def run_drift_detection(payload: DriftRunRequest):
    """
    Lance la detection de drift (KS + PSI) et expose les resultats via /metrics.
    """
    try:
        reference_path = Path(payload.reference_path)
        current_path = Path(payload.current_path)
        if not reference_path.exists():
            raise HTTPException(status_code=400, detail=f"Reference file not found: {reference_path}")
        if not current_path.exists():
            raise HTTPException(status_code=400, detail=f"Current file not found: {current_path}")

        ref_df = pd.read_parquet(reference_path)
        cur_df = pd.read_parquet(current_path)

        drift = detect_data_drift(ref_df, cur_df, threshold=payload.threshold)
        DRIFT_RUN_COUNT.inc()
        DRIFT_LAST_RUN_TS.set(time.time())
        DRIFT_GLOBAL_FLAG.set(1.0 if drift["is_drift"] else 0.0)
        DRIFT_DRIFTED_FEATURES.set(float(drift["drifted_features"]))

        for feature, info in drift["features"].items():
            ks = info.get("ks_statistic")
            p_value = info.get("p_value")
            psi = info.get("psi")
            DRIFT_FEATURE_KS.labels(feature=feature).set(0.0 if pd.isna(ks) else float(ks))
            DRIFT_FEATURE_PVALUE.labels(feature=feature).set(1.0 if pd.isna(p_value) else float(p_value))
            DRIFT_FEATURE_PSI.labels(feature=feature).set(0.0 if pd.isna(psi) else float(psi))
            DRIFT_FEATURE_FLAG.labels(feature=feature).set(1.0 if info.get("is_drift") else 0.0)

        return drift
    except HTTPException:
        DRIFT_RUN_ERRORS.inc()
        raise
    except Exception as exc:
        DRIFT_RUN_ERRORS.inc()
        logger.exception("Erreur run drift detector: %s", exc)
        raise HTTPException(status_code=503, detail="Drift detector unavailable")
