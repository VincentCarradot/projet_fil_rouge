"""Schemas Pydantic pour l'API de prediction."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

class SensorInput(BaseModel):
    """Donnees capteurs en entree."""
    model_config = ConfigDict(strict=True, extra="forbid")

    unit_id: Annotated[int, Field(gt=0, strict=True)]
    cycle: Annotated[int, Field(gt=0, strict=True)]
    setting_1: Annotated[float, Field(strict=True)]
    setting_2: Annotated[float, Field(strict=True)]
    setting_3: Annotated[float, Field(strict=True)]
    sensor_2: Annotated[float, Field(strict=True)]
    sensor_3: Annotated[float, Field(strict=True)]
    sensor_4: Annotated[float, Field(strict=True)]
    sensor_7: Annotated[float, Field(strict=True)]
    sensor_8: Annotated[float, Field(strict=True)]
    sensor_9: Annotated[float, Field(strict=True)]
    sensor_11: Annotated[float, Field(strict=True)]
    sensor_12: Annotated[float, Field(strict=True)]
    sensor_13: Annotated[float, Field(strict=True)]
    sensor_14: Annotated[float, Field(strict=True)]
    sensor_15: Annotated[float, Field(strict=True)]
    sensor_17: Annotated[float, Field(strict=True)]
    sensor_20: Annotated[float, Field(strict=True)]
    sensor_21: Annotated[float, Field(strict=True)]

class PredictionResponse(BaseModel):
    """Prediction retournee par l'API."""
    model_config = ConfigDict(strict=True, extra="forbid")

    unit_id: int
    predicted_rul: float
    model_version: str | None = None

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None
