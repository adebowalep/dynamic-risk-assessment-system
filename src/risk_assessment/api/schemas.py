"""Request and response contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

MAX_INSTANCES = 1000


class Instance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    lastmonth_activity: float = Field(ge=0)
    lastyear_activity: float = Field(ge=0)
    number_of_employees: float = Field(ge=0)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instances: list[Instance] = Field(min_length=1, max_length=MAX_INSTANCES)


class Prediction(BaseModel):
    risk_score: float
    exited: int


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    threshold: float
    predictions: list[Prediction]
