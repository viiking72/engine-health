"""Request bodies. The sensor fields are built from config.SENSORS, so the list lives in one place."""

from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

import config

MAX_READINGS = 2000

Split = Literal["test", "val", "train"]
Mode = Literal["stuck", "noise", "dead"]
Sensor = Enum("Sensor", {s: s for s in config.SENSORS}, type=str)


class SimulateRequest(BaseModel):
    """Break one sensor in the window that ends at `cycle` (default: the engine's last cycle)."""

    model_config = ConfigDict(extra="forbid")

    sensor: Sensor
    mode: Mode
    cycle: Optional[int] = Field(default=None, ge=1)


# One raw reading: the cycle number and the 14 sensors the model uses, in their raw units
Reading = create_model(
    "Reading",
    __config__=ConfigDict(extra="ignore", allow_inf_nan=False),
    cycle=(int, Field(ge=1)),
    **{s: (float, ...) for s in config.SENSORS},
)


class PredictRequest(BaseModel):
    """Raw readings of one engine. The model reads the last 30 cycles up to `cycle`."""

    model_config = ConfigDict(extra="forbid")

    readings: List[Reading] = Field(min_length=1, max_length=MAX_READINGS)
    engine_id: int = 0
    cycle: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def cycles_are_unique(self):
        cycles = [r.cycle for r in self.readings]
        if len(set(cycles)) != len(cycles):
            raise ValueError("readings repeat a cycle number")
        return self
