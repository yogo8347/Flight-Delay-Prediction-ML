"""Input contract. Everything here is knowable before the month starts."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

Rate = Field(None, ge=0, le=1, description="Share of arrivals 15+ min late in that earlier month (0-1)")
Minutes = Field(None, ge=0, le=2000, description="Average arrival delay minutes per arriving flight in that earlier month")


class MonthQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    carrier: str = Field(..., min_length=1, max_length=8, description="BTS carrier code, e.g. 'AA' (see GET /options)")
    airport: str = Field(..., min_length=1, max_length=8, description="BTS airport code, e.g. 'JFK' (see GET /options)")
    month: int = Field(..., ge=1, le=12)
    arr_flights: float = Field(..., gt=0, le=100_000, description="Expected number of arriving flights that month")
    lag_rate: Optional[float] = Rate
    lag_rate12: Optional[float] = Rate
    lag_delay: Optional[float] = Minutes
    lag_delay12: Optional[float] = Minutes


class Result(BaseModel):
    probability_delayed_month: float = Field(..., description="P(more than 10% of arrivals are 15+ min late)")
    expected_avg_delay_minutes: float = Field(..., description="Typical (median-loss) average delay per arriving flight")
    used_delay_history: bool = Field(..., description="False when no last-month history was supplied: accuracy is lower")
    known_route: bool = Field(..., description="False when this carrier never flew to this airport in the training data: the score is an extrapolation")
    model_version: str


class BatchRequest(BaseModel):
    queries: list[MonthQuery] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    results: list[Result]
