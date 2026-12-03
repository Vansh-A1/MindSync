"""Explicit comparison design and optional subjective check-in inputs."""
import os
from pydantic import BaseModel, ConfigDict, Field
from mindsync.contracts import ChatRequest
from .tools import mode_value


class WellbeingCheckIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    stress_level: int | None = Field(default=None, ge=0, le=10)
    mood: int | None = Field(default=None, ge=1, le=5)
    energy: int | None = Field(default=None, ge=1, le=5)


class WellbeingRequest(ChatRequest):
    """Additive API input; frozen shared fields are inherited without changes."""
    self_report: WellbeingCheckIn | None = None


def comparison_design():
    value = os.getenv("AGENT_COMPARISON_DESIGN", "matched_evidence")
    if value not in {"matched_evidence", "query_baseline"}:
        raise ValueError("Invalid comparison design")
    return value


def query_only(request):
    return comparison_design() == "query_baseline" and mode_value(request) == "text_only"


def authorized_checkin(request):
    value = getattr(request, "self_report", None)
    if value is None or mode_value(request) == "text_only" or not request.consent_to_use_vitals:
        return None
    data = WellbeingCheckIn.model_validate(value).model_dump(exclude_none=True)
    return {"origin": "self_reported", **data} if data else None
