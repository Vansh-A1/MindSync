"""Fictional deterministic values. Uses shared models when available, dict fixtures otherwise.

These dictionaries are test data, not redefinitions of Developer 1's contracts.
No module named mindsync.contracts is created or injected.
"""

from __future__ import annotations
from datetime import datetime, timezone, timedelta
from copy import deepcopy
import importlib

FIXED_NOW = datetime(2026, 11, 16, 12, 0, tzinfo=timezone.utc)


class FakeContextProvider:
    def __init__(self, *, now=FIXED_NOW):
        self.now = now
        self.calls = []
        self.overrides = {}
        self.error = None

    def _return(self, model_name, data):
        if data is None:
            return None
        try:
            contracts = importlib.import_module("mindsync.contracts")
        except ModuleNotFoundError as exc:
            if exc.name != "mindsync.contracts":
                raise
            return deepcopy(data)
        return getattr(contracts, model_name).model_validate(data)

    def get_current_vitals(self, profile_id):
        self.calls.append(("get_current_vitals", profile_id))
        if self.error:
            raise self.error
        if ("current", profile_id) in self.overrides:
            return self.overrides[("current", profile_id)]
        if profile_id not in {"student_a", "student_b", "student_c"}:
            return None
        data = {
            "profile_id": profile_id,
            "measured_at": self.now - timedelta(minutes=1),
            "heart_rate_bpm": 94
            if profile_id == "student_a"
            else 126
            if profile_id == "student_b"
            else None,
            "spo2_percent": 98,
            "respiratory_rate_per_min": 18 if profile_id == "student_a" else 23,
            "activity_level": 0.1 if profile_id != "student_b" else 0.8,
            "simulated": True,
        }
        if profile_id == "student_c":
            data.update(
                measured_at=self.now - timedelta(days=2),
                respiratory_rate_per_min=None,
                activity_level=None,
            )
        return self._return("VitalReading", data)

    def get_history_summary(self, profile_id, days=7):
        self.calls.append(("get_history_summary", profile_id, days))
        if self.error:
            raise self.error
        if ("history", profile_id) in self.overrides:
            return self.overrides[("history", profile_id)]
        if profile_id not in {"student_a", "student_b", "student_c"}:
            return None
        data = {
            "profile_id": profile_id,
            "window_days": days,
            "sample_count": 84,
            "mean_heart_rate_bpm": 76,
            "earlier_sleep_avg_hours": 7.2,
            "recent_sleep_avg_hours": 4.8 if profile_id == "student_a" else 7.3,
            "missing_fraction": 0.0,
            "data_stale": False,
            "simulated": True,
        }
        if profile_id == "student_c":
            data.update(
                sample_count=2,
                mean_heart_rate_bpm=None,
                earlier_sleep_avg_hours=None,
                recent_sleep_avg_hours=None,
                missing_fraction=0.9,
                data_stale=True,
            )
        return self._return("HistorySummary", data)
