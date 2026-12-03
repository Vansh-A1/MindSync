from __future__ import annotations

from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import BaseModel, ConfigDict, Field, AwareDatetime, field_validator, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


def clock_time(value):
    try:
        hour, minute = map(int, value.split(':'))
        if not 0 <= hour <= 23 or not 0 <= minute <= 59:
            raise ValueError()
    except (ValueError, AttributeError):
        raise ValueError('Use a valid 24-hour time, such as 22:00')
    return f'{hour:02}:{minute:02}'


class MentorPreferences(Model):
    monitoring_enabled: bool = False
    proactive_calls_enabled: bool = False
    daily_checkins_enabled: bool = False
    health_context_enabled: bool = False
    memory_enabled: bool = False
    automatic_memory_enabled: bool = False
    save_conversations: bool = False
    push_notifications_enabled: bool = False
    available: bool = True
    round_the_clock: bool = False
    timezone: str = 'Asia/Kolkata'
    quiet_start: str = '22:00'
    quiet_end: str = '08:00'
    checkin_times: list[str] = Field(default_factory=lambda: ['10:00', '17:00'], max_length=8)
    max_calls_per_day: int = Field(default=2, ge=1, le=8)
    cooldown_minutes: int = Field(default=90, ge=15, le=1440)
    stress_threshold: int = Field(default=65, ge=40, le=95)
    sustained_minutes: int = Field(default=10, ge=2, le=120)
    minimum_samples: int = Field(default=3, ge=3, le=20)
    language: str = Field(default='en-IN', pattern=r'^[a-z]{2,3}(?:-[A-Za-z]{2,8})?$')

    @field_validator('quiet_start', 'quiet_end')
    @classmethod
    def times(cls, value):
        return clock_time(value)

    @field_validator('checkin_times')
    @classmethod
    def daily_times(cls, values):
        return sorted(set(clock_time(v) for v in values))

    @field_validator('timezone')
    @classmethod
    def zone(cls, value):
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError('Unknown timezone')
        return value

    @model_validator(mode='after')
    def consents(self):
        if self.automatic_memory_enabled and not self.memory_enabled:
            raise ValueError('Enable personalization before automatic remembering')
        if self.save_conversations and not self.memory_enabled:
            raise ValueError('Enable memory before saving conversations')
        if self.proactive_calls_enabled and not (self.monitoring_enabled or self.daily_checkins_enabled):
            raise ValueError('Enable monitoring or daily check-ins before proactive calls')
        return self


class WellnessSignal(Model):
    measured_at: AwareDatetime | None = None
    hrv_rmssd_ms: float | None = Field(default=None, ge=1, le=250)
    resting_heart_rate_bpm: float | None = Field(default=None, ge=20, le=250)
    sleep_quality: float | None = Field(default=None, ge=0, le=10)
    mood: int | None = Field(default=None, ge=1, le=5)
    anxiety: float | None = Field(default=None, ge=0, le=10)
    simulated: Literal[True] = True


class MemoryInput(Model):
    text: str = Field(min_length=1, max_length=1500)
    kind: Literal['goal', 'preference', 'event', 'coping', 'note'] = 'note'
    health_related: bool = True
    follow_up_at: AwareDatetime | None = None

    @field_validator('text')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('Write something to remember')
        return value.strip()


class CallAction(Model):
    action: Literal['accept', 'decline', 'snooze', 'end']


class VoiceTurn(Model):
    message: str = Field(min_length=1, max_length=4000)

    @field_validator('message')
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError('A message is required')
        return value.strip()


class ChatTurn(VoiceTurn):
    conversation_id: str | None = Field(default=None,pattern=r'^[a-f0-9]{32}$')
