"""User-operated fictional scenarios; changes are scoped to one profile and week."""
import math
from datetime import datetime, timedelta, timezone
from typing import Literal
from pydantic import Field
from mindsync.contracts import Contract, VitalReading
from mindsync.storage.database import connect
from mindsync.storage.repository import insert_vital, utc_string


class SimulationRequest(Contract):
    heart_rate_bpm: float = Field(default=94, ge=20, le=250)
    spo2_percent: float = Field(default=98, ge=50, le=100)
    respiratory_rate_per_min: float = Field(default=16, ge=3, le=80)
    activity_level: float = Field(default=0.15, ge=0, le=1)
    historical_heart_rate_bpm: float = Field(default=76, ge=30, le=220)
    earlier_sleep_hours: float = Field(default=7.2, ge=0, le=24)
    recent_sleep_hours: float = Field(default=4.8, ge=0, le=24)
    data_quality: Literal['complete','missing_current','incomplete'] = 'complete'


def apply_scenario(path, profile_id, values, now=None):
    now = now or datetime.now(timezone.utc)
    start = now - timedelta(days=7)
    with connect(path) as conn:
        conn.execute('BEGIN IMMEDIATE')
        if not conn.execute('SELECT 1 FROM profiles WHERE id=?',(profile_id,)).fetchone():
            raise ValueError('Unknown synthetic profile')
        # Only the explicitly selected fictional profile/week is replaced.
        conn.execute('DELETE FROM vital_samples WHERE profile_id=? AND measured_at>=? AND measured_at<=?',(profile_id,utc_string(start),utc_string(now)))
        for offset in range(167,0,-1):
            if values.data_quality=='missing_current' and offset < 4:
                continue
            if values.data_quality=='incomplete' and offset%4==0:
                continue
            pulse = values.historical_heart_rate_bpm + 2 * math.sin(offset * 2 * math.pi / 24)
            insert_vital(conn, VitalReading(profile_id=profile_id,measured_at=now-timedelta(hours=offset),
                heart_rate_bpm=round(pulse,1),spo2_percent=98,respiratory_rate_per_min=15,activity_level=.15,simulated=True))
        if values.data_quality!='missing_current':
            insert_vital(conn,VitalReading(profile_id=profile_id,measured_at=now,
                heart_rate_bpm=values.heart_rate_bpm,spo2_percent=values.spo2_percent,
                respiratory_rate_per_min=values.respiratory_rate_per_min,
                activity_level=values.activity_level,simulated=True))
        for day in range(7,0,-1):
            hours=values.earlier_sleep_hours if day>3 else values.recent_sleep_hours
            if values.data_quality=='incomplete' and day in (2,5): hours=None
            conn.execute('INSERT INTO daily_sleep(profile_id,sleep_date,hours) VALUES (?,?,?) ON CONFLICT(profile_id,sleep_date) DO UPDATE SET hours=excluded.hours',
                         (profile_id,(now-timedelta(days=day)).date().isoformat(),hours))
    return {'saved':True,'simulated':True,'profile_id':profile_id,'snapshot_at':now.isoformat()}
