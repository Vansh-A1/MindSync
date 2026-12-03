"""Transparent, unvalidated wellness proxy. Never a diagnosis or triage score.

Missing inputs stay missing. HRV needs its own measured historical baseline.
Activity suppresses physiological contributions, not a person's reported feelings.
"""
from __future__ import annotations
from datetime import timedelta
from statistics import median

CATEGORIES = [(20, 'Relaxed'), (40, 'Low stress'), (60, 'Moderate stress'), (80, 'High stress'), (100, 'Very high stress')]
VERSION = 'wellness-proxy-v1'


def clipped(value):
    return min(1.0, max(0.0, value))


def personalized_baseline(rows, current_time):
    # One median per hour prevents a fast simulator from manufacturing confidence.
    bins = {}
    for r in rows:
        if r.measured_at > current_time - timedelta(minutes=30):
            continue
        if r.activity_level is None or r.activity_level > .25:
            continue
        slot = r.measured_at.replace(minute=0, second=0, microsecond=0)
        bins.setdefault(slot, []).append(r)
    hourly_hr = [median([r.heart_rate_bpm for r in group if r.heart_rate_bpm is not None])
                 for group in bins.values() if any(r.heart_rate_bpm is not None for r in group)]
    hourly_rr = [median([r.respiratory_rate_per_min for r in group if r.respiratory_rate_per_min is not None])
                 for group in bins.values() if any(r.respiratory_rate_per_min is not None for r in group)]
    span = (max(bins) - min(bins)).total_seconds() / 86400 if bins else 0
    hr = median(hourly_hr) if hourly_hr else None
    return {'heart_rate_bpm': hr, 'respiratory_rate_per_min': median(hourly_rr) if hourly_rr else None,
            'heart_rate_mad': median(abs(v-hr) for v in hourly_hr) if hr is not None else None,
            'hourly_samples': len(hourly_hr), 'span_days': round(span, 2),
            'established': len(hourly_hr) >= 12 and span >= 2,
            'meaning': 'low-activity historical median, not a confirmed resting heart rate'}


def estimate_stress(current, rows, summary, signal=None, signal_history=(), now=None):
    now = now or (current.measured_at if current else None)
    result = {'score': None, 'category': 'Unavailable', 'confidence': 0.0, 'confidence_label': 'Insufficient data',
              'algorithm': VERSION, 'validated': False, 'simulated': True, 'components': [], 'limitations': [],
              'baseline': {}, 'activity_suppressed': False, 'medical_review': False}
    if not current or not now or now - current.measured_at > timedelta(minutes=10):
        result['limitations'].append('No fresh reading within ten minutes. Missing data is not a relaxed result.')
        return result
    baseline = personalized_baseline(rows, current.measured_at)
    result['baseline'] = baseline
    result['measured_at'] = current.measured_at.isoformat()
    active = current.activity_level is None or current.activity_level >= .45
    result['activity_suppressed'] = active
    if active:
        result['limitations'].append('Activity is high or unknown. Pulse and breathing are excluded from this estimate.')
    if not baseline['established']:
        result['limitations'].append('Personal baseline is provisional: at least twelve hourly observations over two days are needed.')
    components = []

    def add(name, value, weight, observation):
        components.append({'name': name, 'contribution': round(clipped(value), 3), 'weight': weight, 'observation': observation})

    if not active and baseline['established']:
        if current.heart_rate_bpm is not None and baseline['heart_rate_bpm'] is not None:
            delta = current.heart_rate_bpm - baseline['heart_rate_bpm']
            add('pulse_change', delta/max(12.0, 4.4478*(baseline['heart_rate_mad'] or 0)), 30,
                f'Current pulse differs from low-activity historical median by {delta:+.1f} bpm; the cause is unknown.')
        if current.respiratory_rate_per_min is not None and baseline['respiratory_rate_per_min'] is not None:
            delta = current.respiratory_rate_per_min-baseline['respiratory_rate_per_min']
            add('breathing_change', delta/5, 15, f'Breathing differs from the historical median by {delta:+.1f} per minute.')
    earlier, recent = summary.earlier_sleep_avg_hours, summary.recent_sleep_avg_hours
    if earlier is not None and recent is not None and not summary.data_stale:
        add('sleep_change', (earlier-recent)/max(1.5, earlier*.3), 25,
            f'Earlier sleep average {earlier:.1f} hours, recent average {recent:.1f} hours.')
    signal = signal or {}
    if signal.get('measured_at'):
        from datetime import datetime
        if now-datetime.fromisoformat(signal['measured_at']) > timedelta(hours=24):
            signal = {}
    for field, weight, formula in [('sleep_quality',10,lambda v:(10-v)/10), ('mood',10,lambda v:(5-v)/4), ('anxiety',10,lambda v:v/10)]:
        if signal.get(field) is not None:
            add(field, formula(signal[field]), weight, 'User-provided fictional check-in, not inferred from sensors.')
    hrv = [s['hrv_rmssd_ms'] for s in signal_history if s.get('hrv_rmssd_ms') is not None and s.get('measured_at') != signal.get('measured_at')]
    if signal.get('hrv_rmssd_ms') is not None and len(hrv) >= 5 and not active:
        hrv_base = median(hrv)
        add('hrv_change', (hrv_base-signal['hrv_rmssd_ms'])/max(5,hrv_base*.35), 10, 'HRV compared only to this profile’s recorded HRV history.')
    elif signal.get('hrv_rmssd_ms') is not None:
        result['limitations'].append('HRV is recorded but needs at least five earlier measurements for comparison.')
    if signal.get('resting_heart_rate_bpm') is not None and baseline['established'] and not active:
        add('resting_pulse_change', (signal['resting_heart_rate_bpm']-baseline['heart_rate_bpm'])/15, 10,
            'Provided resting pulse compared to the low-activity historical median, with uncertain comparability.')
    result['components'] = components
    if len(components) < 2:
        result['limitations'].append('At least two usable indicators are required. The system will not invent a score.')
        return result
    available = sum(c['weight'] for c in components)
    score = round(100*sum(c['weight']*c['contribution'] for c in components)/available)
    confidence = min(.85, available/100) * (1 if baseline['established'] else .6)
    if summary.missing_fraction > .3:
        confidence *= .75
        result['limitations'].append('Historical records contain gaps.')
    result.update(score=score, category=next(label for ceiling,label in CATEGORIES if score<=ceiling),
                  confidence=round(confidence,2), confidence_label='Moderate coverage' if confidence>=.5 else 'Limited coverage')
    result['limitations'].append('Illustrative wellness categories and coverage indicators are not clinically validated or probabilities.')
    return result
