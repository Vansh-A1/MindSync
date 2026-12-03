from datetime import datetime,timezone
from unittest.mock import patch
from fastapi.testclient import TestClient
from mindsync.config import Settings
from mindsync.platform.api import create_app
from mindsync.contracts import AgentOutput
from mindsync.ai.agent import LAST_RUN_DIAGNOSTICS


def payload(**kw):
    return {'session_id':'test','profile_id':'student_a','message':'I feel tired and stressed','mode':'full_context','consent_to_use_vitals':True,**kw}


def test_adaptive_comparison_has_exactly_two_isolated_modes(tmp_path):
    calls=[]
    async def agent(req,provider):
        calls.append(req)
        LAST_RUN_DIAGNOSTICS.get().update({'generation_outcome':'contextual_answer','rag_fingerprint':'identical','rag_evidence_ids':['evidence']})
        return AgentOutput(reply='Fixture response')
    with TestClient(create_app(Settings(db_path=tmp_path/'demo.db',workflow='adaptive'),agent=agent)) as client:
        result=client.post('/compare',json=payload()).json()
        assert len(result['results'])==2
        assert [r['mode'] for r in result['results']]==['text_only','full_context']
        assert result['comparison_design']=='context_pair'
        assert result['identical_rag_evidence']
        assert calls[0].session_id!=calls[1].session_id
        assert client.post('/compare',json=payload(consent_to_use_vitals=False)).status_code==403


def test_simulator_updates_current_history_and_no_other_profile(tmp_path):
    with TestClient(create_app(Settings(db_path=tmp_path/'demo.db'))) as client:
        other=client.get('/profiles/student_b/vitals').json()
        r=client.post('/profiles/student_a/simulate',json={'heart_rate_bpm':94,'historical_heart_rate_bpm':76,'earlier_sleep_hours':7.2,'recent_sleep_hours':4.8})
        assert r.status_code==200 and r.json()['simulated']
        data=client.get('/profiles/student_a/vitals').json()
        assert data['current']['heart_rate_bpm']==94
        assert data['summary']['earlier_sleep_avg_hours']==7.2
        assert data['summary']['recent_sleep_avg_hours']==4.8
        assert data['summary']['missing_fraction']==0
        assert client.get('/profiles/student_b/vitals').json()==other
        assert client.post('/profiles/student_a/simulate',json={'heart_rate_bpm':999}).status_code==422
        assert client.post('/profiles/student_a/simulate',json={'simulated':False}).status_code==422
        assert client.post('/profiles/unknown/simulate',json={}).status_code==404
        client.post('/profiles/student_a/simulate',json={'data_quality':'missing_current'})
        data=client.get('/profiles/student_a/vitals').json()
        assert data['current'] is None and data['summary']['data_stale']


def test_general_comparison_does_not_capture_health_snapshot(tmp_path):
    async def agent(req,provider):
        return AgentOutput(reply='A ball is round.')
    with TestClient(create_app(Settings(db_path=tmp_path/'demo.db',workflow='adaptive'),agent=agent)) as client:
        with patch('mindsync.platform.context_service.SnapshotContextProvider.capture') as capture:
            result=client.post('/compare',json=payload(message='What is a ball?'))
            assert result.status_code==200
            assert len(result.json()['results'])==2
            capture.assert_not_called()
