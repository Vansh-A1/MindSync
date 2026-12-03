from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
import sqlite3
import pytest
from fastapi.testclient import TestClient
from cryptography.fernet import Fernet

from mindsync.contracts import AgentOutput, VitalReading
from mindsync.config import Settings
from mindsync.platform.api import create_app
from mindsync.platform.context_service import SQLiteContextProvider
from mindsync.storage.migrations import migrate
from mindsync.storage.repository import Repository
from mindsync.simulator.seed import seed
from mindsync.simulator.scenario import apply_scenario, SimulationRequest
from mindsync.mentor.models import MentorPreferences, WellnessSignal
from mindsync.mentor.store import MentorStore, MentorStorageError
from mindsync.mentor.service import MentorService, quiet_now
from mindsync.mentor.stress import estimate_stress
from mindsync.mentor.context import MENTOR_CONTEXT


@pytest.fixture
def system(tmp_path):
    db=tmp_path/'health.db'
    migrate(db);seed(db)
    clock=[datetime(2026,11,24,8,0,tzinfo=timezone.utc)]
    apply_scenario(db,'student_a',SimulationRequest(),now=clock[0])
    repo=Repository(db)
    context=SQLiteContextProvider(repo,120,clock=lambda:clock[0])
    observed=[]
    async def respond(request,provider):
        observed.append({'request':request,'memory':MENTOR_CONTEXT.get()})
        if request.consent_to_use_vitals:
            assert provider.get_current_vitals(request.profile_id).profile_id==request.profile_id
        else:
            with pytest.raises(PermissionError):provider.get_current_vitals(request.profile_id)
        return AgentOutput(reply='[Explicit test fixture] What would you like to talk about?')
    store=MentorStore(tmp_path/'mentor.db')
    service=MentorService(store,repo,context,respond,clock=lambda:clock[0])
    return service,repo,context,clock,observed


def prefs(service,**kw):
    value=MentorPreferences(**kw)
    service.save_preferences('student_a',value)
    return value


def sample(repo,clock,minutes=5,**kw):
    clock[0]+=timedelta(minutes=minutes)
    return repo.save_vital(VitalReading(profile_id='student_a',measured_at=clock[0],heart_rate_bpm=94,
       spo2_percent=98,respiratory_rate_per_min=16,activity_level=.15,**kw))


def test_stress_is_transparent_personalized_not_a_diagnosis(system):
    service,repo,context,clock,_=system
    current=repo.latest('student_a',clock[0])
    rows=repo.samples('student_a',clock[0]-timedelta(days=7),clock[0])
    result=estimate_stress(current,rows,context.get_history_summary('student_a'),now=clock[0])
    assert result['score']>60 and result['baseline']['established']
    assert result['baseline']['heart_rate_bpm']==pytest.approx(76,abs=1)
    assert 0<result['confidence']<1 and result['validated'] is False
    assert {c['name'] for c in result['components']}=={'pulse_change','breathing_change','sleep_change'}
    assert any('not clinically validated' in x for x in result['limitations'])


def test_missing_and_exercise_readings_do_not_become_stress_or_relaxation(system):
    _,repo,context,clock,_=system
    rows=repo.samples('student_a',clock[0]-timedelta(days=7),clock[0])
    summary=context.get_history_summary('student_a')
    result=estimate_stress(None,rows,summary,now=clock[0])
    assert result['score'] is None and result['category']=='Unavailable'
    current=repo.latest('student_a',clock[0]).model_copy(update={'heart_rate_bpm':140,'activity_level':.8})
    result=estimate_stress(current,rows,summary,now=clock[0])
    assert result['activity_suppressed'] and result['score'] is None
    assert not {'pulse_change','breathing_change'}&{c['name'] for c in result['components']}


def test_monitoring_off_never_inspects_health(system):
    service,repo,_,clock,_=system
    with patch.object(repo,'latest',side_effect=AssertionError('Forbidden health access')):
        service.process_profile('student_a',clock[0])
    assert not service.store.list('student_a','stress')


def test_sustained_means_distinct_measurements_not_polls_or_checkin_edits(system):
    service,repo,_,clock,_=system
    prefs(service,monitoring_enabled=True,proactive_calls_enabled=True)
    for _ in range(6):service.process_profile('student_a',clock[0])
    assert len(service.store.list('student_a','stress'))==1
    assert not service.store.list('student_a','call')
    for _ in range(2):
        sample(repo,clock);service.process_profile('student_a',clock[0])
    calls=service.store.list('student_a','call')
    assert len(calls)==1 and calls[0]['kind']=='stress' and calls[0]['status']=='ringing'
    for _ in range(3):service.process_profile('student_a',clock[0])
    assert len(service.store.list('student_a','call'))==1


def test_long_gaps_do_not_count_as_sustained(system):
    service,repo,_,clock,_=system
    prefs(service,monitoring_enabled=True,proactive_calls_enabled=True)
    for _ in range(3):
        service.process_profile('student_a',clock[0]);sample(repo,clock,minutes=6)
    assert not service.store.list('student_a','call')


def test_quiet_hours_and_round_clock_are_explicit(system):
    p=MentorPreferences()
    night=datetime(2026,11,24,20,0,tzinfo=timezone.utc)
    assert quiet_now(p,night)
    assert not quiet_now(p.model_copy(update={'round_the_clock':True}),night)
    assert quiet_now(p.model_copy(update={'quiet_start':'08:00','quiet_end':'08:00'}),night)


def test_daily_call_runs_without_reading_vitals_and_is_deduplicated(system):
    service,repo,_,clock,_=system
    prefs(service,daily_checkins_enabled=True,proactive_calls_enabled=True,checkin_times=['13:30'])
    with patch.object(repo,'latest',side_effect=AssertionError('No health permission')):
        service.process_profile('student_a',clock[0])
    call=service.store.list('student_a','call')[0]
    assert call['kind']=='daily'
    service.call_action('student_a',call['id'],'decline')
    service.process_profile('student_a',clock[0])
    assert len(service.store.list('student_a','call'))==1


def test_call_lifecycle_snooze_expiry_and_disable(system):
    service,_,_,clock,_=system
    prefs(service,monitoring_enabled=True,proactive_calls_enabled=True)
    call_id=service.create_call('student_a','stress',clock[0])
    service.call_action('student_a',call_id,'snooze')
    assert service.store.get('student_a','call',call_id)['status']=='snoozed'
    clock[0]+=timedelta(minutes=15);service.process_profile('student_a',clock[0])
    assert service.store.get('student_a','call',call_id)['status']=='ringing'
    service.call_action('student_a',call_id,'accept')
    assert service.store.get('student_a','call',call_id)['status']=='active'
    service.call_action('student_a',call_id,'end')
    manual=service.create_call('student_a','manual',clock[0]);clock[0]+=timedelta(seconds=61)
    service.process_profile('student_a',clock[0])
    assert service.store.get('student_a','call',manual)['status']=='missed'


def test_serious_reading_does_not_trigger_a_wellness_call(system):
    service,repo,_,clock,_=system
    prefs(service,monitoring_enabled=True,proactive_calls_enabled=True)
    clock[0]+=timedelta(seconds=1)
    repo.save_vital(VitalReading(profile_id='student_a',measured_at=clock[0],heart_rate_bpm=80,spo2_percent=89,respiratory_rate_per_min=16,activity_level=.1))
    service.process_profile('student_a',clock[0])
    assert service.store.list('student_a','stress')[0]['medical_review']
    assert service.store.list('student_a','stress')[0]['score'] is None
    assert service.store.list('student_a','notice') and not service.store.list('student_a','call')


def test_encrypted_storage_binds_records_and_preserves_bad_key_failure(tmp_path):
    store=MentorStore(tmp_path/'private.db')
    record=store.put('memory','a',{'text':'private upcoming examination'},datetime.now(timezone.utc))
    assert b'private upcoming examination' not in store.path.read_bytes()
    assert store.path.stat().st_mode&0o777==0o600
    with pytest.raises(MentorStorageError):MentorStore(store.path,key=Fernet.generate_key())
    with store.connect() as db:db.execute("UPDATE mentor_records SET profile_id='b' WHERE id=?",(record,))
    with pytest.raises(MentorStorageError):store.get('b','memory',record)


@pytest.mark.asyncio
async def test_voice_turn_uses_real_callback_and_enforces_context_memory_isolation(system):
    service,_,_,clock,observed=system
    prefs(service,memory_enabled=True)
    service.store.put('memory','student_a',{'kind':'goal','text':'Finish an essay','health_related':False},clock[0])
    service.store.put('memory','student_a',{'kind':'note','text':'health private detail','health_related':True},clock[0])
    service.store.put('memory','student_b',{'kind':'note','text':'other profile secret','health_related':False},clock[0])
    call=service.create_call('student_a','manual',clock[0]);service.call_action('student_a',call,'accept')
    result=await service.turn('student_a',call,'How can I plan my day?')
    assert '[Explicit test fixture]' in result['reply'] and result['audio_recorded'] is False
    packet=observed[0]['memory']['saved_memories']
    assert [x['text'] for x in packet]==['Finish an essay']
    assert observed[0]['request'].mode.value=='text_only' and MENTOR_CONTEXT.get() is None
    assert not service.store.get('student_a','call',call).get('turns')
    with pytest.raises(ValueError):await service.turn('student_b',call,'Hello')


@pytest.mark.asyncio
async def test_provider_failure_is_explicit_and_call_requires_acceptance(system):
    service,_,_,clock,_=system
    async def broken(*args):raise RuntimeError('private provider details')
    service.respond=broken
    call=service.create_call('student_a','manual',clock[0])
    with pytest.raises(ValueError):await service.turn('student_a',call,'Hello')
    service.call_action('student_a',call,'accept')
    result=await service.turn('student_a',call,'Hello')
    assert result['outcome']=='provider_failure' and 'private provider' not in result['reply']


@pytest.mark.asyncio
async def test_persistent_memory_requires_permission_and_survives_restart(system):
    service,repo,context,clock,_=system
    prefs(service,memory_enabled=True,save_conversations=True,health_context_enabled=True)
    call=service.create_call('student_a','manual',clock[0]);service.call_action('student_a',call,'accept')
    await service.turn('student_a',call,'My exam is tomorrow')
    assert service.store.get('student_a','call',call)['turns'][0]['user']=='My exam is tomorrow'
    restored=MentorService(MentorStore(service.store.path),repo,context,service.respond,clock=lambda:clock[0])
    assert restored.preferences('student_a').memory_enabled
    assert any(n['text']=='My exam is tomorrow' for n in restored.memory_packet('student_a',restored.preferences('student_a')))
    prefs(restored,memory_enabled=False)
    assert restored.memory_packet('student_a',restored.preferences('student_a'))==[]


def test_followup_is_user_scheduled_and_respects_call_permission(system):
    service,_,_,clock,_=system
    prefs(service,memory_enabled=True,daily_checkins_enabled=True)
    service.store.put('memory','student_a',{'kind':'event','text':'Exam finished','health_related':True,'follow_up_at':clock[0].isoformat()},clock[0])
    service.process_profile('student_a',clock[0]);assert not service.store.list('student_a','call')
    prefs(service,memory_enabled=True,daily_checkins_enabled=True,proactive_calls_enabled=True)
    service.process_profile('student_a',clock[0])
    assert service.store.list('student_a','call')[0]['kind']=='follow_up'


def pair(client,profile='student_a'):
    portal=client.get('/api/mentor/portal',params={'profile_id':profile},headers={'X-MindSync-Local-Client':'streamlit'})
    assert portal.status_code==200
    result=client.post('/api/mentor/connect',json={'ticket':portal.json()['ticket']})
    assert result.status_code==200
    return {'X-MindSync-CSRF':result.json()['csrf']}


def test_mentor_http_auth_csrf_permissions_and_connected_end_to_end(tmp_path):
    calls=[]
    async def agent(req,provider):
        calls.append(req)
        return AgentOutput(reply='[Explicit API fixture] Tell me how your day is going.')
    with TestClient(create_app(Settings(db_path=tmp_path/'app.db',workflow='adaptive'),agent=agent)) as client:
        assert client.get('/api/mentor/state').status_code==401
        assert client.get('/api/mentor/portal?profile_id=student_a').status_code==403
        headers=pair(client)
        assert client.put('/api/mentor/preferences',json=MentorPreferences().model_dump()).status_code==403
        assert client.put('/api/mentor/preferences',json=MentorPreferences().model_dump(),headers={**headers,'Origin':'https://untrusted.example'}).status_code==403
        assert client.post('/api/mentor/memory',json={'text':'Remember me'},headers=headers).status_code==403
        p=MentorPreferences(monitoring_enabled=True,memory_enabled=True,health_context_enabled=True)
        assert client.put('/api/mentor/preferences',json=p.model_dump(),headers=headers).status_code==200
        note=client.post('/api/mentor/memory',json={'text':'My exam is on Friday','kind':'event'},headers=headers)
        assert note.status_code==200
        call=client.post('/api/mentor/calls',headers=headers).json()['call']
        assert client.post('/api/mentor/calls/'+call['id']+'/turn',json={'message':'Hello'},headers=headers).status_code==409
        r=client.post('/api/mentor/calls/'+call['id']+'/action',json={'action':'accept'},headers=headers)
        assert r.status_code==200 and r.json()['greeting_origin']=='deterministic_intro'
        r=client.post('/api/mentor/calls/'+call['id']+'/turn',json={'message':'Check my current readings'},headers=headers)
        assert r.status_code==200 and calls[-1].profile_id=='student_a' and calls[-1].consent_to_use_vitals
        assert client.delete('/api/mentor/memory',headers=headers).status_code==200
        assert client.get('/api/mentor/state').json()['memories']==[]
        assert client.get('/mentor').status_code==200
        assert "microphone=(self)" in client.get('/mentor').headers['permissions-policy']
        assert client.get('/mentor/assets/voice.js').status_code==200
        assert client.get('/mentor/assets/private.key').status_code==404


def test_pairing_ticket_is_single_use_and_cannot_change_profile(tmp_path):
    with TestClient(create_app(Settings(db_path=tmp_path/'app.db'))) as client:
        ticket=client.get('/api/mentor/portal?profile_id=student_a',headers={'X-MindSync-Local-Client':'streamlit'}).json()['ticket']
        assert client.post('/api/mentor/connect',json={'ticket':ticket,'profile_id':'student_b'}).status_code==422
        assert client.post('/api/mentor/connect',json={'ticket':ticket}).status_code==200
        assert client.get('/api/mentor/state').json()['profile_id']=='student_a'
        assert client.post('/api/mentor/connect',json={'ticket':ticket}).status_code==401


def test_mentor_preferences_and_signals_reject_unsafe_values():
    for changes in [{'timezone':'not/a/zone'},{'quiet_start':'25:00'},{'sustained_minutes':0},{'max_calls_per_day':100},
                    {'proactive_calls_enabled':True},{'save_conversations':True}]:
        with pytest.raises(ValueError):MentorPreferences(**changes)
    with pytest.raises(ValueError):WellnessSignal(anxiety=float('nan'))
    with pytest.raises(ValueError):WellnessSignal(simulated=False)


def test_push_validation_blocks_internal_hosts_and_bad_keys():
    from mindsync.mentor.push import PushSubscription
    from pydantic import ValidationError
    for endpoint in ['http://127.0.0.1/private','https://localhost/','https://fcm.googleapis.com.attacker.test/x','https://user:pass@fcm.googleapis.com/x']:
        with pytest.raises(ValidationError): PushSubscription(endpoint=endpoint,keys={'auth':'abc','p256dh':'abc'})


def subscription():
    import base64
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives import serialization
    key=ec.generate_private_key(ec.SECP256R1()).public_key().public_bytes(serialization.Encoding.X962,serialization.PublicFormat.UncompressedPoint)
    enc=lambda b:base64.urlsafe_b64encode(b).rstrip(b'=').decode()
    return {'endpoint':'https://fcm.googleapis.com/fake-test-device','keys':{'auth':enc(b'a'*16),'p256dh':enc(key)}}


def test_push_is_opt_in_generic_deduplicated_and_cannot_resurrect_a_call(system):
    service,repo,context,clock,_=system
    delivered=[]
    class FakePush:
        public_key='test-only'
        def send(self,value):
            delivered.append(value)
            service.call_action('student_a',call_id,'accept')
    service.push=FakePush()
    prefs(service,daily_checkins_enabled=True,proactive_calls_enabled=True,push_notifications_enabled=True)
    service.store.put('push','student_a',{'subscription':subscription()},clock[0])
    call_id=service.create_call('student_a','daily',clock[0])
    service.deliver_push('student_a');service.deliver_push('student_a')
    assert len(delivered)==1
    assert service.store.get('student_a','call',call_id)['status']=='active'
    service.call_action('student_a',call_id,'end')
    clock[0]+=timedelta(hours=2)
    prefs(service,daily_checkins_enabled=True,proactive_calls_enabled=True,push_notifications_enabled=False)
    service.create_call('student_a','daily',clock[0]);service.deliver_push('student_a')
    assert len(delivered)==1


def test_push_delivery_failure_does_not_break_monitor_or_fake_success(system):
    service,_,_,clock,_=system
    class BrokenPush:
        public_key='test-only'
        def send(self,value):raise ConnectionError('private endpoint detail')
    service.push=BrokenPush()
    prefs(service,daily_checkins_enabled=True,proactive_calls_enabled=True,push_notifications_enabled=True)
    service.store.put('push','student_a',{'subscription':subscription()},clock[0])
    call_id=service.create_call('student_a','daily',clock[0]);service.deliver_push('student_a')
    assert service.store.get('student_a','call',call_id)['push_status']=='delivery_failed'
    assert 'private endpoint' not in str(service.state('student_a'))


@pytest.mark.asyncio
async def test_monitor_runs_without_browser_and_stops_cleanly(system):
    import asyncio
    service,_,_,clock,_=system
    prefs(service,monitoring_enabled=True)
    service.interval=.01
    await service.start()
    for _ in range(100):
        if service.store.list('student_a','stress'):break
        await asyncio.sleep(.01)
    assert service.state('student_a')['stress']['score'] is not None
    assert not service.sessions and service.state('student_a')['monitor']['running']
    await service.close()
    assert service.task.done()


@pytest.mark.asyncio
async def test_memory_and_health_revocation_discard_inflight_result(system):
    import asyncio
    service,_,_,clock,_=system
    prefs(service,health_context_enabled=True,memory_enabled=True)
    call_id=service.create_call('student_a','manual',clock[0]);service.call_action('student_a',call_id,'accept')
    entered,release=asyncio.Event(),asyncio.Event()
    async def slow(request,provider):
        entered.set();await release.wait();return AgentOutput(reply='discard this private answer')
    service.respond=slow
    task=asyncio.create_task(service.turn('student_a',call_id,'Check my current readings'))
    await entered.wait();prefs(service,health_context_enabled=False,memory_enabled=False);release.set()
    with pytest.raises(PermissionError):await task
    assert not service.live_turns


@pytest.mark.asyncio
async def test_current_call_continuity_is_isolated_and_not_saved_without_opt_in(system):
    service,_,_,clock,observed=system
    call_id=service.create_call('student_a','manual',clock[0]);service.call_action('student_a',call_id,'accept')
    await service.turn('student_a',call_id,'My fictional exam is Friday')
    await service.turn('student_a',call_id,'Can we talk about that?')
    assert observed[-1]['memory']['current_call_user_statements']==[{'user':'My fictional exam is Friday'}]
    assert 'turns' not in service.store.get('student_a','call',call_id)
    service.call_action('student_a',call_id,'end')
    assert call_id not in service.live_turns


def test_mentor_response_has_conversation_shape_and_uses_existing_validation():
    from mindsync.ai.adaptive import MentorResponse
    value=MentorResponse(acknowledgement='That sounds like a lot to balance.',paragraphs=[],follow_up='Which part would you like to talk about first?')
    assert len(value.conversation().paragraphs)==2
    assert not value.conversation().paragraphs[0].citations


def test_disabling_monitoring_cancels_queued_stress_but_not_manual_calls(system):
    service,_,_,clock,_=system
    prefs(service,monitoring_enabled=True,proactive_calls_enabled=True)
    call_id=service.create_call('student_a','stress',clock[0])
    prefs(service,daily_checkins_enabled=True,proactive_calls_enabled=True)
    assert service.store.get('student_a','call',call_id)['status']=='cancelled'
    call_id=service.create_call('student_a','manual',clock[0])
    prefs(service)
    assert service.store.get('student_a','call',call_id)['status']=='ringing'


def test_mentor_invitation_is_not_a_treatment_but_suggestions_require_evidence():
    from mindsync.ai.adaptive import validate_reply,ConversationDraft
    from types import SimpleNamespace
    state={'request_plan':{'kind':'wellbeing'},'context_results':{},'evidence':{}}
    token=MENTOR_CONTEXT.set({'voice_session':True})
    try:
        assert 'talk' in validate_reply(ConversationDraft(reply='Would it help to talk about one concern?',citations=[]),state,SimpleNamespace(),{})[0]
        for text in ['It may help to aim for a consistent bedtime.','Would you try a breathing exercise?']:
            with pytest.raises(ValueError):validate_reply(ConversationDraft(reply=text,citations=[]),state,SimpleNamespace(),{})
    finally:MENTOR_CONTEXT.reset(token)


@pytest.mark.asyncio
async def test_urgent_mentor_turns_never_rely_on_llm_or_normal_vitals(system):
    service,_,_,clock,observed=system
    call_id=service.create_call('student_a','manual',clock[0]);service.call_action('student_a',call_id,'accept')
    for text in ['I want to kill myself', 'I cannot breathe and have severe chest pain']:
        result=await service.turn('student_a',call_id,text)
        assert result['outcome']=='urgent_support' and not result['sources']
    assert not observed


@pytest.mark.asyncio
async def test_deleting_a_memory_discards_an_inflight_memory_based_answer(system):
    import asyncio
    service,_,_,clock,_=system
    prefs(service,memory_enabled=True)
    note_id=service.store.put('memory','student_a',{'text':'A private fictional preference','kind':'preference','health_related':False},clock[0])
    call_id=service.create_call('student_a','manual',clock[0]);service.call_action('student_a',call_id,'accept')
    entered,release=asyncio.Event(),asyncio.Event()
    async def slow(request,provider):entered.set();await release.wait();return AgentOutput(reply='Memory-based text')
    service.respond=slow;task=asyncio.create_task(service.turn('student_a',call_id,'Hello'))
    await entered.wait();service.store.delete('student_a','memory',note_id);release.set()
    with pytest.raises(PermissionError):await task


def test_push_subscription_api_is_scoped_encrypted_and_opt_in(tmp_path):
    with TestClient(create_app(Settings(db_path=tmp_path/'app.db'))) as client:
        headers=pair(client);mentor=client.app.state.mentor
        mentor.push=type('FixturePush',(),{'public_key':'test-only'})()
        assert client.post('/api/mentor/push',json=subscription(),headers=headers).status_code==403
        prefs_value=MentorPreferences(push_notifications_enabled=True)
        assert client.put('/api/mentor/preferences',json=prefs_value.model_dump(),headers=headers).status_code==200
        assert client.post('/api/mentor/push',json=subscription(),headers=headers).status_code==200
        assert mentor.store.list('student_a','push') and not mentor.store.list('student_b','push')
        assert b'fake-test-device' not in mentor.store.path.read_bytes()
        assert client.get('/api/mentor/state').headers['cache-control']=='no-store'
        assert client.get('/mentor/sw.js').status_code==200
        assert client.delete('/api/mentor/push',headers=headers).status_code==200
        assert not mentor.store.list('student_a','push')


def test_real_webpush_encryption_and_vapid_adapter_without_network(tmp_path,monkeypatch):
    import requests
    from mindsync.mentor.push import PushDelivery
    seen=[]
    def send(session,prepared,**kwargs):
        seen.append((prepared,kwargs));response=requests.Response();response.status_code=201;return response
    monkeypatch.setattr(requests.Session,'send',send)
    push=PushDelivery(tmp_path/'vapid.pem','mailto:demo@example.com')
    push.send(subscription())
    assert seen and seen[0][1]['timeout']==5
    assert 'authorization' in {k.lower() for k in seen[0][0].headers}
    assert seen[0][0].headers['TTL']=='60'
    assert 'An optional private' not in str(seen[0][0].body)
    assert (tmp_path/'vapid.pem').stat().st_mode & 0o777==0o600
    assert PushDelivery(tmp_path/'vapid.pem','mailto:demo@example.com').public_key==push.public_key


@pytest.mark.asyncio
async def test_real_mentor_graph_keeps_memory_packet_but_drops_checkpoints_after_turn(system):
    from mindsync.ai.agent import AgentService
    from mindsync.ai.adaptive_mock import AdaptiveMockModel
    from mindsync.contracts import ChatRequest
    service,_,context,_,_=system
    agent=AgentService(workflow='adaptive');model=AdaptiveMockModel()
    token=MENTOR_CONTEXT.set({'saved_memories':[],'voice_session':True})
    try:
        result=await agent.run_core(ChatRequest(session_id='mentor-fixture',profile_id='student_a',message='Hello',mode='text_only',consent_to_use_vitals=False),context,model=model)
    finally:MENTOR_CONTEXT.reset(token)
    assert result['diagnostics']['generation_outcome']=='general_answer'
    assert 'mock' in result['output']['reply'].lower()
    assert not agent.sessions
    checkpoint=await agent.graph.aget_state({'configurable':{'thread_id':result['diagnostics']['thread_id']}})
    assert not checkpoint.values


def test_automatic_memory_extracts_explicit_details_without_secrets_or_guesses(system):
    from mindsync.mentor.memory import extract_user_memories
    assert extract_user_memories('My exam is on Friday.')[0]['kind']=='event'
    assert extract_user_memories('I prefer short, direct answers.')[0]['kind']=='preference'
    assert not extract_user_memories('Why do I feel tired?')
    assert not extract_user_memories('I want to know what a ball is.')
    assert not extract_user_memories('I prefer taking my meds before breakfast.',allow_health=True)
    assert extract_user_memories('I want to finish my project.')[0]['kind']=='goal'
    assert not extract_user_memories("Do not remember this. My exam is on Friday.")
    assert not extract_user_memories('I prefer short answers. My API key is secret-value.')
    assert not extract_user_memories('I prefer short answers when I feel anxious.',allow_health=False)
    assert extract_user_memories('I prefer short answers when I feel anxious.',allow_health=True)[0]['health_related']
    service,_,_,_,_=system
    service.remember_automatically('student_a','My exam is on Friday.',service.preferences('student_a'))
    assert not service.store.list('student_a','memory')
    p=prefs(service,memory_enabled=True,automatic_memory_enabled=True)
    service.remember_automatically('student_a','My exam is on Friday.',p)
    service.remember_automatically('student_a','My exam is on Friday.',p)
    assert len(service.store.list('student_a','memory'))==1
    assert not service.store.list('student_b','memory')


@pytest.mark.asyncio
async def test_sidebar_chat_threads_are_real_isolated_and_automatically_remember(system):
    service,_,_,_,observed=system
    prefs(service,memory_enabled=True,automatic_memory_enabled=True)
    first=await service.chat('student_a',None,'My exam is on Friday.')
    thread=first['conversation_id']
    assert len(service.store.list('student_a','memory'))==1
    assert service.conversations('student_a')[0]['title']=='My exam is on Friday.'
    assert not service.conversations('student_b')
    with pytest.raises(ValueError):await service.chat('student_b',thread,'Tell me about that exam')
    await service.chat('student_a',thread,'What day is my exam?')
    assert observed[-1]['memory']['voice_session'] is False
    assert any(n['text']=='My exam is on Friday.' for n in observed[-1]['memory']['saved_memories'])
    assert len(service.conversation('student_a',thread)['turns'])==2
    assert 'turns' not in service.store.get('student_a','conversation',thread)


def test_chat_http_scope_and_privacy_with_consent(tmp_path):
    async def agent(req,provider):return AgentOutput(reply='Explicit sidebar chat fixture')
    with TestClient(create_app(Settings(db_path=tmp_path/'app.db'),agent=agent)) as client:
        h=pair(client)
        p=MentorPreferences(memory_enabled=True,automatic_memory_enabled=True)
        assert client.put('/api/mentor/preferences',json=p.model_dump(),headers=h).status_code==200
        r=client.post('/api/mentor/chat',json={'message':'I prefer concise explanations.'},headers=h)
        assert r.status_code==200
        thread=r.json()['conversation_id']
        assert len(client.get('/api/mentor/conversations').json())==1
        assert client.get('/api/mentor/conversations/'+thread).json()['turns'][0]['assistant']=='Explicit sidebar chat fixture'
        assert client.get('/api/mentor/vitals').json()['simulated'] is True
        assert len(client.get('/api/mentor/state').json()['memories'])==1
        assert client.post('/api/mentor/chat',json={'message':'Hello','profile_id':'student_b'},headers=h).status_code==422
        h2=pair(client,'student_b')
        assert client.get('/api/mentor/conversations/'+thread).status_code==404
        assert client.post('/api/mentor/chat',json={'message':'Hello','conversation_id':thread},headers=h2).status_code==409


def test_original_chat_automatically_remembers_only_when_enabled(tmp_path):
    packets=[]
    async def agent(req,provider):packets.append(MENTOR_CONTEXT.get());return AgentOutput(reply='Fixture response')
    with TestClient(create_app(Settings(db_path=tmp_path/'app.db'),agent=agent)) as client:
        h=pair(client)
        payload={'session_id':'main-chat','profile_id':'student_a','message':'My exam is on Friday.','mode':'text_only','consent_to_use_vitals':False}
        assert client.post('/chat',json=payload).status_code==200
        assert not client.get('/api/mentor/state').json()['memories']
        p=MentorPreferences(memory_enabled=True,automatic_memory_enabled=True)
        client.put('/api/mentor/preferences',json=p.model_dump(),headers=h)
        assert client.post('/chat',json=payload).status_code==200
        assert len(client.get('/api/mentor/state').json()['memories'])==1
        payload['message']='What day is my exam?'
        assert client.post('/chat',json=payload).status_code==200
        assert packets[-1]['saved_memories'][0]['text']=='My exam is on Friday.'
