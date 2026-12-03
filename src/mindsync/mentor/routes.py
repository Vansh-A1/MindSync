from __future__ import annotations

import asyncio
import json
import secrets
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import APIRouter, Request, Response, HTTPException, Depends
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from .models import MentorPreferences, WellnessSignal, MemoryInput, CallAction, VoiceTurn, ChatTurn
from .store import MentorStorageError
from .push import PushSubscription

router = APIRouter()
WEB = Path(__file__).with_name('web')


def service(request):
    value = getattr(request.app.state, 'mentor', None)
    if value is None:
        raise HTTPException(503, 'AI Mentor is unavailable. Check its encryption dependency, key and server configuration.')
    return value


def session(request: Request):
    mentor = service(request)
    token = request.cookies.get('mindsync_mentor', '')
    import time
    value = mentor.sessions.get(token)
    if not value or value['expires'] <= time.monotonic():
        raise HTTPException(401, 'Reopen AI Mentor from the MindSync dashboard to connect this device.')
    if request.method not in {'GET', 'HEAD'}:
        origin = request.headers.get('origin')
        if origin and urlsplit(origin).netloc != request.url.netloc:
            raise HTTPException(403, 'Cross-origin mentor updates are blocked')
        if not secrets.compare_digest(request.headers.get('X-MindSync-CSRF',''), value['csrf']):
            raise HTTPException(403, 'Invalid mentor request token. Reconnect from MindSync.')
    return value


class Pairing(BaseModel):
    model_config = ConfigDict(extra='forbid')
    ticket: str = Field(min_length=30, max_length=100)


@router.get('/mentor', include_in_schema=False)
def mentor_page():
    return FileResponse(WEB/'index.html', headers={
        'Cache-Control':'no-store', 'Referrer-Policy':'no-referrer',
        'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; img-src 'self' data:; connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
        'Permissions-Policy':'microphone=(self), camera=()'})


@router.get('/mentor/sw.js', include_in_schema=False)
def service_worker():
    return FileResponse(WEB/'sw.js',media_type='text/javascript',headers={'Cache-Control':'no-cache','Service-Worker-Allowed':'/mentor'})


@router.get('/mentor/assets/{name}', include_in_schema=False)
def mentor_asset(name: str):
    if name not in {'mentor.css','mentor.js','voice.js'}:
        raise HTTPException(404)
    return FileResponse(WEB/name, headers={'Cache-Control':'no-cache','X-Content-Type-Options':'nosniff'})


@router.get('/mentor/theme.css', include_in_schema=False)
def theme():
    from mindsync.paths import PROJECT_ROOT
    source = PROJECT_ROOT/'frontend/style.css'
    if source.is_file():
        return FileResponse(source, media_type='text/css', headers={'Cache-Control':'no-cache'})
    return Response(':root{--canvas:#f7f3ee;--ink:#352d28;--muted:#6f655e;--accent:#66564a;--line:#ded5cb;--rust:#a96949}',media_type='text/css')


@router.get('/api/mentor/portal')
def portal(request: Request, profile_id: str):
    # The existing Streamlit server is the trusted local pairing bridge. Remote
    # websites cannot send/read this custom-header request without a CORS grant.
    if not request.client or request.client.host not in {'127.0.0.1','::1','testclient'}:
        raise HTTPException(403, 'Pairing is available only through the local MindSync dashboard')
    if request.headers.get('X-MindSync-Local-Client') != 'streamlit':
        raise HTTPException(403, 'Open AI Mentor from MindSync')
    if not request.app.state.repository.exists(profile_id):
        raise HTTPException(404, 'Unknown fictional profile')
    mentor = service(request)
    state = mentor.state(profile_id)
    return {'ticket':mentor.mint_ticket(profile_id), 'stress':state['stress'],
            'monitoring_enabled':state['preferences']['monitoring_enabled'],
            'incoming':next((c for c in state['calls'] if c['status']=='ringing'),None),
            'monitor':state['monitor']}


@router.post('/api/mentor/connect')
def connect(body: Pairing, request: Request, response: Response):
    origin = request.headers.get('origin')
    if origin and urlsplit(origin).netloc != request.url.netloc:
        raise HTTPException(403, 'Cross-origin pairing is blocked')
    try:
        token, value = service(request).redeem(body.ticket)
    except PermissionError as exc:
        raise HTTPException(401,str(exc))
    response.set_cookie('mindsync_mentor', token, httponly=True, samesite='strict',
                        secure=request.url.scheme=='https', max_age=14400, path='/api/mentor')
    response.headers['Cache-Control'] = 'no-store'
    return {'profile_id':value['profile'], 'csrf':value['csrf']}


@router.get('/api/mentor/state')
async def state(request: Request, identity=Depends(session)):
    result = await asyncio.to_thread(service(request).state,identity['profile'])
    result['csrf'] = identity['csrf']
    return result


@router.put('/api/mentor/preferences')
async def preferences(body: MentorPreferences, request: Request, identity=Depends(session)):
    mentor = service(request)
    await asyncio.to_thread(mentor.save_preferences,identity['profile'],body)
    mentor.notify(identity['profile'])
    return {'saved':True, 'preferences':body.model_dump(mode='json')}


@router.post('/api/mentor/push')
async def subscribe(body: PushSubscription, request: Request, identity=Depends(session)):
    mentor,profile=service(request),identity['profile']
    if not mentor.push or not mentor.preferences(profile).push_notifications_enabled:
        raise HTTPException(403,'Enable Web Push in your preferences; the server also needs a VAPID contact configuration')
    import hashlib
    record_id='push-'+hashlib.sha256((profile+body.endpoint).encode()).hexdigest()
    if len(mentor.store.list(profile,'push',limit=4))>=3 and not mentor.store.get(profile,'push',record_id):
        raise HTTPException(409,'Remove this profile’s push subscriptions before connecting another device')
    mentor.store.put('push',profile,{'subscription':body.model_dump()},mentor.clock(),record_id=record_id)
    return {'saved':True}


@router.delete('/api/mentor/push')
async def unsubscribe(request: Request, identity=Depends(session)):
    service(request).store.delete(identity['profile'],'push')
    return {'deleted':True}


@router.post('/api/mentor/signals')
async def signals(body: WellnessSignal, request: Request, identity=Depends(session)):
    mentor = service(request)
    if not mentor.preferences(identity['profile']).monitoring_enabled:
        raise HTTPException(403,'Enable monitoring before recording a wellness check-in')
    now = mentor.clock()
    measured = body.measured_at or now
    if measured > now or measured < now-timedelta(hours=24):
        raise HTTPException(422,'Check-in timestamp must be within the last day')
    if all(getattr(body,f) is None for f in ['mood','anxiety','sleep_quality','hrv_rmssd_ms','resting_heart_rate_bpm']):
        raise HTTPException(422,'Provide at least one check-in value')
    payload = body.model_copy(update={'measured_at':measured}).model_dump(mode='json')
    record_id = await asyncio.to_thread(mentor.store.put,'signal',identity['profile'],payload,now)
    mentor.signal()
    return {'saved':True,'id':record_id,'simulated':True}


@router.post('/api/mentor/memory')
async def remember(body: MemoryInput, request: Request, identity=Depends(session)):
    mentor = service(request)
    if not mentor.preferences(identity['profile']).memory_enabled:
        raise HTTPException(403,'Enable memory before saving a note')
    record_id = await asyncio.to_thread(mentor.store.put,'memory',identity['profile'],body.model_dump(mode='json'),mentor.clock())
    mentor.notify(identity['profile'])
    return {'saved':True,'id':record_id}


@router.get('/api/mentor/conversations')
async def conversations(request: Request, identity=Depends(session)):
    return await asyncio.to_thread(service(request).conversations,identity['profile'])


@router.get('/api/mentor/vitals')
async def vitals(request: Request, identity=Depends(session)):
    mentor,profile=service(request),identity['profile']
    def read():
        current=mentor.context.get_current_vitals(profile)
        summary=mentor.context.get_history_summary(profile,days=7)
        return {'current':current.model_dump(mode='json') if current else None,
                'summary':summary.model_dump(mode='json'),'simulated':True}
    return await asyncio.to_thread(read)


@router.get('/api/mentor/conversations/{conversation_id}')
async def conversation(conversation_id: str, request: Request, identity=Depends(session)):
    try:
        return await asyncio.to_thread(service(request).conversation,identity['profile'],conversation_id)
    except ValueError as exc:
        raise HTTPException(404,str(exc))


@router.post('/api/mentor/chat')
async def chat(body: ChatTurn, request: Request, identity=Depends(session)):
    try:
        return await service(request).chat(identity['profile'],body.conversation_id,body.message)
    except PermissionError as exc:
        raise HTTPException(403,str(exc))
    except ValueError as exc:
        raise HTTPException(409,str(exc))


@router.delete('/api/mentor/memory/{record_id}')
async def forget(record_id: str, request: Request, identity=Depends(session)):
    mentor = service(request)
    deleted = await asyncio.to_thread(mentor.store.delete,identity['profile'],'memory',record_id)
    if not deleted:
        raise HTTPException(404,'Memory not found in this profile')
    mentor.notify(identity['profile'])
    return {'deleted':True}


@router.delete('/api/mentor/memory')
async def forget_all(request: Request, identity=Depends(session)):
    mentor = service(request)
    await asyncio.to_thread(mentor.store.delete,identity['profile'],'memory')
    # Deletion also removes saved conversation payloads and ends any old session.
    for kind in ['call','conversation']:
        for call in mentor.store.list(identity['profile'],kind):
            call.pop('turns',None)
            mentor.live_turns.pop(call['id'],None)
            mentor.store.put(kind,identity['profile'],mentor.payload(call),mentor.clock(),record_id=call['id'],
                status='ended' if call['status']=='active' else call['status'])
    mentor.notify(identity['profile'])
    return {'deleted':True}


@router.delete('/api/mentor/data')
async def clear_data(request: Request, identity=Depends(session)):
    await asyncio.to_thread(service(request).clear_data,identity['profile'])
    return {'deleted':True,'scope':'Mentor records only. Existing simulator vitals are retained.'}


@router.post('/api/mentor/calls')
async def manual_call(request: Request, identity=Depends(session)):
    mentor = service(request)
    call_id = await asyncio.to_thread(mentor.create_call,identity['profile'],'manual',mentor.clock())
    if not call_id:
        raise HTTPException(409,'A call is already ringing or active')
    mentor.notify(identity['profile'])
    return {'call':mentor.store.get(identity['profile'],'call',call_id)}


@router.post('/api/mentor/calls/{call_id}/action')
async def call_action(call_id: str, body: CallAction, request: Request, identity=Depends(session)):
    mentor = service(request)
    try:
        # This method notifies event listeners, so keep it on the event-loop thread.
        call = mentor.call_action(identity['profile'],call_id,body.action)
    except PermissionError as exc:
        raise HTTPException(403,str(exc))
    except ValueError as exc:
        raise HTTPException(409,str(exc))
    return {'call':call,'greeting':mentor.greeting(call) if body.action=='accept' else None,
            'greeting_origin':'deterministic_intro' if body.action=='accept' else None}


@router.post('/api/mentor/calls/{call_id}/turn')
async def voice_turn(call_id: str, body: VoiceTurn, request: Request, identity=Depends(session)):
    try:
        return await service(request).turn(identity['profile'],call_id,body.message)
    except PermissionError as exc:
        raise HTTPException(403,str(exc))
    except ValueError as exc:
        raise HTTPException(409,str(exc))


@router.get('/api/mentor/events')
async def events(request: Request, identity=Depends(session)):
    mentor = service(request)
    profile = identity['profile']
    async def stream():
        queue = asyncio.Queue(maxsize=4)
        mentor.listeners.setdefault(profile,set()).add(queue)
        try:
            yield 'event: refresh\ndata: {}\n\n'
            while not await request.is_disconnected():
                try:
                    await asyncio.wait_for(queue.get(),timeout=20)
                    yield 'event: refresh\ndata: {}\n\n'
                except asyncio.TimeoutError:
                    yield ': heartbeat\n\n'
        finally:
            mentor.listeners[profile].discard(queue)
    return StreamingResponse(stream(), media_type='text/event-stream',
                             headers={'Cache-Control':'no-store','X-Accel-Buffering':'no'})
