from __future__ import annotations

import asyncio
import hashlib
import secrets
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from mindsync.contracts import ChatRequest, Mode, AgentOutput
from mindsync.platform.context_service import RestrictedContextProvider
from mindsync.platform.safety import is_urgent, URGENT_REPLY
from .context import MENTOR_CONTEXT
from .models import MentorPreferences
from .store import opaque_token
from .stress import estimate_stress


def utcnow():
    return datetime.now(timezone.utc)


def parsed(value):
    return datetime.fromisoformat(value)


def quiet_now(prefs, now):
    if prefs.round_the_clock:
        return False
    clock = now.astimezone(ZoneInfo(prefs.timezone)).strftime('%H:%M')
    start, end = prefs.quiet_start, prefs.quiet_end
    # Equal times mean a full-day quiet period, never implicit round-the-clock permission.
    if start == end:
        return True
    return start <= clock < end if start < end else clock >= start or clock < end


class MentorService:
    def __init__(self, store, repository, context, respond, *, clock=utcnow, interval=10, backend='unknown', push=None):
        self.store, self.repository, self.context, self.respond = store, repository, context, respond
        self.clock, self.interval = clock, interval
        self.backend = backend
        self.push = push
        self.changed = asyncio.Event()
        self.loop = None
        self.task = None
        self.listeners = {}
        self.sessions, self.tickets = {}, {}
        self.live_turns, self.turn_locks = {}, {}
        self.last_tick_at = None
        self.last_error = None
        self.generation = 0

    def preferences(self, profile):
        item = self.store.get(profile, 'preferences', 'preferences-'+profile)
        return MentorPreferences.model_validate({k:v for k,v in item.items() if k in MentorPreferences.model_fields}) if item else MentorPreferences()

    def save_preferences(self, profile, prefs):
        self.store.put('preferences', profile, prefs.model_dump(mode='json'), self.clock(), record_id='preferences-'+profile)
        for call in self.store.list(profile, 'call'):
            revoked = (not prefs.proactive_calls_enabled or not prefs.available
                or (call['kind']=='stress' and not prefs.monitoring_enabled)
                or (call['kind'] in {'daily','follow_up'} and not prefs.daily_checkins_enabled)
                or (call['kind']=='follow_up' and not prefs.memory_enabled))
            if call['kind']!='manual' and revoked and call['status'] in {'ringing','snoozed'}:
                self.update_call(profile,call,status='cancelled')
        self.signal()

    def signal(self):
        if self.loop and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.changed.set)

    async def start(self):
        self.loop = asyncio.get_running_loop()
        self.task = asyncio.create_task(self.run(), name='mindsync-wellness-monitor')

    async def close(self):
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        self.sessions.clear()
        self.tickets.clear()

    async def run(self):
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                # Failure does not erase consent, queued events or private records.
                self.last_error = 'Monitoring failed. Check local storage and restart the mentor service.'
            self.changed.clear()
            try:
                await asyncio.wait_for(self.changed.wait(), self.interval)
            except asyncio.TimeoutError:
                pass

    async def tick(self):
        now = self.clock()
        for p in await asyncio.to_thread(self.repository.profiles):
            profile = p['id']
            changed = await asyncio.to_thread(self.process_profile, profile, now)
            if self.push:
                await asyncio.to_thread(self.deliver_push,profile)
            if changed:
                self.notify(profile)
        self.last_tick_at = now.isoformat()
        self.last_error = None
        # Browser pairing and sessions are bounded, short lived, and never logged.
        self.tickets = {k:v for k,v in self.tickets.items() if v['expires'] > time.monotonic()}
        self.sessions = {k:v for k,v in self.sessions.items() if v['expires'] > time.monotonic()}

    def process_profile(self, profile, now):
        prefs = self.preferences(profile)
        changed = False
        for chat in self.store.list(profile,'conversation',limit=100):
            if chat['status']=='active' and now-parsed(chat['last_activity_at'])>timedelta(minutes=30):
                self.store.put('conversation',profile,self.payload(chat),now,record_id=chat['id'],status='archived')
                self.live_turns.pop(chat['id'],None)
        calls = self.store.list(profile, 'call')
        for call in calls:
            if call['status'] == 'ringing' and call.get('kind') != 'manual' and quiet_now(prefs,now):
                self.update_call(profile,call,status='cancelled')
                changed = True
            elif call['status'] == 'ringing' and now >= parsed(call['expires_at']):
                self.update_call(profile, call, status='missed')
                changed = True
            elif call['status'] == 'active' and now-parsed(call['last_activity_at']) > timedelta(minutes=30):
                self.update_call(profile, call, status='ended')
                self.live_turns.pop(call['id'], None)
                changed = True
            elif call['status'] == 'snoozed' and now >= parsed(call['snooze_until']):
                if self.can_call(profile, prefs, now, ignore_call=call['id']):
                    call.update(expires_at=(now+timedelta(seconds=60)).isoformat(),push_attempted=[])
                    self.update_call(profile, call, status='ringing')
                    changed = True
        estimate = None
        if prefs.monitoring_enabled:
            latest = self.repository.latest(profile, now)
            scores = self.store.list(profile, 'stress', limit=500)
            latest_stamp = latest.measured_at.isoformat() if latest else None
            signals = self.store.list(profile, 'signal', limit=30)
            signal = signals[0] if signals else None
            fingerprint = hashlib.sha256(str((latest_stamp, signal.get('id') if signal else None)).encode()).hexdigest()
            if not scores or scores[0].get('input_fingerprint') != fingerprint:
                rows = self.repository.samples(profile, now-timedelta(days=7), now)
                summary = self.context.get_history_summary(profile, days=7)
                estimate = estimate_stress(latest, rows, summary, signal, signals, now)
                if latest and now-latest.measured_at <= timedelta(minutes=10) and self.medical_review(latest):
                    estimate.update(score=None,category='Human medical review',confidence=0,medical_review=True)
                    estimate['limitations'].append('A potentially serious reading cannot be interpreted as a stress score.')
                estimate['input_fingerprint'] = fingerprint
                self.store.put('stress', profile, estimate, now, unique_key=f'stress:{profile}:{fingerprint}')
                self.store.prune(profile, 'stress', now-timedelta(days=30))
                self.store.prune(profile, 'signal', now-timedelta(days=30))
                changed = True
            elif scores:
                estimate = scores[0]
            # A stale snapshot cannot create an alert, even if the stored score was high.
            fresh = latest and now-latest.measured_at <= timedelta(minutes=10)
            if fresh and self.medical_review(latest):
                key = f'medical:{profile}:{latest_stamp}'
                self.store.put('notice', profile, {'kind':'medical_review', 'message':
                    'A recorded reading is outside this wellness mentor’s scope. Recheck the device and seek prompt human medical advice. '
                    'If you have chest pain, severe breathing difficulty, fainting or feel seriously unwell, seek emergency medical help. '
                    'An AI wellness call cannot assess this.'}, now, unique_key=key)
                # Medical flags never become stress calls or a reassuring score.
                for call in self.store.list(profile, 'call'):
                    if call['status'] == 'ringing' and call.get('kind') == 'stress':
                        self.update_call(profile, call, status='cancelled')
                changed = True
                return changed
            if fresh and self.sustained(profile, prefs, now) and self.can_call(profile, prefs, now):
                latest_score = self.store.list(profile, 'stress', limit=1)[0]
                self.create_call(profile, 'stress', now, unique_key=f'stress-call:{profile}:{latest_score["id"]}')
                changed = True
        if prefs.daily_checkins_enabled and self.can_call(profile, prefs, now):
            local = now.astimezone(ZoneInfo(prefs.timezone))
            for slot in prefs.checkin_times:
                hour, minute = map(int, slot.split(':'))
                due = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
                if timedelta(0) <= local-due < timedelta(minutes=15):
                    key = f'daily:{profile}:{local.date()}:{slot}'
                    self.create_call(profile, 'daily', now, unique_key=key)
                    changed = True
                    break
        if prefs.memory_enabled and prefs.daily_checkins_enabled and self.can_call(profile, prefs, now):
            for note in self.store.list(profile, 'memory', limit=100):
                due = note.get('follow_up_at')
                if due and parsed(due) <= now and not note.get('follow_up_delivered'):
                    self.create_call(profile, 'follow_up', now, memory_id=note['id'], unique_key=f'followup:{profile}:{note["id"]}')
                    note['follow_up_delivered'] = True
                    self.store.put('memory', profile, self.payload(note), now, record_id=note['id'])
                    changed = True
                    break
        return changed

    @staticmethod
    def medical_review(reading):
        # Conservative prototype guard, not a diagnosis or clinical triage engine.
        return ((reading.spo2_percent is not None and reading.spo2_percent <= 92)
                or (reading.activity_level is not None and reading.activity_level < .25 and
                    ((reading.heart_rate_bpm is not None and (reading.heart_rate_bpm <= 40 or reading.heart_rate_bpm >= 131))
                     or (reading.respiratory_rate_per_min is not None and (reading.respiratory_rate_per_min <= 8 or reading.respiratory_rate_per_min >= 25)))))

    def sustained(self, profile, prefs, now):
        if not prefs.monitoring_enabled or not prefs.proactive_calls_enabled:
            return False
        scores = self.store.list(profile, 'stress', limit=500)
        # A check-in edit cannot manufacture new physiological observations.
        seen, run = set(), []
        for row in scores:
            stamp = row.get('measured_at')
            if not stamp or stamp in seen:
                continue
            seen.add(stamp)
            if (row.get('score') is None or row['score'] < prefs.stress_threshold or row.get('confidence',0) < .5
                    or row.get('activity_suppressed') or now-parsed(stamp)>timedelta(minutes=2*prefs.sustained_minutes+10)):
                break
            if run and parsed(run[-1]['measured_at'])-parsed(stamp)>timedelta(minutes=5):
                break
            run.append(row)
        return bool(len(run) >= prefs.minimum_samples and
                    parsed(run[0]['measured_at'])-parsed(run[-1]['measured_at']) >= timedelta(minutes=prefs.sustained_minutes))

    def can_call(self, profile, prefs, now, ignore_call=None):
        if not prefs.proactive_calls_enabled or not prefs.available or quiet_now(prefs, now):
            return False
        calls = [c for c in self.store.list(profile, 'call', limit=250) if c['id'] != ignore_call]
        if any(c['status'] in {'ringing','active','snoozed'} for c in calls):
            return False
        today = now.astimezone(ZoneInfo(prefs.timezone)).date()
        auto = [c for c in calls if c.get('kind') != 'manual']
        if sum(parsed(c['created_at']).astimezone(ZoneInfo(prefs.timezone)).date()==today for c in auto) >= prefs.max_calls_per_day:
            return False
        if auto and now-max(parsed(c['updated_at']) for c in auto) < timedelta(minutes=prefs.cooldown_minutes):
            return False
        return True

    def create_call(self, profile, kind, now, *, unique_key=None, memory_id=None):
        if any(c['status'] in {'ringing','active'} for c in self.store.list(profile,'call',limit=50)):
            return None
        payload = {'kind':kind, 'expires_at':(now+timedelta(seconds=60)).isoformat(),
                   'last_activity_at':now.isoformat(), 'snooze_count':0, 'memory_id':memory_id,
                   'delivery':'browser_in_app', 'audio_recorded':False}
        return self.store.put('call', profile, payload, now, status='ringing', unique_key=unique_key)

    @staticmethod
    def payload(record):
        return {k:v for k,v in record.items() if k not in {'id','created_at','updated_at','status'}}

    def update_call(self, profile, call, *, status):
        self.store.put('call', profile, self.payload(call), self.clock(), record_id=call['id'], status=status)

    def call_action(self, profile, call_id, action):
        call = self.store.get(profile, 'call', call_id)
        if not call:
            raise ValueError('Call not found')
        now, prefs = self.clock(), self.preferences(profile)
        if action == 'accept':
            if call['status'] != 'ringing' or now >= parsed(call['expires_at']):
                raise ValueError('This call has expired or is no longer ringing')
            if call['kind'] != 'manual' and (not prefs.proactive_calls_enabled or not prefs.available or quiet_now(prefs, now)):
                raise PermissionError('Automatic calling permission or availability changed')
            call['last_activity_at'] = now.isoformat()
            self.update_call(profile, call, status='active')
        elif action == 'decline':
            if call['status'] not in {'ringing','snoozed'}:
                raise ValueError('Only an incoming call can be declined')
            self.update_call(profile, call, status='declined')
        elif action == 'snooze':
            if call['status'] != 'ringing' or call['snooze_count'] >= 3:
                raise ValueError('This call cannot be snoozed again')
            call['snooze_count'] += 1
            call['snooze_until'] = (now+timedelta(minutes=15)).isoformat()
            self.update_call(profile, call, status='snoozed')
        elif action == 'end':
            if call['status'] not in {'active','ringing','snoozed'}:
                raise ValueError('This call has already ended')
            self.update_call(profile, call, status='ended')
            self.live_turns.pop(call_id, None)
        self.notify(profile)
        return self.store.get(profile, 'call', call_id)

    def greeting(self, call):
        if call['kind'] == 'stress':
            return 'Hi, I’m MindSync, your AI wellness mentor. Some recent recorded patterns have changed. That does not tell me how you feel. Would you like to tell me how things are going?'
        if call['kind'] == 'follow_up':
            return 'Hi, I’m MindSync, your AI wellness mentor. You asked me to follow up on something you saved. How has that been going?'
        variants = ['How has your day been so far?', 'Is there anything you would like to talk through today?', 'What has been on your mind lately?']
        return 'Hi, I’m MindSync, your AI wellness mentor. ' + variants[int(call['id'][:8],16)%len(variants)]

    def memory_packet(self, profile, prefs):
        if not prefs.memory_enabled:
            return []
        items = self.store.list(profile, 'memory', limit=20)
        notes = [{'kind':n['kind'], 'text':n['text'], 'saved_at':n['created_at']} for n in items
                 if prefs.health_context_enabled or not n.get('health_related', True)]
        if prefs.save_conversations and prefs.health_context_enabled:
            for c in self.store.list(profile, 'call', limit=3):
                notes += [{'kind':'past_user_statement', 'text':t['user'][:600], 'saved_at':t['at']}
                          for t in c.get('turns', [])[-2:]]
        return notes[:12]

    def remember_automatically(self, profile, message, prefs, *, allow_health=False):
        if not prefs.memory_enabled or not prefs.automatic_memory_enabled:
            return
        from .memory import extract_user_memories
        for note in extract_user_memories(message,allow_health=allow_health):
            digest=hashlib.sha256((profile+note['text'].casefold()).encode()).hexdigest()
            self.store.put('memory',profile,note,self.clock(),unique_key='automatic:'+digest)
        self.notify(profile)

    def conversations(self, profile):
        prefs=self.preferences(profile)
        result=[]
        for item in self.store.list(profile,'conversation',limit=50):
            turns=self.live_turns.get(item['id'])
            if turns is None:
                turns=item.get('turns',[]) if prefs.memory_enabled and prefs.save_conversations else []
            if turns:
                result.append({'id':item['id'],'title':turns[0]['user'][:55],
                    'updated_at':item['updated_at'],'status':item['status']})
        return sorted(result,key=lambda item:item['updated_at'],reverse=True)

    def conversation(self, profile, conversation_id):
        item=self.store.get(profile,'conversation',conversation_id)
        if not item:
            raise ValueError('Conversation not found for this profile')
        prefs=self.preferences(profile)
        turns=self.live_turns.get(conversation_id)
        if turns is None:
            turns=item.get('turns',[]) if prefs.memory_enabled and prefs.save_conversations else []
        return {'id':conversation_id,'turns':turns,'status':item['status']}

    async def chat(self, profile, conversation_id, message):
        if not conversation_id:
            # Chat records are separate from the proactive call queue.
            conversation_id=self.store.put('conversation',profile,{'kind':'chat','last_activity_at':self.clock().isoformat()},self.clock(),status='active')
            for old in self.store.list(profile,'conversation',limit=500)[50:]:
                if not self.turn_locks.get(old['id']) or not self.turn_locks[old['id']].locked():
                    self.live_turns.pop(old['id'],None)
        item=self.store.get(profile,'conversation',conversation_id)
        if not item:
            raise ValueError('Conversation not found for this profile')
        if item['status']!='active':
            self.store.put('conversation',profile,self.payload(item),self.clock(),record_id=conversation_id,status='active')
        prefs=self.preferences(profile)
        if conversation_id not in self.live_turns and prefs.memory_enabled and prefs.save_conversations and item.get('turns'):
            self.live_turns[conversation_id]=item['turns'][-20:]
        result=await self.turn(profile,conversation_id,message,record_kind='conversation')
        return {'conversation_id':conversation_id,**result}

    async def turn(self, profile, call_id, message, *, record_kind='call'):
        lock = self.turn_locks.setdefault(call_id, asyncio.Lock())
        if lock.locked():
            raise ValueError('Wait for the current response before sending another turn')
        async with lock:
            call = self.store.get(profile, record_kind, call_id)
            if not call or call['status'] != 'active':
                raise ValueError('Accept an active call before sending a message')
            prefs = self.preferences(profile)
            mode = Mode.FULL_CONTEXT if prefs.health_context_enabled else Mode.TEXT_ONLY
            request = ChatRequest(session_id='mentor-'+call_id, profile_id=profile, message=message,
                                  mode=mode, consent_to_use_vitals=prefs.health_context_enabled)
            provider = RestrictedContextProvider(self.context, request)
            from mindsync.ai.agent import LAST_RUN_DIAGNOSTICS, RequestDiagnostics
            diagnostics_token = LAST_RUN_DIAGNOSTICS.set(RequestDiagnostics())
            conversation = [{'user':t['user']} for t in self.live_turns.get(call_id,[])[-8:]
                            if prefs.health_context_enabled or not t.get('health_context',True)]
            memory_snapshot = self.memory_packet(profile,prefs)
            memory_token = MENTOR_CONTEXT.set({'saved_memories':memory_snapshot,
                'current_call_user_statements':conversation, 'voice_session':record_kind=='call','language':prefs.language})
            start = time.perf_counter()
            try:
                if is_urgent(message):
                    output = AgentOutput(reply=URGENT_REPLY)
                    outcome = 'urgent_support'
                elif any(term in message.lower() for term in ["can't breathe", 'cannot breathe', 'severe chest pain', 'chest pain and', 'passed out']):
                    output = AgentOutput(reply='These symptoms need urgent human medical help. Please contact local emergency services or someone nearby who can help you obtain care. An AI wellness call cannot assess or rule out an emergency.')
                    outcome = 'urgent_support'
                else:
                    output = await asyncio.wait_for(self.respond(request, provider), timeout=90)
                    outcome = LAST_RUN_DIAGNOSTICS.get().get('generation_outcome','unscored_response')
                validation = {key:LAST_RUN_DIAGNOSTICS.get().get(key) for key in ['validation_error','rejected_selections','finalization_repairs']}
            except asyncio.TimeoutError:
                output = AgentOutput(reply='The AI response timed out. I have not completed a reliable answer. Please try again, or speak with someone you trust.')
                outcome = 'provider_timeout'
                validation = {'validation_error':'provider_timeout'}
            except Exception:
                output = AgentOutput(reply='The AI service could not complete this answer. You can retry or end the call. No replacement model response has been invented.')
                outcome = 'provider_failure'
                validation = {'validation_error':'provider_failure'}
            finally:
                MENTOR_CONTEXT.reset(memory_token)
                LAST_RUN_DIAGNOSTICS.reset(diagnostics_token)
            # Re-read permission/state after the remote wait. Revocation cancels the result.
            latest_call = self.store.get(profile,record_kind,call_id)
            latest_prefs = self.preferences(profile)
            if (not latest_call or latest_call['status'] != 'active'
                    or latest_prefs.health_context_enabled != prefs.health_context_enabled
                    or latest_prefs.memory_enabled != prefs.memory_enabled
                    or latest_prefs.automatic_memory_enabled != prefs.automatic_memory_enabled
                    or self.memory_packet(profile,latest_prefs) != memory_snapshot):
                raise PermissionError('Session ended or health permission changed while responding. Discarded the response.')
            now = self.clock()
            turn = {'user':message,'assistant':output.reply,'at':now.isoformat(),'health_context':prefs.health_context_enabled,
                    'response':output.model_dump(mode='json'),'outcome':outcome}
            self.live_turns.setdefault(call_id, []).append(turn)
            self.live_turns[call_id] = self.live_turns[call_id][-20:]
            latest_call['last_activity_at'] = now.isoformat()
            if latest_prefs.memory_enabled and latest_prefs.save_conversations:
                latest_call['turns'] = self.live_turns[call_id]
            self.store.put(record_kind,profile,self.payload(latest_call),now,record_id=call_id,status='active')
            if outcome!='urgent_support':
                self.remember_automatically(profile,message,latest_prefs,allow_health=latest_prefs.health_context_enabled)
            return {**output.model_dump(mode='json'), 'outcome':outcome, 'latency_ms':round((time.perf_counter()-start)*1000),
                    'memory_items_supplied':len(memory_snapshot),'validation':validation, 'audio_recorded':False}

    def notify(self, profile):
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if self.loop and running is not self.loop:
            self.loop.call_soon_threadsafe(self.notify,profile)
            return
        self.generation += 1
        for queue in self.listeners.get(profile, set()):
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(self.generation)

    def deliver_push(self, profile):
        prefs = self.preferences(profile)
        if not self.push or not prefs.push_notifications_enabled or not prefs.available:
            return
        for call in self.store.list(profile,'call',limit=20):
            if call['status'] != 'ringing' or call['kind']=='manual' or not prefs.proactive_calls_enabled or quiet_now(prefs,self.clock()):
                continue
            for item in self.store.list(profile,'push',limit=3):
                if item['id'] in call.get('push_attempted',[]):
                    continue
                # Persist an attempt before sending: restart cannot generate repeated alerts.
                call.setdefault('push_attempted',[]).append(item['id'])
                latest=self.store.get(profile,'call',call['id'])
                if not latest or latest['status']!='ringing':
                    break
                latest['push_attempted']=call['push_attempted']
                self.update_call(profile,latest,status=latest['status'])
                if self.clock() >= parsed(call['expires_at']):
                    break
                try:
                    from .push import PushSubscription
                    subscription=PushSubscription.model_validate(item['subscription']).model_dump()
                    self.push.send(subscription)
                    call['push_status']='accepted_by_push_service'
                except Exception as exc:
                    status=getattr(getattr(exc,'response',None),'status_code',None)
                    if status in {404,410}:
                        self.store.delete(profile,'push',item['id'])
                    call['push_status']='delivery_failed'
                latest=self.store.get(profile,'call',call['id'])
                if latest:
                    latest['push_status']=call['push_status']
                    self.update_call(profile,latest,status=latest['status'])

    def state(self, profile):
        prefs = self.preferences(profile)
        scores = self.store.list(profile, 'stress', limit=180) if prefs.monitoring_enabled else []
        current = scores[0] if scores else None
        if current and current.get('measured_at') and self.clock()-parsed(current['measured_at'])>timedelta(minutes=10):
            current = {**current,'score':None,'category':'Unavailable','confidence':0,'confidence_label':'Stale reading',
                       'limitations':['The last measurement is stale. No current stress estimate is available.']}
        calls = self.store.list(profile, 'call', limit=40)
        public_calls = [{k:v for k,v in c.items() if k!='turns'} for c in calls]
        return {'profile_id':profile,'preferences':prefs.model_dump(mode='json'),'stress':current,'stress_history':list(reversed(scores)),
                'calls':public_calls,'memories':self.store.list(profile,'memory',limit=100),
                'notices':self.store.list(profile,'notice',limit=5), 'signals':self.store.list(profile,'signal',limit=1),
                'monitor':{'running':bool(self.task and not self.task.done()),'last_tick_at':self.last_tick_at,'error':self.last_error},
                'capabilities':{'background_monitoring':'while FastAPI is running, independent of browser',
                                'backend':self.backend,
                                'incoming_calls':'in-app while the mentor page is open; missed calls persist',
                                'closed_browser_delivery':bool(self.push),'push_public_key':self.push.public_key if self.push else None,
                                'push_subscriptions':len(self.store.list(profile,'push',limit=3)),
                                'telephone_calls':False,'voice':'browser SpeechRecognition + SpeechSynthesis, where supported',
                                'audio_recording':False,'legacy_vitals_encrypted':False,'mentor_payloads_encrypted':True}}

    def mint_ticket(self, profile):
        token = opaque_token()
        self.tickets[token] = {'profile':profile,'expires':time.monotonic()+300}
        return token

    def redeem(self, ticket):
        item = self.tickets.pop(ticket, None)
        if not item or item['expires'] < time.monotonic():
            raise PermissionError('Connection link expired. Reopen AI Mentor from MindSync.')
        token, csrf = opaque_token(), opaque_token()
        self.sessions[token] = {**item,'expires':time.monotonic()+4*3600,'csrf':csrf}
        return token, self.sessions[token]

    def clear_data(self, profile):
        call_ids = [c['id'] for kind in ['call','conversation'] for c in self.store.list(profile,kind)]
        for kind in ['stress','signal','memory','call','conversation','notice','preferences','push']:
            self.store.delete(profile,kind)
        for call_id in call_ids:
            self.live_turns.pop(call_id,None)
        self.notify(profile)
