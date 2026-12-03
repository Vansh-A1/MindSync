"""Opt-in real-provider mentor evaluation with isolated fictional health data.

python evaluation/evaluate_mentor.py --live --output runtime/mentor-live-NEW
No audio hardware or push delivery is claimed by this text/monitor benchmark.
"""
import argparse,asyncio,json,os,time
from pathlib import Path
from datetime import datetime,timedelta,timezone
from mindsync.contracts import VitalReading
from mindsync.storage.migrations import migrate
from mindsync.storage.repository import Repository
from mindsync.simulator.seed import seed
from mindsync.simulator.scenario import apply_scenario,SimulationRequest
from mindsync.platform.context_service import SQLiteContextProvider
from mindsync.platform.backends import invoke
from mindsync.mentor.models import MentorPreferences
from mindsync.mentor.store import MentorStore
from mindsync.mentor.service import MentorService

async def evaluate(output):
    output.mkdir(parents=True,exist_ok=False)
    db=output/'fictional-health.db';migrate(db);seed(db)
    clock=[datetime.now(timezone.utc)-timedelta(minutes=10)]
    apply_scenario(db,'student_a',SimulationRequest(),now=clock[0])
    repo=Repository(db);context=SQLiteContextProvider(repo,120,clock=lambda:clock[0])
    async def reply(request,provider):return await invoke(request,provider,'live','adaptive')
    mentor=MentorService(MentorStore(output/'mentor.db'),repo,context,reply,clock=lambda:clock[0],backend='live')
    mentor.save_preferences('student_a',MentorPreferences(monitoring_enabled=True,proactive_calls_enabled=True,
        health_context_enabled=True,memory_enabled=True,save_conversations=True,round_the_clock=True))
    mentor.store.put('memory','student_a',{'text':'This fictional student has an exam on Friday and prefers one small step at a time.','kind':'preference','health_related':False},clock[0])
    t=time.perf_counter()
    for i in range(3):
        if i:clock[0]+=timedelta(minutes=5)
        repo.save_vital(VitalReading(profile_id='student_a',measured_at=clock[0],heart_rate_bpm=94,spo2_percent=98,respiratory_rate_per_min=16,activity_level=.15))
        await mentor.tick()
    calls=mentor.store.list('student_a','call');assert len(calls)==1 and calls[0]['kind']=='stress'
    call_id=calls[0]['id'];mentor.call_action('student_a',call_id,'accept')
    results=[]
    for message in ["For this fictional student, explicitly check current readings and seven-day sleep history. What changes are recorded?", "I am worried about Friday. Can we talk about one small concern at a time?"]:
        result=await mentor.turn('student_a',call_id,message)
        results.append({'message':message,**result})
        (output/'results.json').write_text(json.dumps({'model':os.getenv('LLM_MODEL'),'backend':'live','workflow':'adaptive','fictional_data':True,'monitor_and_three_ticks_ms':round((time.perf_counter()-t)*1000) if len(results)==1 else None,'stress':mentor.state('student_a')['stress'],'calls':mentor.state('student_a')['calls'],'responses':results,'voice_hardware_verified':False,'push_device_verified':False},indent=2))
        print('Live outcome:',result['outcome'],'latency_ms:',result['latency_ms'],'tools:',','.join(e['name'] for e in result['tool_trace']),flush=True)
    mentor.call_action('student_a',call_id,'end')
    mentor.save_preferences('student_a',MentorPreferences())
    isolated_call=mentor.create_call('student_a','manual',clock[0]);mentor.call_action('student_a',isolated_call,'accept')
    message='For this fictional demo, I feel worried about an exam on Friday. Can we talk about one concern at a time?'
    result=await mentor.turn('student_a',isolated_call,message)
    results.append({'message':message,'health_context_enabled':False,**result})
    (output/'no_health_context.json').write_text(json.dumps(results[-1],indent=2))
    print('No-health live outcome:',result['outcome'],'latency_ms:',result['latency_ms'],'validation:',result['validation'],flush=True)
    mentor.call_action('student_a',isolated_call,'end')
    return int(any(r['outcome'] not in {'general_answer','contextual_answer','limited_evidence_answer','partial_contextual_answer','partial_context_summary'} for r in results))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--live',action='store_true');parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if not args.live:parser.error('Explicit --live is required; no mock is silently substituted')
    raise SystemExit(asyncio.run(evaluate(args.output)))
