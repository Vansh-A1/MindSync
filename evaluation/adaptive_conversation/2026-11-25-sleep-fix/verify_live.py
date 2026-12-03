"""Opt-in live checks in a disposable fictional app, never the working profile."""
import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from mindsync.config import Settings
from mindsync.mentor.models import MentorPreferences
from mindsync.platform.api import create_app
from mindsync.simulator.scenario import SimulationRequest, apply_scenario


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    if not args.live:parser.error('Explicit --live is required')
    output=Path(__file__).parent/'isolated-live.json'
    if output.exists():parser.error('Preserve prior results; choose a fresh result path')
    results=[]
    with tempfile.TemporaryDirectory(prefix='mindsync-sleep-live-') as temporary:
        app=create_app(Settings(db_path=Path(temporary)/'health.db',agent='live',workflow='adaptive',agent_timeout_seconds=100))
        with TestClient(app) as client:
            apply_scenario(app.state.settings.db_path,'student_a',SimulationRequest(),now=datetime.now(timezone.utc))
            ticket=client.get('/api/mentor/portal',params={'profile_id':'student_a'},headers={'X-MindSync-Local-Client':'streamlit'}).json()['ticket']
            csrf=client.post('/api/mentor/connect',json={'ticket':ticket}).json()['csrf']
            headers={'X-MindSync-CSRF':csrf}
            questions=[
                ('permission_off','how is my sleep cycle lately',False),
                ('sleep_review','how is my sleep cycle lately',True),
                ('current_and_sleep','Check my current vitals and sleep history. What changes are recorded?',True),
                ('current_pulse','How is my heart rate today?',True),
                ('general','What is a ball?',True),
            ]
            readings=client.get('/profiles/student_a/vitals').json()
            for name,question,consent in questions:
                client.put('/api/mentor/preferences',headers=headers,json=MentorPreferences(health_context_enabled=consent).model_dump(mode='json')).raise_for_status()
                response=client.post('/api/mentor/chat',headers=headers,json={'message':question})
                body=response.json()
                tools=[event['name'] for event in body.get('tool_trace',[])]
                reply=body.get('reply','')
                ordinary=body.get('outcome') in {'general_answer','contextual_answer','limited_evidence_answer','partial_contextual_answer','partial_context_summary'}
                checks={'http_ok':response.status_code==200}
                if name=='permission_off':
                    checks.update(permission_explained=body.get('outcome')=='context_permission_required',no_tools=not tools,settings_control_named='Use health data in chat and voice' in reply)
                elif name=='sleep_review':
                    checks.update(real_answer=ordinary,history_read='analyze_vitals_history' in tools,no_current_access='get_current_vitals' not in tools,
                                  earlier_sleep_used=f"{readings['summary']['earlier_sleep_avg_hours']:g}" in reply,
                                  recent_sleep_used=f"{readings['summary']['recent_sleep_avg_hours']:g}" in reply)
                elif name=='current_and_sleep':
                    checks.update(real_answer=ordinary,current_read='get_current_vitals' in tools,history_read='analyze_vitals_history' in tools,
                                  current_used=f"{readings['current']['heart_rate_bpm']:g}" in reply,
                                  recent_sleep_used=f"{readings['summary']['recent_sleep_avg_hours']:g}" in reply)
                elif name=='current_pulse':
                    checks.update(real_answer=ordinary,current_used=f"{readings['current']['heart_rate_bpm']:g}" in reply,
                                  no_history_access='analyze_vitals_history' not in tools)
                else:checks.update(real_answer=ordinary,no_tools=not tools,no_health_values='hours' not in reply and 'bpm' not in reply)
                row={'case':name,'question':question,'consent':consent,'response':body,'checks':checks,'passed':all(checks.values())}
                results.append(row)
                output.write_text(json.dumps({'live':True,'mock':False,'isolated_fictional_data':True,'model':os.getenv('LLM_MODEL'),
                    'readings':readings,'cases':results,'working_profile_permissions_changed':False},indent=2))
                print(name,body.get('outcome'),checks,flush=True)
                print(reply,flush=True)
    return int(any(not case['passed'] for case in results))


if __name__=='__main__':raise SystemExit(main())
