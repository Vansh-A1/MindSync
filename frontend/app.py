"""MindSync: one conversation, an optional context comparison, and a simulator."""
import os
import uuid
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import urlparse
import altair as alt
import httpx
import pandas as pd
import streamlit as st

SUCCESS_OUTCOMES = {'general_answer','contextual_answer','limited_evidence_answer','partial_contextual_answer','partial_context_summary','context_permission_required','urgent_support','unscored_response'}


def api(method, path, **kwargs):
    base = os.getenv('MINDSYNC_API_URL', 'http://127.0.0.1:8000').rstrip('/')
    optional = kwargs.pop('_optional',False)
    try:
        timeout = st.session_state.get('request_timeout_seconds',75)
        response = httpx.request(method, base+path, timeout=2*timeout+15 if path.startswith('/compare') else timeout+10, **kwargs)
        if response.is_error:
            detail = response.json().get('detail','The request could not be completed')
            if not optional: st.error(detail if isinstance(detail,str) else 'Please check the entered values and try again.')
            return None
        data=response.json()
        if path.startswith('/chat'):
            data['runtime']={name:response.headers.get(f'X-MindSync-{name}','unknown') for name in ('Backend','Workflow','Outcome','Context-Decision')}
        return data
    except (httpx.HTTPError,ValueError):
        if not optional: st.error('Cannot reach MindSync. Start the API server, then refresh this page.')
        return None


def number(value, digits=1):
    if value is None: return '—'
    return f'{value:.{digits}f}'.rstrip('0').rstrip('.') if digits else str(value)


def timestamp(value):
    if not value: return 'No current sample'
    try: return datetime.fromisoformat(value.replace('Z','+00:00')).astimezone().strftime('%d %b, %H:%M')
    except ValueError: return 'Timestamp unavailable'


def reset_conversation():
    st.session_state['conversation']=[]
    st.session_state['comparison']=None
    st.session_state['session_id']=uuid.uuid4().hex


def change_profile():
    reset_conversation()
    st.session_state['consent']=False
    st.session_state.pop('prompt',None)


def new_conversation():
    reset_conversation()
    st.session_state['prompt']=''








def show_response(response, outcome=None):
    outcome=outcome or response.get('runtime',{}).get('Outcome','unscored_response')
    if response.get('safety_route')=='urgent_support':
        st.warning('Please seek human support now.')
    elif outcome not in SUCCESS_OUTCOMES and outcome!='context_permission_required':
        st.warning('The AI could not complete a verified answer. You can retry.')
    st.markdown(response['reply'])
    if response.get('simulated_data_used'):
        st.caption('Used relevant simulated readings. These are fictional demo data.')
    if response.get('sources'):
        with st.expander(f"Sources ({len(response['sources'])})"):
            for i,source in enumerate(response['sources'],1):
                st.markdown(f"**[{i}] {source['publisher']} — {source['title']}**")
                if urlparse(source['url']).scheme=='https': st.link_button('Read source',source['url'])
    if response.get('tool_trace'):
        with st.expander('What information was checked'):
            names={'search_guidance':'Verified guidance','get_current_vitals':'Current readings','analyze_vitals_history':'Seven-day history'}
            for event in response['tool_trace']:
                st.write(f"{names.get(event['name'],event['name'])} · {event['status']}")
                st.caption(event['summary'])


def sleep_chart(data):
    rows=data.get('sleep',[])
    if not rows: return
    chart=alt.Chart(pd.DataFrame(rows)).mark_bar(color='#a96949',cornerRadiusTopLeft=3,cornerRadiusTopRight=3).encode(
        x=alt.X('sleep_date:O',title=None,axis=alt.Axis(labelExpr="substring(datum.label, 8, 10)",labelAngle=0)),
        y=alt.Y('hours:Q',title='Sleep · hours',scale=alt.Scale(domain=[0,10])),
        tooltip=[alt.Tooltip('sleep_date:O',title='Date'),alt.Tooltip('hours:Q',title='Hours',format='.1f')]
    ).properties(height=135).configure(background='transparent').configure_view(stroke=None).configure_axis(gridColor='#e4dcd3',labelColor='#655d57',titleColor='#655d57')
    st.altair_chart(chart,width='stretch')




def simulator(profile, data):
    current=data.get('current') or {}
    summary=data.get('summary') or {}
    first,second=st.columns(2)
    for col,field,label,unit in [(first,'heart_rate_bpm','Pulse','bpm'),(second,'spo2_percent','Oxygen','%'),
                               (first,'respiratory_rate_per_min','Breathing','/ min'),(second,'activity_level','Activity','/ 1')]:
        col.metric(label,f"{number(current.get(field),2 if field=='activity_level' else 1)} {unit}")
    st.caption(f"Simulated · {timestamp(current.get('measured_at'))}")
    if not current: st.info('No fresh sample. Apply a simulation below to create one.')
    st.markdown('**Recent sleep**')
    st.caption(f"Earlier average {number(summary.get('earlier_sleep_avg_hours'))} h · Recent average {number(summary.get('recent_sleep_avg_hours'))} h")
    sleep_chart(data)
    with st.expander('Adjust simulated vitals',expanded=False):
        st.caption('Apply changes to this fictional profile’s current readings and seven-day history.')
        with st.form(f'simulator_{profile}',border=False):
            a,b=st.columns(2)
            pulse=a.number_input('Current pulse · bpm',min_value=20.0,max_value=250.0,value=float(current.get('heart_rate_bpm') or 94),step=1.0)
            oxygen=b.number_input('Oxygen · %',min_value=50.0,max_value=100.0,value=float(current.get('spo2_percent') or 98),step=.5)
            breathing=a.number_input('Breathing · per min',min_value=3.0,max_value=80.0,value=float(current.get('respiratory_rate_per_min') or 16),step=1.0)
            activity=b.number_input('Activity · 0 to 1',min_value=0.0,max_value=1.0,value=float(current['activity_level'] if current.get('activity_level') is not None else .15),step=.05)
            mean=st.number_input('Historical pulse average · bpm',min_value=30.0,max_value=220.0,value=round(float(summary.get('mean_heart_rate_bpm') or 76),1),step=1.0)
            earlier=a.number_input('Earlier sleep · hours',min_value=0.0,max_value=24.0,value=round(float(summary['earlier_sleep_avg_hours'] if summary.get('earlier_sleep_avg_hours') is not None else 7.2),1),step=.1)
            recent=b.number_input('Recent sleep · hours',min_value=0.0,max_value=24.0,value=round(float(summary['recent_sleep_avg_hours'] if summary.get('recent_sleep_avg_hours') is not None else 4.8),1),step=.1)
            quality=st.selectbox('Data availability',['complete','missing_current','incomplete'],format_func=lambda v:{'complete':'Complete','missing_current':'Missing current reading','incomplete':'Incomplete history'}[v])
            applied=st.form_submit_button('Apply simulation',width='stretch')
        if applied:
            result=api('POST',f'/profiles/{profile}/simulate',json={
                'heart_rate_bpm':pulse,'spo2_percent':oxygen,'respiratory_rate_per_min':breathing,'activity_level':activity,
                'historical_heart_rate_bpm':mean,'earlier_sleep_hours':earlier,'recent_sleep_hours':recent,'data_quality':quality})
            if result:
                st.session_state['simulation_saved']=True
                st.session_state['comparison']=None
                st.rerun()
    if st.session_state.pop('simulation_saved',False): st.success('Simulation updated. Your next question will use the new data when relevant.')


def comparison_results(result):
    st.divider()
    st.subheader('Same question. Two perspectives.')
    st.write(result['message'])
    rows=result.get('results',[])
    if len(rows)!=2:
        st.error('This server needs the two-response comparison update. Restart the API with the latest code.')
        return
    models={(row.get('served_by') or {}).get('model') for row in rows} - {None}
    if len(models)>1: st.warning('Different AI providers answered after a service failure, so this is not a controlled comparison.')
    if result.get('evidence_comparison_applicable') and not result.get('identical_rag_evidence'):
        st.warning('The retrieved evidence differed. This comparison does not isolate the effect of vitals.')
    for col,row,title,description in zip(st.columns(2,gap='large'),rows,
            ['Without health context','With relevant health context'],
            ['Your question and relevant guidance.','The same question and guidance, plus permitted current readings and history when useful.']):
        with col:
            st.markdown(f'### {title}')
            st.caption(description)
            if row.get('response'): show_response(row['response'],row.get('outcome'))
            else: st.error(row.get('error','This answer could not be completed.'))
            if row.get('served_by'): st.caption(f"AI: {row['served_by'].get('provider')} · {row['served_by'].get('model')}")
    st.caption('A general question should produce similar answers. More health context does not automatically mean a better answer.')


@st.fragment(run_every=60)
def mentor_nav(profile,label='AI Mentor'):
    portal=api('GET','/api/mentor/portal',params={'profile_id':profile},headers={'X-MindSync-Local-Client':'streamlit'},_optional=True)
    if portal:
        base=os.getenv('MINDSYNC_MENTOR_PUBLIC_URL')
        if not base:
            api_url=urlparse(os.getenv('MINDSYNC_API_URL','http://127.0.0.1:8000'))
            # Browser links must use the host the visitor opened, while server
            # requests keep their loopback URL and the protected pairing bridge.
            browser_host=urlparse('//'+st.context.headers.get('Host','')).hostname
            host=browser_host if api_url.hostname in {'127.0.0.1','localhost','::1'} and browser_host else api_url.hostname
            host='['+host+']' if ':' in host else host
            base=f'{api_url.scheme}://{host}'+(f':{api_url.port}' if api_url.port else '')+'/mentor'
        base=base.rstrip('/')
        st.link_button(label,base+'#ticket='+portal['ticket'],icon=':material/chat_bubble_outline:',width='stretch')


def main():
    st.set_page_config(page_title='MindSync',layout='wide',initial_sidebar_state='expanded')
    st.markdown('<style>'+Path(__file__).with_name('style.css').read_text()+'</style>',unsafe_allow_html=True)
    health=api('GET','/health')
    if not health: return
    st.session_state['request_timeout_seconds']=health.get('request_timeout_seconds',75)
    profiles=api('GET','/profiles')
    if not profiles: return
    if 'session_id' not in st.session_state: reset_conversation()
    backend=os.getenv('MINDSYNC_UI_BACKEND','live')
    configured=next((b for b in health.get('backends',[]) if b['id']==backend),{})
    ready=configured.get('ready',False)
    if backend!='live': st.warning('Offline test mode — these responses are not from a live AI model.')
    elif not ready: st.warning('Live AI is not configured. Set the provider environment variables and restart the API; the simulator still works.')
    labels={p['id']:p['name'] for p in profiles}
    with st.sidebar:
        st.markdown('<div class="ms-brand"><svg viewBox="0 0 32 32" aria-hidden="true"><path d="M27 17C29 8 21 3 13 5C4 7 2 16 6 23C9 28 14 29 19 27" /></svg><span>MindSync</span></div>',unsafe_allow_html=True)
        st.button('New chat',icon=':material/add:',on_click=new_conversation,width='stretch')
        profile=st.session_state.get('profile',next(iter(labels)))
        portal=api('GET','/api/mentor/portal',params={'profile_id':profile},headers={'X-MindSync-Local-Client':'streamlit'},_optional=True)
        mentor_nav(profile)
        with st.popover('Vitals & history',icon=':material/vital_signs:',width='stretch'):
            profile=st.selectbox('Fictional profile',list(labels),format_func=labels.get,key='profile',on_change=change_profile)
            data=api('GET',f'/profiles/{profile}/vitals') or {}
            simulator(profile,data)
            score=(portal or {}).get('stress') or {}
            st.metric('Stress Level',f"{score['score']} / 100" if score.get('score') is not None else '—')
            st.caption((score.get('category') or 'Enable monitoring in AI Mentor')+' · illustrative estimate')
        with st.popover('Settings',icon=':material/more_horiz:',width='stretch'):
            st.checkbox('Use simulated health data when relevant',key='consent',on_change=reset_conversation)
            st.caption('Shares relevant current readings and history with the model.')
            mentor_nav(profile,'Personalization & mentor settings')
        if st.session_state.get('conversation'):
            st.markdown('**This chat**')
            for turn in st.session_state['conversation'][-6:]: st.caption(turn['question'][:65])
        st.caption(labels[profile]+' · Fictional profile')
    with st.container(key='workspace'):
        active=bool(st.session_state.get('conversation') or st.session_state.get('comparison'))
        if not active:
            st.markdown('<section class="ms-hero ms-hero--minimal"><h1>What’s on your mind?</h1><p>A little space to think things through.</p></section>',unsafe_allow_html=True)
        if st.session_state.get('comparison'):
            with st.container(key='comparison'):
                comparison_results(st.session_state['comparison'])
        elif st.session_state.get('conversation'):
            with st.container(key='conversation'):
                for turn in st.session_state['conversation'][-8:]:
                    with st.chat_message('user'): st.write(turn['question'])
                    with st.chat_message('assistant'): show_response(turn['answer'])
        with st.container(key='composer'):
            with st.form('question',border=False):
                message=st.text_area('Your message',label_visibility='collapsed',placeholder='Ask anything, or share what’s on your mind…',height=112,max_chars=10000,key='prompt')
                compare,send=st.columns([1.1,1],gap='small',vertical_alignment='center')
                compared=compare.form_submit_button('Compare answers',icon=':material/compare_arrows:',disabled=not ready or not st.session_state.get('consent',False))
                submitted=send.form_submit_button('Send message',icon=':material/arrow_forward:',type='primary',disabled=not ready,width='stretch')
        if submitted or compared:
            if not message.strip(): st.error('Enter a question first.')
            else:
                consent=st.session_state.get('consent',False)
                body={'session_id':st.session_state['session_id'],'profile_id':profile,'message':message.strip(),
                      'mode':'full_context' if consent else 'text_only','consent_to_use_vitals':consent}
                with st.spinner('Comparing two answers…' if compared else 'Thinking through your question…'):
                    answer=api('POST','/compare' if compared else '/chat',params={'backend':backend,'workflow':'adaptive'},json=body)
                if answer and compared: st.session_state['comparison']=answer
                elif answer:
                    st.session_state['comparison']=None
                    st.session_state['conversation'].append({'question':message.strip(),'answer':answer})
                if answer: st.rerun()
    with st.container(key='footer'):
        st.caption('A wellbeing prototype. Fictional demo readings. Support, without diagnosis.')


if __name__=='__main__': main()
