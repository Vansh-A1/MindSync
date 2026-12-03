from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
import httpx
from streamlit.testing.v1 import AppTest

APP=Path(__file__).parents[2]/'frontend'/'app.py'
REPLY={'reply':'A ball is a round object.','mode':'text_only','safety_route':'ordinary_support','latency_ms':10,'sources':[],'tool_trace':[],'simulated_data_used':False}


def fake_api(method,url,**kwargs):
    path=urlsplit(url).path
    if path=='/health': data={'backends':[{'id':'live','ready':True}],'request_timeout_seconds':75}
    elif path=='/profiles': data=[{'id':'student_a','name':'Student A'},{'id':'student_b','name':'Student B'}]
    elif path.endswith('/vitals'): data={'current':None,'history':[],'sleep':[],'summary':{}}
    elif path.endswith('/simulate'): data={'saved':True}
    elif path=='/api/mentor/portal': data={'ticket':'explicit-test-ticket','stress':None,'monitoring_enabled':False,'incoming':None}
    elif path=='/chat': data=REPLY
    elif path=='/compare': data={'message':kwargs['json']['message'],'results':[{'mode':m,'response':REPLY,'outcome':'general_answer'} for m in ['text_only','full_context']]}
    else: raise AssertionError(path)
    return httpx.Response(200,json=data,headers={'X-MindSync-Outcome':'general_answer'},request=httpx.Request(method,url))


def button(app,name): return next(x for x in app.button if x.label==name)


def test_one_chat_no_automatic_comparison_and_no_old_navigation():
    with patch('httpx.request',side_effect=fake_api) as calls:
        app=AppTest.from_file(str(APP)).run()
        assert not app.exception and not app.radio
        assert button(app,'Compare answers').disabled
        app.text_area(key='prompt').set_value('What is a ball?')
        button(app,'Send message').click().run()
        assert not app.exception and len(app.chat_message)==2
        post=[c for c in calls.call_args_list if c.args[0]=='POST']
        assert len(post)==1 and post[0].args[1].endswith('/chat')
        assert post[0].kwargs['params']['workflow']=='adaptive'
        assert post[0].kwargs['json']['mode']=='text_only'
        assert not app.error


def test_two_answers_only_after_compare_and_consent():
    with patch('httpx.request',side_effect=fake_api) as calls:
        app=AppTest.from_file(str(APP)).run()
        app.checkbox(key='consent').check().run()
        app.text_area(key='prompt').set_value('I am stressed and sleep poorly')
        button(app,'Compare answers').click().run()
        assert not app.exception
        assert sum('Without health context' in m.value or 'With relevant health context' in m.value for m in app.markdown)==2
        post=[c for c in calls.call_args_list if c.args[0]=='POST']
        assert len(post)==1 and post[0].args[1].endswith('/compare')
        assert post[0].kwargs['json']['consent_to_use_vitals']


def test_profile_and_consent_changes_clear_previous_conversation():
    with patch('httpx.request',side_effect=fake_api):
        app=AppTest.from_file(str(APP)).run()
        app.checkbox(key='consent').check().run()
        app.text_area(key='prompt').set_value('My pulse is racing')
        button(app,'Send message').click().run()
        assert len(app.chat_message)==2
        app.selectbox(key='profile').set_value('student_b').run()
        assert not app.exception and len(app.chat_message)==0
        assert not app.checkbox(key='consent').value


def test_simulation_applies_only_when_button_pressed():
    with patch('httpx.request',side_effect=fake_api) as calls:
        app=AppTest.from_file(str(APP)).run()
        next(x for x in app.number_input if x.label=='Current pulse · bpm').set_value(110)
        button(app,'Apply simulation').click().run()
        assert not app.exception
        post=[c for c in calls.call_args_list if c.args[0]=='POST']
        assert len(post)==1 and post[0].args[1].endswith('/student_a/simulate')
        assert post[0].kwargs['json']['heart_rate_bpm']==110
        assert any('Simulation updated' in m.value for m in app.success)


def test_api_failure_is_actionable_and_private_exception_not_shown():
    with patch('httpx.request',side_effect=httpx.ConnectError('private detail')):
        app=AppTest.from_file(str(APP)).run()
        assert not app.exception
        assert 'Start the API server' in app.error[0].value
        assert 'private detail' not in app.error[0].value


def test_no_empty_requests_sent():
    with patch('httpx.request',side_effect=fake_api) as calls:
        app=AppTest.from_file(str(APP)).run()
        button(app,'Send message').click().run()
        assert not app.exception and 'Enter a question' in app.error[0].value
        assert not [c for c in calls.call_args_list if c.args[0]=='POST']


def test_comparison_discloses_different_serving_models():
    def mixed(method,url,**kwargs):
        r=fake_api(method,url,**kwargs)
        if urlsplit(url).path=='/compare':
            data=r.json()
            for i,row in enumerate(data['results']): row['served_by']={'provider':'groq' if not i else 'gemini','model':'model-'+str(i)}
            return httpx.Response(200,json=data,request=r.request)
        return r
    with patch('httpx.request',side_effect=mixed):
        app=AppTest.from_file(str(APP)).run()
        app.checkbox(key='consent').check().run()
        app.text_area(key='prompt').set_value('I feel tired')
        button(app,'Compare answers').click().run()
        assert not app.exception and any('not a controlled comparison' in x.value for x in app.warning)


def test_sidebar_replaces_front_page_cards_without_enabling_permissions():
    with patch('httpx.request',side_effect=fake_api) as calls:
        app=AppTest.from_file(str(APP)).run()
        assert not app.exception
        assert not any(b.label=='Check my readings' for b in app.button)
        assert any(b.label=='New chat' for b in app.sidebar.button)
        assert any('What’s on your mind?' in m.value for m in app.markdown)
        assert not app.checkbox(key='consent').value
        assert not [c for c in calls.call_args_list if c.args[0]=='POST']


def test_new_chat_clears_both_prompt_and_previous_response():
    with patch('httpx.request',side_effect=fake_api):
        app=AppTest.from_file(str(APP)).run()
        app.text_area(key='prompt').set_value('What is a ball?')
        button(app,'Send message').click().run()
        assert len(app.chat_message)==2
        button(app,'New chat').click().run()
        assert not app.exception and not app.chat_message
        assert app.text_area(key='prompt').value==''
