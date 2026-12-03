import importlib.util
from pathlib import Path
import sys
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'deployment'))
from cloud_runtime import child_environment


def test_hosted_environment_does_not_inherit_mock_or_advanced_rag(monkeypatch, tmp_path):
    monkeypatch.setenv('MOCK_LLM', 'true')
    monkeypatch.setenv('RAG_RERANK_ENABLED', 'true')
    monkeypatch.setenv('LLM_API_KEY', 'unselected-key')
    env = child_environment(tmp_path, {})
    assert env['MINDSYNC_AGENT'] == 'local'
    assert env['MOCK_LLM'] == 'false'
    assert 'LLM_API_KEY' not in env
    assert 'RAG_RERANK_ENABLED' not in env
    assert env['MINDSYNC_DB_PATH'] == str(tmp_path/'runtime/mindsync.db')
    assert env['AGENT_WORKFLOW'] == 'guided'


def test_live_configuration_is_explicit(tmp_path):
    env = child_environment(tmp_path, {'LLM_API_KEY': 'test-only'}, 18001)
    assert env['LLM_API_KEY'] == 'test-only'
    assert env['MINDSYNC_AGENT'] == 'live'
    assert env['LLM_MODEL'] == 'openai/gpt-oss-20b'
    assert env['MINDSYNC_API_URL'] == 'http://127.0.0.1:18001'


def test_missing_access_code_does_not_start_services(monkeypatch):
    monkeypatch.delenv('MINDSYNC_DEMO_PASSWORD', raising=False)
    app = AppTest.from_file(str(ROOT/'deployment/streamlit_app.py')).run()
    assert not app.exception
    assert 'Presenter setup required' in app.error[0].value
    assert not app.text_input


def test_wrong_access_code_is_rejected(monkeypatch):
    monkeypatch.setenv('MINDSYNC_DEMO_PASSWORD', 'presenter-only')
    app = AppTest.from_file(str(ROOT/'deployment/streamlit_app.py')).run()
    assert not app.exception
    app.text_input[0].set_value('wrong')
    app.button[0].click().run()
    assert 'Access code not recognized' in app.error[0].value
    assert not app.selectbox


def test_correct_access_code_reaches_runtime_without_exposing_password(monkeypatch):
    import cloud_runtime
    calls=[]
    class BrokenRuntime:
        def __init__(self,*args,**kwargs):
            calls.append(True)
            raise RuntimeError('test-only failure')
    monkeypatch.setattr(cloud_runtime,'CloudRuntime',BrokenRuntime)
    monkeypatch.setenv('MINDSYNC_DEMO_PASSWORD','presenter-only')
    app=AppTest.from_file(str(ROOT/'deployment/streamlit_app.py')).run()
    app.text_input[0].set_value('presenter-only')
    app.button[0].click().run()
    assert calls
    assert not app.exception
    assert 'Hosted startup failed' in app.error[0].value
    assert 'presenter-only' not in app.error[0].value
