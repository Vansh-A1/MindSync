import json
from types import SimpleNamespace
import httpx
import pytest
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from agent_fixtures import request, service
from fake_context_provider import FakeContextProvider
from test_grounded_generation import NaturalModel
from mindsync.ai.comparison import WellbeingCheckIn
from mindsync.ai.model import ModelSettings, ProviderError, create_model
from mindsync.ai.gemini import GeminiChatModel


class BaselineModel(NaturalModel):
    async def afinalize(self, messages, schema):
        self.calls.append((messages[0].content, json.loads(messages[-1].content), schema))
        return AIMessage(content=json.dumps({'reply': 'Exam worries sound difficult. What feels most pressing right now?'}))


@pytest.mark.asyncio
async def test_question_only_never_calls_retrieval_or_context(monkeypatch):
    monkeypatch.setenv('AGENT_COMPARISON_DESIGN', 'query_baseline')
    def forbidden(*args, **kwargs):
        raise AssertionError('No retrieval in A')
    model, provider = BaselineModel(), FakeContextProvider()
    req = request(consent=True, message='Can I try a grounding exercise?')
    req.self_report = WellbeingCheckIn(stress_level=9)
    result = await service(workflow='guided', lookup=forbidden).run_core(req, provider, model=model)
    assert model.calls[0][1] == {'user_message': req.message}
    assert not provider.calls
    assert not result['output']['sources'] and not result['output']['tool_trace']
    assert result['diagnostics']['generation_outcome'] == 'text_baseline'


@pytest.mark.asyncio
async def test_bc_evidence_matches_but_only_c_receives_both_current_and_history(monkeypatch):
    monkeypatch.setenv('AGENT_COMPARISON_DESIGN', 'query_baseline')
    packets=[]
    for mode in ('current_vitals','full_context'):
        model=NaturalModel()
        req=request(mode=mode,consent=True)
        req.self_report=WellbeingCheckIn(stress_level=8,mood=2,energy=2)
        await service(workflow='guided').run_core(req,FakeContextProvider(),model=model)
        packets.append(model.calls[0][1])
    assert packets[0]['evidence'] == packets[1]['evidence']
    assert list(packets[0]['context']) == ['get_current_vitals']
    assert set(packets[1]['context']) == {'get_current_vitals','analyze_vitals_history'}
    assert packets[1]['context']['get_current_vitals']['heart_rate_bpm']==94
    assert packets[1]['context']['analyze_vitals_history']['mean_heart_rate_bpm']==76
    assert packets[1]['context']['get_current_vitals']['simulated'] is True
    assert packets[1]['self_report']=={'origin':'self_reported','stress_level':8,'mood':2,'energy':2}
    assert 'pulse_comparison' in packets[1]['available_observations']
    assert 'pulse_comparison' not in packets[0]['available_observations']


@pytest.mark.asyncio
async def test_no_consent_excludes_ratings_current_and_history():
    req=request(mode='full_context',consent=False)
    req.self_report=WellbeingCheckIn(stress_level=10)
    model=NaturalModel()
    await service(workflow='guided').run_core(req,FakeContextProvider(),model=model)
    packet=model.calls[0][1]
    assert not packet['context'] and packet['self_report'] is None


@pytest.mark.asyncio
async def test_selected_comparisons_render_actual_values_and_provenance():
    req=request(mode='full_context',consent=True)
    req.self_report=WellbeingCheckIn(stress_level=8)
    model=NaturalModel(lambda d:d.update(context_observations=['pulse_comparison','sleep_comparison','self_report']))
    result=await service(workflow='guided').run_core(req,FakeContextProvider(),model=model)
    text=result['output']['reply']
    assert '94.0 BPM' in text and '76.0 BPM' in text and '7.20 to 4.80 hours' in text
    assert 'simulated' in text and 'self-reported' in text and '8/10' in text


def test_configuration_allows_only_official_endpoints(monkeypatch):
    monkeypatch.setenv('MOCK_LLM','false')
    monkeypatch.setenv('LLM_API_KEY','test-credential')
    monkeypatch.setenv('LLM_MODEL','gemini-3.8-flash')
    monkeypatch.setenv('LLM_BASE_URL','https://generativelanguage.googleapis.com/v1beta')
    settings=ModelSettings.from_env()
    assert settings.public()['provider']=='gemini'
    assert 'test-credential' not in repr(settings) and 'test-credential' not in str(settings.public())
    assert isinstance(create_model(settings,workflow='guided'),GeminiChatModel)
    with pytest.raises(ProviderError,match='gemini_requires_guided_workflow'):
        create_model(settings,workflow='autonomous')
    monkeypatch.setenv('LLM_BASE_URL','https://generativelanguage.googleapis.com.evil.invalid/v1beta')
    with pytest.raises(ProviderError,match='unsupported_provider_endpoint'):
        ModelSettings.from_env()


@pytest.mark.asyncio
async def test_gemini_sends_system_query_schema_and_excludes_thought_parts():
    seen=[]
    def handle(req):
        seen.append(json.loads(req.content))
        assert req.headers['x-goog-api-key']=='test-credential'
        assert 'test-credential' not in req.content.decode()
        return httpx.Response(200,json={'candidates':[{'finishReason':'STOP','content':{'parts':[
            {'thought':True,'text':'private reasoning'}, {'text':'{"reply":"Hello"}'}]}}]})
    model=GeminiChatModel(ModelSettings(False,'gemini-3.8-flash','https://generativelanguage.googleapis.com/v1beta','test-credential'),transport=httpx.MockTransport(handle))
    result=await model.afinalize([SystemMessage(content='Instructions'),HumanMessage(content='User question')],{'type':'object'})
    assert result.content=='{"reply":"Hello"}'
    assert seen[0]['systemInstruction']['parts'][0]['text']=='Instructions'
    assert seen[0]['contents'][0]['parts'][0]['text']=='User question'
    assert seen[0]['generationConfig']['responseJsonSchema']=={'type':'object'}


@pytest.mark.asyncio
@pytest.mark.parametrize('status,code',[(400,'model_or_tool_schema_rejected'),(403,'authentication_failed'),(429,'rate_limited'),(500,'provider_failure')])
async def test_gemini_failure_is_explicit_and_sanitized(status,code):
    model=GeminiChatModel(ModelSettings(False,'gemini-3.8-flash','https://generativelanguage.googleapis.com/v1beta','test-credential'),transport=httpx.MockTransport(lambda r:httpx.Response(status,json={'error':{'message':'secret provider content'}})))
    with pytest.raises(ProviderError,match=code) as error:
        await model.afinalize([HumanMessage(content='hello')],{'type':'object'})
    assert 'secret' not in str(error.value)


@pytest.mark.parametrize('data',[{'stress_level':11},{'stress_level':True},{'energy':0},{'mood':6},{'diagnosis':'anxiety'}])
def test_checkin_validation(data):
    with pytest.raises(ValueError):WellbeingCheckIn(**data)


@pytest.mark.asyncio
async def test_public_contract_adapter_preserves_validated_optional_ratings(monkeypatch):
    from mindsync.ai import agent
    from mindsync.ai.comparison import WellbeingRequest
    model=NaturalModel(lambda d:d.update(context_observations=['self_report']))
    monkeypatch.setattr(agent,'create_model',lambda **kwargs:model)
    monkeypatch.setattr(agent,'service_for_current_loop',lambda:service(workflow='guided'))
    req=WellbeingRequest(session_id='shared',profile_id='student_a',message='I am stressed about exams and sleeping poorly',mode='full_context',consent_to_use_vitals=True,self_report=WellbeingCheckIn(stress_level=8))
    result=await agent.run_agent(req,FakeContextProvider())
    assert 'stress 8/10' in result.reply
    assert model.calls[0][1]['self_report']['origin']=='self_reported'


@pytest.mark.asyncio
async def test_valid_exact_quote_can_use_relevance_of_full_selected_passage():
    # The exact action sentence need not repeat the user's stress/sleep keywords.
    from mindsync.ai.tools import EvidenceCatalog
    from mindsync.rag.schemas import EvidenceChunk
    passage=EvidenceCatalog().passages['nhs-thoughts:970af26ff3dc53d70215']
    quote='If you can learn to take a step back and challenge unhelpful thoughts by thinking about what evidence really exists to support them, over time you can succeed in changing them into more positive ones.'
    def mutate(d):
        d['guidance']=[{'text':'When stress affects sleep, you could step back and challenge unhelpful thoughts by considering the evidence.', 'citations':[{'chunk_id':passage.chunk_id,'quote':quote}]}]
    result=await service(workflow='guided',lookup=lambda q,top_k:[EvidenceChunk(**passage.model_dump(),score=.01,method='hybrid')]).run_core(request(),FakeContextProvider(),model=NaturalModel(mutate))
    assert result['diagnostics']['generation_outcome']=='grounded_generation'


@pytest.mark.asyncio
async def test_bad_baseline_cannot_claim_sensor_access(monkeypatch):
    monkeypatch.setenv('AGENT_COMPARISON_DESIGN','query_baseline')
    class Bad(BaselineModel):
        async def afinalize(self,*args):return AIMessage(content='{"reply":"Your heart rate is normal."}')
    result=await service(workflow='guided').run_core(request(),FakeContextProvider(),model=Bad())
    assert result['diagnostics']['terminal_reason']=='final_validation_failed'


@pytest.mark.asyncio
async def test_gemini_retries_transient_overload_once_and_records_attempts(monkeypatch):
    from unittest.mock import AsyncMock
    calls=[]
    def handle(r):
        calls.append(1)
        if len(calls)==1:return httpx.Response(503,json={'error':{}})
        return httpx.Response(200,json={'candidates':[{'finishReason':'STOP','content':{'parts':[{'text':'{"reply":"Hello"}'}]}}]})
    monkeypatch.setattr('mindsync.ai.gemini.asyncio.sleep',AsyncMock())
    model=GeminiChatModel(ModelSettings(False,'gemini-3-flash-preview','https://generativelanguage.googleapis.com/v1beta','test-credential'),transport=httpx.MockTransport(handle))
    assert (await model.afinalize([HumanMessage(content='hello')],{'type':'object'})).content
    assert len(calls)==2 and model.last_provider_attempts[0]['error']=='provider_overloaded'
    assert model.last_provider_attempts[-1]['status']=='ok'


@pytest.mark.asyncio
async def test_gemini_persistent_timeout_never_becomes_mock_or_unbounded_retry(monkeypatch):
    from unittest.mock import AsyncMock
    model=GeminiChatModel(ModelSettings(False,'gemini-3-flash-preview','https://generativelanguage.googleapis.com/v1beta','test-credential'))
    model._invoke_once=AsyncMock(side_effect=ProviderError('provider_timeout'))
    monkeypatch.setattr('mindsync.ai.gemini.asyncio.sleep',AsyncMock())
    with pytest.raises(ProviderError,match='provider_timeout'):
        await model.afinalize([HumanMessage(content='hello')],{'type':'object'})
    assert model._invoke_once.await_count==2
