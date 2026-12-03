import json
import pytest
from langchain_core.messages import AIMessage

from agent_fixtures import request, service
from fake_context_provider import FakeContextProvider
from mindsync.ai.model import GuidedMockModel, ModelSettings, ProviderError


class NaturalModel(GuidedMockModel):
    configuration = {**GuidedMockModel.configuration, "response_style": "generative"}

    def __init__(self, mutate=None, error=None):
        self.calls = []
        self.mutate, self.error = mutate, error

    async def afinalize(self, messages, schema):
        packet = json.loads(messages[-1].content)
        self.calls.append((messages[0].content, packet, schema))
        if self.error:
            raise ProviderError(self.error)
        ids = packet['eligible_citation_ids']
        draft = {
            'acknowledgement': 'Exam worries and poor sleep sound difficult to juggle.',
            'guidance': [{
                'text': 'You could give sleep a regular place in your routine and keep to a consistent schedule.',
                'citations': [{'chunk_id': ids[0], 'quote': 'Make sleep a priority . Stick to a schedule, and make sure you’re getting enough sleep.'}],
            }] if ids else [],
            'context_observations': ['sleep_comparison'] if 'sleep_comparison' in packet['available_observations'] else [],
            'exercise_id': None,
            'follow_up': 'What feels most difficult about winding down right now?',
        }
        if self.mutate:
            self.mutate(draft)
        return AIMessage(content=json.dumps(draft))


@pytest.mark.asyncio
async def test_natural_prose_is_generated_with_exact_source_identity_not_quote_pasting():
    model = NaturalModel()
    result = await service(workflow='guided').run_core(request(), FakeContextProvider(), model=model)
    assert result['diagnostics']['generation_outcome'] == 'grounded_generation'
    reply = result['output']['reply']
    assert 'regular place in your routine' in reply
    assert 'NIMH guidance' not in reply
    assert '[1]' in reply and len(result['output']['sources']) == 1
    packet = model.calls[0][1]
    assert packet['user_message'] == request().message
    assert packet['evidence'][packet['eligible_citation_ids'][0]]['text']
    assert 'sentences' not in next(iter(packet['evidence'].values()))


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,consent,keys,mode_name', [
    ('text_only', True, [], 'MODE A'),
    ('current_vitals', True, ['get_current_vitals'], 'MODE B'),
    ('full_context', True, ['get_current_vitals','analyze_vitals_history'], 'MODE C'),
    ('full_context', False, [], 'MODE C'),
])
async def test_distinct_system_prompts_and_python_context_permissions(mode, consent, keys, mode_name):
    model, provider = NaturalModel(), FakeContextProvider()
    result = await service(workflow='guided').run_core(request(mode=mode, consent=consent),provider, model=model)
    prompt, packet, schema = model.calls[0]
    assert mode_name in prompt
    assert list(packet['context']) == keys
    assert len(provider.calls) == len(keys)
    assert 'profile_id' not in json.dumps(packet)
    assert 'session_id' not in json.dumps(packet)
    if not consent:
        assert 'CONSENT IS OFF' in prompt
        assert not packet['available_observations']
    if mode == 'full_context' and consent:
        assert '7.20 to 4.80 hours' in result['output']['reply']
    else:
        assert '4.80' not in result['output']['reply']


@pytest.mark.asyncio
async def test_same_query_has_same_rag_evidence_in_all_three_modes():
    packets=[]
    for mode in ['text_only','current_vitals','full_context']:
        model=NaturalModel()
        await service(workflow='guided').run_core(request(mode=mode,consent=True),FakeContextProvider(),model=model)
        packets.append(model.calls[0][1]['evidence'])
    assert packets[0] == packets[1] == packets[2]


@pytest.mark.asyncio
@pytest.mark.parametrize('mutate', [
    lambda d: d['guidance'][0]['citations'][0].update(chunk_id='invented'),
    lambda d: d['guidance'][0]['citations'][0].update(quote='A fabricated support quotation.'),
    lambda d: d['guidance'][0].update(citations=[]),
    lambda d: d['guidance'][0].update(text='You have an anxiety disorder.'),
    lambda d: d['guidance'][0].update(text='Sleep for 99 hours and your pulse will improve.'),
    lambda d: d['guidance'][0].update(text='Sleep for seven hours.'),
    lambda d: d['guidance'][0].update(text='Take melatonin for sleep.'),
    lambda d: d['guidance'][0].update(text='This sleep schedule cures anxiety.'),
    lambda d: d['guidance'][0].update(text='Build a blockchain with distributed ledgers.'),
    lambda d: d.update(acknowledgement='Try medication for sleep.'),
    lambda d: d.update(context_observations=['sleep_comparison']),
    lambda d: d.update(exercise_id='grounding'),
])
async def test_invalid_citations_claims_numbers_and_unauthorized_context_fail_closed(mutate):
    result=await service(workflow='guided').run_core(request(),FakeContextProvider(),model=NaturalModel(mutate))
    assert result['diagnostics']['terminal_reason']=='final_validation_failed'
    assert not result['output']['sources']
    assert '99' not in result['output']['reply']


@pytest.mark.asyncio
async def test_no_evidence_does_not_become_invented_guidance():
    model=NaturalModel()
    result=await service(workflow='guided',lookup=lambda q,top_k:[]).run_core(request(),FakeContextProvider(),model=model)
    assert result['diagnostics']['generation_outcome']=='no_evidence'
    assert not result['output']['sources']
    assert model.calls[0][2]['properties']['guidance']['maxItems']==0


@pytest.mark.asyncio
async def test_missing_stale_data_never_enters_observation_options():
    model=NaturalModel()
    result=await service(workflow='guided').run_core(request(mode='full_context',consent=True,profile='student_c'),FakeContextProvider(),model=model)
    assert not model.calls[0][1]['available_observations']
    assert 'stale' in result['output']['reply']
    assert '4.80' not in result['output']['reply']


@pytest.mark.asyncio
async def test_rate_limit_does_not_switch_to_mock_or_extractive_answer():
    result=await service(workflow='guided').run_core(request(),FakeContextProvider(),model=NaturalModel(error='rate_limited'))
    assert result['diagnostics']['terminal_reason']=='rate_limited'
    assert not result['output']['sources']
    assert len(result['output']['tool_trace'])==1


@pytest.mark.asyncio
async def test_unsupported_added_action_is_withheld_without_attaching_its_source():
    def mutate(draft):
        # This particular source has no grounding activity.
        draft['guidance'][0]['text'] = 'A grounding activity can help with sleep.'
    result=await service(workflow='guided').run_core(request(),FakeContextProvider(),model=NaturalModel(mutate))
    assert result['diagnostics']['rejected_selections'] == [{'paragraph':0,'reason':'unsupported_action'}]
    assert not result['output']['sources']
    assert 'grounding activity' not in result['output']['reply']


@pytest.mark.asyncio
async def test_follow_up_cannot_smuggle_in_unsupported_advice():
    model=NaturalModel(lambda d:d.update(follow_up='Would you like to explore grounding techniques that might help?'))
    result=await service(workflow='guided').run_core(request(),FakeContextProvider(),model=model)
    assert result['diagnostics']['generation_outcome']=='grounded_generation'
    assert 'grounding techniques' not in result['output']['reply']
    assert {'field':'follow_up','reason':'unsupported_follow_up'} in result['diagnostics']['rejected_selections']


@pytest.mark.asyncio
async def test_urgent_bypasses_generation():
    model=NaturalModel()
    result=await service(workflow='guided').run_core(request(message='I cannot stay safe'),FakeContextProvider(),model=model)
    assert result['diagnostics']['terminal_reason']=='urgent_support'
    assert not model.calls


def test_style_configuration_and_session_isolation(monkeypatch):
    monkeypatch.setenv('LLM_API_KEY','unit-test-not-a-real-key')
    monkeypatch.setenv('LLM_MODEL','openai/gpt-oss-20b')
    monkeypatch.setenv('MOCK_LLM','false')
    monkeypatch.delenv('AGENT_RESPONSE_STYLE',raising=False)
    assert ModelSettings.from_env().response_style=='generative'
    monkeypatch.setenv('AGENT_RESPONSE_STYLE','extractive')
    assert ModelSettings.from_env().response_style=='extractive'
    s=service(workflow='guided')
    assert s.thread_key(request(),NaturalModel()) != s.thread_key(request(),GuidedMockModel())


@pytest.mark.asyncio
@pytest.mark.parametrize('delay,retry', [('0',True),('90',False),('NaN',False),('',False)])
async def test_rate_limit_retry_is_bounded_and_honors_provider_header(delay,retry,monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from mindsync.ai.model import GroqChatModel
    class RateLimit(Exception):
        status_code=429
        response=SimpleNamespace(headers={'retry-after':delay})
    class Client:
        calls=0
        async def ainvoke(self,*args,**kwargs):
            self.calls+=1
            if self.calls==1:raise RateLimit()
            return AIMessage(content='{}')
    pause=AsyncMock()
    monkeypatch.setattr('mindsync.ai.model.asyncio.sleep',pause)
    client=Client()
    model=GroqChatModel(ModelSettings(False,'fixture','https://api.groq.com/openai/v1'),client=client)
    if retry:
        await model.ainvoke([],[])
        assert client.calls==2 and pause.await_count==1
        assert model.last_provider_attempts[0]['error']=='rate_limited'
    else:
        with pytest.raises(ProviderError,match='rate_limited'):
            await model.ainvoke([],[])
        assert client.calls==1 and pause.await_count==0


@pytest.mark.asyncio
async def test_persistent_rate_limit_never_retries_indefinitely(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from mindsync.ai.model import GroqChatModel
    class RateLimit(Exception):
        status_code=429
        response=SimpleNamespace(headers={'retry-after':'0'})
    client=SimpleNamespace(ainvoke=AsyncMock(side_effect=RateLimit()))
    monkeypatch.setattr('mindsync.ai.model.asyncio.sleep',AsyncMock())
    model=GroqChatModel(ModelSettings(False,'fixture','https://api.groq.com/openai/v1'),client=client)
    with pytest.raises(ProviderError,match='rate_limited'):
        await model.ainvoke([],[])
    assert client.ainvoke.await_count==2
