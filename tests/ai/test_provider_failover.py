import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent_fixtures import request, service
from fake_context_provider import FakeContextProvider
from test_grounded_generation import NaturalModel
from mindsync.ai.failover import FailoverChatModel, ProviderCooldowns
from mindsync.ai.gemini import GeminiChatModel
from mindsync.ai.model import ModelSettings, ProviderError, create_model

PRIMARY = ModelSettings(False, 'openai/gpt-oss-20b', 'https://api.groq.com/openai/v1', 'test-primary')
SECONDARY = ModelSettings(False, 'gemini-3-flash-preview', 'https://generativelanguage.googleapis.com/v1beta', 'test-secondary')


def chain(first, second, *, cooldowns=None, primary=PRIMARY):
    built = []
    def factory(settings):
        built.append(settings)
        return first if settings.provider == 'groq' else second
    model = FailoverChatModel(primary, SECONDARY, factory=factory, cooldowns=cooldowns or ProviderCooldowns())
    return model, built


def fake(result=None, error=None):
    return SimpleNamespace(afinalize=AsyncMock(return_value=result or AIMessage(content='{}'), side_effect=error))


@pytest.mark.asyncio
async def test_primary_success_never_contacts_secondary():
    first, second = fake(), fake()
    model, built = chain(first, second)
    before = model.configuration
    await model.afinalize([], {})
    second.afinalize.assert_not_called()
    assert model.served_by == {'provider': 'groq', 'model': PRIMARY.model}
    assert model.configuration == before
    assert built[0].max_attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('code', ['rate_limited', 'provider_timeout', 'provider_overloaded', 'network_failure', 'provider_failure'])
async def test_availability_fallback_keeps_messages_schema_and_provider_trace(code):
    first, second = fake(error=ProviderError(code)), fake()
    model, _ = chain(first, second)
    messages, schema = [HumanMessage(content='permitted packet')], {'type': 'object'}
    await model.afinalize(messages, schema)
    first.afinalize.assert_awaited_once_with(messages, schema)
    second.afinalize.assert_awaited_once_with(messages, schema)
    assert [x['status'] for x in model.last_provider_attempts] == ['error', 'ok']
    assert model.served_by['provider'] == 'gemini'
    assert model.last_provider_attempts[-1]['fallback']
    assert 'test-primary' not in json.dumps(model.configuration)
    assert 'test-secondary' not in json.dumps(model.last_provider_attempts)


@pytest.mark.asyncio
@pytest.mark.parametrize('code', ['authentication_failed', 'provider_content_blocked', 'invalid_structured_generation', 'model_or_tool_schema_rejected'])
async def test_validation_safety_and_configuration_errors_never_switch_provider(code):
    first, second = fake(error=ProviderError(code)), fake()
    model, _ = chain(first, second)
    with pytest.raises(ProviderError, match=code):
        await model.afinalize([], {})
    second.afinalize.assert_not_called()


@pytest.mark.asyncio
async def test_both_limited_stay_explicit_and_repeated_requests_respect_cooldown():
    first = fake(error=ProviderError('rate_limited', retry_after_seconds=3600))
    second = fake(error=ProviderError('rate_limited'))
    clock = [100]
    cooldowns = ProviderCooldowns(clock=lambda: clock[0])
    for _ in range(2):
        model, _ = chain(first, second, cooldowns=cooldowns)
        with pytest.raises(ProviderError, match='rate_limited'):
            await model.afinalize([], {})
        assert model.served_by is None
    assert first.afinalize.await_count == second.afinalize.await_count == 1
    assert all(x['status'] == 'skipped' for x in model.last_provider_attempts)
    clock[0] += 61
    model, _ = chain(first, fake(), cooldowns=cooldowns)
    await model.afinalize([], {})
    assert model.last_provider_attempts[0]['status'] == 'skipped'
    assert model.served_by['provider'] == 'gemini'


def test_cooldowns_are_credential_scoped_bounded_and_do_not_store_keys():
    ledger = ProviderCooldowns()
    ledger.record(PRIMARY, ProviderError('rate_limited'))
    assert ledger.remaining(replace(PRIMARY, api_key='different'))[0] == 0
    for i in range(150):
        ledger.record(replace(PRIMARY, api_key=str(i)), ProviderError('rate_limited'))
    assert len(ledger.entries) == 128
    assert 'test-primary' not in str(ledger.entries)


@pytest.mark.asyncio
async def test_primary_deadline_reserves_time_for_secondary():
    first, second = fake(error=asyncio.TimeoutError()), fake()
    model, built = chain(first, second)
    await model.afinalize([], {})
    assert built[0].timeout_seconds == PRIMARY.timeout_seconds / 2
    assert built[1].timeout_seconds <= PRIMARY.timeout_seconds


@pytest.mark.asyncio
async def test_cancellation_does_not_contact_second_provider():
    first, second = fake(error=asyncio.CancelledError()), fake()
    model, _ = chain(first, second)
    with pytest.raises(asyncio.CancelledError):
        await model.afinalize([], {})
    second.afinalize.assert_not_called()


@pytest.mark.asyncio
async def test_fallback_keeps_mode_permissions_and_citation_validation(monkeypatch):
    monkeypatch.setenv('AGENT_COMPARISON_DESIGN', 'query_baseline')
    packets = []
    for mode in ('text_only', 'current_vitals', 'full_context'):
        second = NaturalModel()
        if mode == 'text_only':
            second.afinalize = AsyncMock(return_value=AIMessage(content='{"reply":"Exams can feel difficult. What would help most right now?"}'))
        model, _ = chain(fake(error=ProviderError('rate_limited')), second)
        provider = FakeContextProvider()
        result = await service(workflow='guided').run_core(request(mode=mode, consent=True), provider, model=model)
        assert result['diagnostics']['served_by']['provider'] == 'gemini'
        assert result['diagnostics']['terminal_reason'] is None
        if mode == 'text_only':
            packet = json.loads(second.afinalize.call_args.args[0][-1].content)
            assert set(packet) == {'user_message'}
            assert not provider.calls and not result['output']['sources']
        else:
            packets.append(second.calls[0][1])
    assert packets[0]['evidence'] == packets[1]['evidence']
    assert set(packets[0]['context']) == {'get_current_vitals'}
    assert set(packets[1]['context']) == {'get_current_vitals', 'analyze_vitals_history'}


@pytest.mark.asyncio
async def test_fallback_invalid_citation_is_rejected_after_generation():
    def invalid(d):
        d['guidance'][0]['citations'][0]['chunk_id'] = 'invented'
    model, _ = chain(fake(error=ProviderError('rate_limited')), NaturalModel(invalid))
    result = await service(workflow='guided').run_core(request(), FakeContextProvider(), model=model)
    assert result['diagnostics']['terminal_reason'] == 'final_validation_failed'
    assert not result['output']['sources']


def test_env_configuration_is_explicit_and_autonomous_stays_unchanged(monkeypatch):
    monkeypatch.setenv('MOCK_LLM', 'false')
    monkeypatch.setenv('LLM_FAILOVER_ENABLED', 'true')
    monkeypatch.setenv('FALLBACK_LLM_MODEL', SECONDARY.model)
    monkeypatch.setenv('FALLBACK_LLM_BASE_URL', SECONDARY.base_url)
    monkeypatch.setenv('FALLBACK_LLM_API_KEY', SECONDARY.api_key)
    assert isinstance(create_model(PRIMARY, workflow='guided'), FailoverChatModel)
    from mindsync.ai.model import GroqChatModel
    assert isinstance(create_model(PRIMARY, workflow='autonomous'), GroqChatModel)
    monkeypatch.delenv('FALLBACK_LLM_API_KEY')
    with pytest.raises(ProviderError, match='missing_api_key'):
        create_model(PRIMARY, workflow='guided')


@pytest.mark.asyncio
async def test_gemini_honors_structured_retry_delay_without_exposing_error_text():
    response = httpx.Response(429, headers={'retry-after': '12'}, json={'error': {'message': 'sensitive text', 'details': [
        {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '43s'}]}})
    model = GeminiChatModel(SECONDARY, transport=httpx.MockTransport(lambda r: response))
    with pytest.raises(ProviderError) as caught:
        await model.afinalize([HumanMessage(content='hello')], {})
    assert caught.value.retry_after_seconds == 43
    assert 'sensitive' not in str(caught.value)


@pytest.mark.asyncio
async def test_adaptive_short_retry_keeps_deadline_and_never_retries_gemini():
    built=[]
    def factory(settings):
        built.append(settings)
        return fake(error=ProviderError('rate_limited')) if settings.provider=='groq' else fake()
    model=FailoverChatModel(PRIMARY,SECONDARY,factory=factory,cooldowns=ProviderCooldowns(),short_rate_retry=True)
    await model.afinalize([],{})
    assert [s.max_attempts for s in built]==[2,1]
    assert built[0].timeout_seconds <= PRIMARY.timeout_seconds / 2
