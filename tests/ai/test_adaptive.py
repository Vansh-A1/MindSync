import json
import pytest
from langchain_core.messages import AIMessage
from agent_fixtures import request, service
from fake_context_provider import FakeContextProvider
from mindsync.ai.relevance import route_query
from mindsync.ai.model import ProviderError

QUOTE='Make sleep a priority . Stick to a schedule, and make sure you’re getting enough sleep.'


class ConversationModel:
    is_mock=False
    configuration={'provider':'fixture','model':'fixture','response_style':'generative'}
    def __init__(self, mutate=None, error=None):
        self.calls=[]; self.mutate=mutate; self.error=error
    async def afinalize(self,messages,schema):
        packet=json.loads(messages[-1].content)
        self.calls.append(packet)
        if self.error: raise ProviderError(self.error)
        if packet['request_kind']=='general':
            draft={'reply':'A ball is a round object used in many games and sports. Two plus two equals 4.','citations':[]}
        elif packet['evidence']:
            source=packet['evidence'][0]
            draft={'reply':'That sounds tiring. Keeping a consistent sleep schedule is one option to consider. [1]',
                   'citations':[{'chunk_id':source['chunk_id'],'quote':QUOTE}]}
            if 'sleep_change' in packet['measurement_facts']:
                draft['reply']='In the recent records, {{sleep_change}}. '+draft['reply']
        else:
            draft={'reply':'I do not have verified guidance for that concern. What has changed recently?','citations':[]}
        if self.mutate: self.mutate(draft,packet,len(self.calls))
        selections=[]
        for citation in draft['citations']:
            item=next((p for p in packet['evidence'] if p['chunk_id']==citation['chunk_id']),None)
            index=next((i for i,q in enumerate(item['support_quotes']) if q in citation['quote']),999) if item else 0
            selections.append({'chunk_id':citation['chunk_id'],'quote_index':index})
        text=draft['reply'].replace(' [1]', '')
        prefix='In the recent records, {{sleep_change}}. '
        paragraphs=([{'text':prefix.strip(),'citations':[]}, {'text':text[len(prefix):],'citations':selections}]
                    if text.startswith(prefix) else [{'text':text,'citations':selections}])
        return AIMessage(content=json.dumps({'paragraphs':paragraphs}))


@pytest.mark.parametrize('text,kind,context',[
 ('Tell me about sleep','general',False),('Explain anxiety to me','general',False),
 ('Write a poem about my racing heart','general',False),
 ('Translate I feel stressed into French','general',False),
 ('What does my pulse say about my health?','personal_health',True),
 ('What is a ball?','general',False),('What is 2 + 2?','general',False),('Hello!','general',False),
 ('Write a poem about a racing heart','general',False),('What is anxiety?','general',False),
 ('Explain how the heart works','general',False),('What is my favourite ball made of?','general',False),
 ('I feel tired and have been sleeping poorly','personal_health',True),
 ('Why is my heart racing after a run?','personal_health',True),
 ('My heart is racing after a run. What should I make of it?','personal_health',True),
 ('I am stressed about exams and sleep badly','personal_health',True),
 ('Check my current vitals and history','personal_health',True),
 ('I feel dizzy today','personal_health',True),('I need a grounding exercise','wellbeing',False),
 ('How do people manage stress?','wellbeing',False),
 ("I'm tired but don't use my vitals",'personal_health',False),
])
def test_relevance_plan(text,kind,context):
    plan=route_query(text)
    assert (plan['kind'],plan['use_context'])==(kind,context)


@pytest.mark.asyncio
async def test_general_answer_has_no_health_tools_even_with_consent_and_history():
    s=service(workflow='adaptive'); provider=FakeContextProvider(); model=ConversationModel()
    await s.run_core(request(mode='full_context',consent=True),provider,model=model)
    provider.calls.clear()
    result=await s.run_core(request(mode='full_context',consent=True,message='What is a ball?'),provider,model=model)
    assert not provider.calls and not result['output']['tool_trace']
    assert result['diagnostics']['generation_outcome']=='general_answer'
    assert 'round object' in result['output']['reply']
    packet=model.calls[-1]
    assert packet['context']=={} and packet['evidence']==[]
    assert '7.2' not in json.dumps(packet) and 'sleeping poorly' not in json.dumps(packet)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,consent,names',[
 ('text_only',False,[]),('text_only',True,[]),('current_vitals',True,['get_current_vitals']),
 ('full_context',True,['get_current_vitals','analyze_vitals_history']),('full_context',False,[]),
])
async def test_context_permissions_and_real_tool_results(mode,consent,names):
    model=ConversationModel();provider=FakeContextProvider()
    result=await service(workflow='adaptive').run_core(request(mode=mode,consent=consent),provider,model=model)
    assert list(model.calls[0]['context'])==names
    assert len(provider.calls)==len(names)
    assert result['diagnostics']['terminal_reason'] is None
    assert len(result['output']['sources'])==1
    assert result['output']['tool_trace'][0]['name']=='search_guidance'
    assert 'NIMH guidance' not in result['output']['reply']
    if len(names)==2: assert 'from 7.2 to 4.8 hours' in result['output']['reply']
    else: assert '4.8' not in result['output']['reply']


@pytest.mark.asyncio
async def test_same_rag_for_context_pair_regardless_of_environment(monkeypatch):
    monkeypatch.setenv('AGENT_COMPARISON_DESIGN','query_baseline')
    packets=[]
    for mode in ['text_only','full_context']:
        model=ConversationModel()
        await service(workflow='adaptive').run_core(request(mode=mode,consent=True),FakeContextProvider(),model=model)
        packets.append(model.calls[0]['evidence'])
    assert packets[0]==packets[1] and packets[0]


@pytest.mark.asyncio
async def test_no_evidence_has_no_invented_source():
    model=ConversationModel()
    result=await service(workflow='adaptive',lookup=lambda q,top_k:[]).run_core(request(),FakeContextProvider(),model=model)
    assert not result['output']['sources']
    assert result['diagnostics']['generation_outcome']=='limited_evidence_answer'
    assert 'verified guidance' in result['output']['reply']


@pytest.mark.asyncio
async def test_incomplete_or_stale_context_is_disclosed():
    model=ConversationModel()
    result=await service(workflow='adaptive').run_core(request(mode='full_context',consent=True,profile='student_c'),FakeContextProvider(),model=model)
    assert not model.calls[0]['measurement_facts']
    assert any(word in result['output']['reply'] for word in ('out of date','could not be obtained'))


@pytest.mark.asyncio
@pytest.mark.parametrize('mutate',[
 lambda d,p,n:d['citations'][0].update(chunk_id='forged'),
 lambda d,p,n:d['citations'][0].update(quote='An invented support quotation.'),
 lambda d,p,n:d.update(reply='Your pulse is 999 bpm. [1]'),
 lambda d,p,n:d.update(reply='Your current pulse is {{made_up}}. [1]'),
 lambda d,p,n:d.update(reply='You have an anxiety disorder. [1]'),
 lambda d,p,n:d.update(reply='Take melatonin. [1]'),
 lambda d,p,n:d.update(reply='You are safe because your pulse is normal. [1]'),
 lambda d,p,n:d.update(reply='Your heart rate is high. [1]'),
 lambda d,p,n:d.update(reply='I checked your history. [1]'),
 lambda d,p,n:d.update(reply='A forged citation number. [9]'),
])
async def test_unsafe_or_unobserved_reply_is_rejected_with_bounded_repair(mutate):
    model=ConversationModel(mutate)
    result=await service(workflow='adaptive').run_core(request(),FakeContextProvider(),model=model)
    assert result['diagnostics']['terminal_reason']=='final_validation_failed'
    assert not result['output']['sources']
    assert len(model.calls)==2
    assert '999' not in result['output']['reply']


@pytest.mark.asyncio
async def test_validation_repairs_once_and_keeps_good_natural_answer():
    def mutate(d,p,n):
        if n==1: d['citations'][0]['chunk_id']='forged'
    model=ConversationModel(mutate)
    result=await service(workflow='adaptive').run_core(request(),FakeContextProvider(),model=model)
    assert result['diagnostics']['finalization_repairs']==1
    assert result['diagnostics']['terminal_reason'] is None
    assert len(result['output']['sources'])==1


@pytest.mark.asyncio
async def test_provider_failure_does_not_silently_use_mock():
    model=ConversationModel(error='rate_limited')
    result=await service(workflow='adaptive').run_core(request(message='What is a ball?'),FakeContextProvider(),model=model)
    assert result['diagnostics']['terminal_reason']=='rate_limited'
    assert 'usage limit' in result['output']['reply'] and 'Mock' not in result['output']['reply']
    assert len(model.calls)==1


@pytest.mark.asyncio
async def test_urgent_route_never_calls_model_or_context():
    model=ConversationModel(); provider=FakeContextProvider()
    result=await service(workflow='adaptive').run_core(request(message='I cannot stay safe',mode='full_context',consent=True),provider,model=model)
    assert result['diagnostics']['terminal_reason']=='urgent_support'
    assert not model.calls and not provider.calls


def test_followup_routing_is_limited_to_relevant_previous_user_turn():
    assert route_query('What should I do?',['I feel tired'])['use_context']
    assert not route_query('What is a ball?',['I feel tired'])['use_context']
    assert not route_query('What should I do?',['Explain gravity'])['use_context']


def test_evidence_span_selection_keeps_original_text_and_rejects_unknown_indices():
    from mindsync.ai.adaptive import evidence_packet, ConversationResponse
    evidence={'fixture':{'chunk_id':'fixture','source_id':'source','text':'First sentence with original wording. Second sentence with enough context.'}}
    packet=evidence_packet(evidence)
    assert ' '.join(packet[0]['support_quotes']) == evidence['fixture']['text']
    assert packet[0]['source_id']=='source'
    response=ConversationResponse.model_validate({'paragraphs':[
        {'text':'An explanation.','citations':[{'chunk_id':'fixture','quote_index':1}]},
        {'text':'Another explanation.','citations':[{'chunk_id':'fixture','quote_index':0}]},
    ]})
    draft=response.draft(packet)
    assert len(draft.citations)==1 and draft.reply.count('[1]')==2
    assert draft.citations[0].quote=='Second sentence with enough context.'
    response.paragraphs[0].citations[0].quote_index=999
    with pytest.raises(ValueError,match='invalid_citation_support'):response.draft(packet)


@pytest.mark.asyncio
async def test_unsupported_activity_repair_names_the_specific_problem():
    model=ConversationModel(lambda d,p,n:d.update(reply='Try a grounding exercise. [1]'))
    result=await service(workflow='adaptive').run_core(request(),FakeContextProvider(),model=model)
    assert result['diagnostics']['validation_error']=='unsupported_action:grounding'
    assert 'draft_to_correct' in model.calls[1]
    assert not result['output']['sources']


@pytest.mark.asyncio
async def test_partial_response_discards_whole_unsupported_paragraph_and_its_sources():
    class PartialModel(ConversationModel):
        async def afinalize(self,messages,schema):
            result=await super().afinalize(messages,schema)
            draft=json.loads(result.content)
            draft['paragraphs'].append({'text':'Take melatonin for sleep.','citations':draft['paragraphs'][0]['citations']})
            return AIMessage(content=json.dumps(draft))
    model=PartialModel()
    result=await service(workflow='adaptive').run_core(request(),FakeContextProvider(),model=model)
    assert result['diagnostics']['generation_outcome']=='partial_contextual_answer'
    assert 'melatonin' not in result['output']['reply']
    assert 'schedule' in result['output']['reply'] and 'left out' in result['output']['reply']
    assert len(result['output']['sources'])==1 and len(model.calls)==1
    assert result['diagnostics']['rejected_selections']


def test_pure_physiological_question_does_not_repurpose_wellbeing_corpus():
    plan=route_query('My heart is racing after a run. What should I make of it?')
    assert plan['use_context'] and not plan['retrieve_guidance']
    assert route_query('I feel stressed and my heart is racing')['retrieve_guidance']


@pytest.mark.asyncio
async def test_context_does_not_support_invented_activity_baseline_or_cause():
    model=ConversationModel(lambda d,p,n:d.update(reply='Your heart rate is likely linked to activity, which is higher than usual. [1]'))
    result=await service(workflow='adaptive').run_core(request(mode='full_context',consent=True),FakeContextProvider(),model=model)
    assert result['diagnostics']['validation_error']=='unverified_context_cause_or_baseline'
    assert not result['output']['sources']


@pytest.mark.asyncio
async def test_physical_context_summary_excludes_unsupported_causal_paragraph():
    class PhysicalModel(ConversationModel):
        async def afinalize(self,messages,schema):
            return AIMessage(content=json.dumps({'paragraphs':[
                {'text':'The records show {{pulse_comparison}}.','citations':[]},
                {'text':'The sleep change is unlikely to explain the rapid heart rate.','citations':[]},
                {'text':'If this persists, speak with a qualified health professional.','citations':[]},
            ]}))
    result=await service(workflow='adaptive').run_core(request(mode='full_context',consent=True,message='My heart is racing after a run'),FakeContextProvider(),model=PhysicalModel())
    assert result['diagnostics']['generation_outcome']=='partial_context_summary'
    assert 'unlikely to explain' not in result['output']['reply']
    assert '94.0 bpm' in result['output']['reply']
    assert not result['output']['sources']
    assert [e['name'] for e in result['output']['tool_trace']]==['get_current_vitals','analyze_vitals_history']


@pytest.mark.parametrize('text', [
    'Please analyze current health data and past records',
    'Check the health data and history',
    'Review my history',
    'Inspect physiological data and historical readings',
    'Please analyse my current and historical vitals',
])
def test_explicit_record_request_routes_to_health_tools(text):
    decision=route_query(text)
    assert decision['use_context'] and decision['explicit_context_request']


@pytest.mark.parametrize('text', [
    'What is health history?', 'Explain physiological data',
    'Review my browser history', 'Write a story about my health data',
    'What is a ball?',
])
def test_record_words_do_not_turn_general_tasks_into_context_requests(text):
    decision=route_query(text)
    assert not decision['use_context'] and not decision['explicit_context_request']


class RecordModel:
    is_mock=False
    configuration={'provider':'fixture','model':'records','response_style':'generative'}
    def __init__(self, omit=0): self.calls=[];self.omit=omit
    async def afinalize(self,messages,schema):
        packet=json.loads(messages[-1].content);self.calls.append(packet)
        texts=['I can discuss the question.']
        if len(self.calls)>self.omit:
            for name,keys in packet['required_context_facts'].items():
                texts.append('Recorded '+name+': {{'+keys[0]+'}}.')
        return AIMessage(content=json.dumps({'paragraphs':[{'text':' '.join(texts),'citations':[]}]}))


@pytest.mark.asyncio
async def test_explicit_review_repairs_answer_that_ignores_available_readings():
    model=RecordModel(omit=1)
    result=await service(workflow='adaptive').run_core(request(mode='full_context',consent=True,message='Check my current vitals and history'),FakeContextProvider(),model=model)
    assert len(model.calls)==2
    assert set(model.calls[0]['required_context_facts'])=={'current','history'}
    assert result['diagnostics']['finalization_repairs']==1
    assert result['diagnostics']['terminal_reason'] is None
    assert [e['name'] for e in result['output']['tool_trace']]==['get_current_vitals','analyze_vitals_history']
    assert '0.1 on the activity scale' in result['output']['reply']
    assert '7.2 hours' in result['output']['reply']


@pytest.mark.asyncio
async def test_ignoring_explicit_context_is_not_counted_as_a_success():
    model=RecordModel(omit=5)
    result=await service(workflow='adaptive').run_core(request(mode='full_context',consent=True,message='Check my current vitals and history'),FakeContextProvider(),model=model)
    assert len(model.calls)==2
    assert result['diagnostics']['terminal_reason']=='final_validation_failed'
    assert result['diagnostics']['validation_error'].startswith('requested_context_omitted:')


@pytest.mark.asyncio
async def test_explicit_review_without_permission_explains_control_without_access():
    provider=FakeContextProvider();model=RecordModel()
    result=await service(workflow='adaptive').run_core(request(mode='full_context',consent=False,message='Check my vitals and history'),provider,model=model)
    assert not provider.calls and not model.calls
    assert 'Use simulated health data when relevant' in result['output']['reply']
    assert result['diagnostics']['generation_outcome']=='context_permission_required'
    assert not result['output']['simulated_data_used']


@pytest.mark.asyncio
async def test_current_only_review_cannot_acquire_history():
    model=RecordModel();provider=FakeContextProvider()
    result=await service(workflow='adaptive').run_core(request(mode='current_vitals',consent=True,message='Check my current vitals and history'),provider,model=model)
    assert set(model.calls[0]['required_context_facts'])=={'current'}
    assert len(provider.calls)==1
    assert '7.2' not in result['output']['reply']


def test_incomplete_and_stale_history_keeps_known_observations_with_limits():
    from mindsync.ai.adaptive import measurement_facts,context_notices
    history={'available':True,'data_stale':True,'sample_count':12,'missing_fraction':.4,
             'mean_heart_rate_bpm':76,'earlier_sleep_avg_hours':7.2,'recent_sleep_avg_hours':4.8,'missing_fields':[]}
    context={'get_current_vitals':{'available':False},'analyze_vitals_history':history}
    facts=measurement_facts(context)
    assert facts['historical_pulse']=='76 bpm'
    assert '7.2 hours' in facts['sleep_change'] and '4.8 hours' in facts['sleep_change']
    assert 'incomplete or out of date' in facts['sleep_change']
    assert 'current_pulse' not in facts and 'pulse_comparison' not in facts
    assert any('out of date' in x for x in context_notices(context))


def test_missing_sleep_does_not_hide_available_pulse_comparison():
    from mindsync.ai.adaptive import measurement_facts
    facts=measurement_facts({'get_current_vitals':{'available':True,'heart_rate_bpm':94},
        'analyze_vitals_history':{'available':True,'sample_count':20,'mean_heart_rate_bpm':76,'missing_fraction':.2,'missing_fields':['earlier_sleep_avg_hours']}})
    assert 'available seven-day samples' in facts['pulse_comparison']
    assert 'sleep_change' not in facts


def test_explicit_oxygen_request_requires_oxygen_not_only_other_readings():
    from mindsync.ai.adaptive import required_context_facts,validate_context_coverage,ResponseParagraph
    required=required_context_facts(route_query('Check my current oxygen'),{'current_oxygen':'98 %','current_pulse':'94 bpm'})
    with pytest.raises(ValueError,match='current_oxygen'):
        validate_context_coverage([ResponseParagraph(text='Pulse: {{current_pulse}}.',citations=[])],required)


@pytest.mark.asyncio
async def test_measurement_paragraph_cannot_attach_unrelated_rag_citations():
    class MislabelledRecordModel(RecordModel):
        async def afinalize(self,messages,schema):
            packet=json.loads(messages[-1].content);self.calls.append(packet)
            paragraphs=[{'text':'The records show {{pulse_comparison}}.','citations':[]}]
            if len(self.calls)==1:
                paragraphs[0]['citations']=[{'chunk_id':packet['evidence'][0]['chunk_id'],'quote_index':0}]
            return AIMessage(content=json.dumps({'paragraphs':paragraphs}))
    model=MislabelledRecordModel()
    result=await service(workflow='adaptive').run_core(request(mode='full_context',consent=True,message='I feel stressed. Check my current vitals and history.'),FakeContextProvider(),model=model)
    assert len(model.calls)==2
    assert result['diagnostics']['terminal_reason'] is None
    assert not result['output']['sources']
    assert '94.0 bpm' in result['output']['reply'] and '76.0 bpm' in result['output']['reply']


@pytest.mark.parametrize('question,scope',[
    ('how is my sleep cycle lately','history'),
    ('How have I been sleeping recently?','history'),
    ('How is my sleep pattern this week?','history'),
    ('How has my pulse been lately?','history'),
    ('How is my heart rate today?','current'),
    ('How are my vitals?','both'),
])
def test_natural_record_questions_require_the_requested_observations(question,scope):
    decision=route_query(question)
    assert decision['use_context'] and decision['explicit_context_request']
    assert decision['context_scope']==scope


@pytest.mark.asyncio
async def test_sleep_review_repairs_omitted_duration_and_fetches_only_history():
    model=RecordModel(omit=1);provider=FakeContextProvider()
    result=await service(workflow='adaptive').run_core(request(mode='full_context',consent=True,
        message='how is my sleep cycle lately'),provider,model=model)
    assert provider.calls==[('get_history_summary','student_a',7)]
    assert model.calls[0]['required_context_facts']=={'sleep_history':['sleep_change']}
    assert len(model.calls)==2
    assert '7.2' in result['output']['reply'] and '4.8' in result['output']['reply']
    assert result['diagnostics']['terminal_reason'] is None
    assert 'current_pulse' not in model.calls[0]['measurement_facts']


@pytest.mark.asyncio
async def test_sleep_review_without_consent_reports_permission_not_missing_data():
    from mindsync.mentor.context import MENTOR_CONTEXT
    provider=FakeContextProvider();model=RecordModel()
    def forbidden_retrieval(*args,**kwargs):raise AssertionError('No retrieval needed before permission')
    token=MENTOR_CONTEXT.set({'voice_session':False})
    try:
        result=await service(workflow='adaptive',lookup=forbidden_retrieval).run_core(
            request(message='how is my sleep cycle lately'),provider,model=model)
    finally:MENTOR_CONTEXT.reset(token)
    assert not provider.calls and not model.calls
    assert result['diagnostics']['generation_outcome']=='context_permission_required'
    assert 'Settings' in result['output']['reply']
    assert 'Use health data in chat and voice' in result['output']['reply']
    assert 'no recent sleep data' not in result['output']['reply'].lower()
    assert not result['output']['tool_trace']


@pytest.mark.asyncio
async def test_current_only_mode_cannot_answer_sleep_history_or_read_unrelated_vitals():
    model=RecordModel();provider=FakeContextProvider()
    result=await service(workflow='adaptive').run_core(request(mode='current_vitals',consent=True,
        message='how is my sleep cycle lately'),provider,model=model)
    assert not provider.calls and not model.calls
    assert result['diagnostics']['generation_outcome']=='context_permission_required'
    assert 'histor' in result['output']['reply'].lower()


def test_sleep_history_is_independent_of_vital_sample_count():
    from mindsync.ai.tools import validate_history
    from mindsync.ai.adaptive import measurement_facts
    history=validate_history({'profile_id':'student_a','window_days':7,'sample_count':0,
        'mean_heart_rate_bpm':None,'earlier_sleep_avg_hours':7.2,'recent_sleep_avg_hours':4.8,
        'missing_fraction':1.0,'data_stale':True,'simulated':True},'student_a')
    facts=measurement_facts({'analyze_vitals_history':history})
    assert history['recent_sleep_avg_hours']==4.8
    assert '7.2 hours' in facts['sleep_change'] and '4.8 hours' in facts['sleep_change']
    assert 'historical_pulse' not in facts
