"""Explicit offline test double for the adaptive response schema, never live fallback."""
import json
from langchain_core.messages import AIMessage

class AdaptiveMockModel:
    is_mock = True
    configuration = {'provider':'mock','model':'adaptive-fixture','mock':True,'response_style':'generative'}
    async def afinalize(self, messages, schema):
        packet=json.loads(messages[-1].content)
        if packet['request_kind']=='general':
            answer={'reply':'This is an offline test response. General questions do not access health readings.','citations':[]}
        else:
            answer={'reply':'I can discuss the concern, but this offline test does not generate personalised advice.','citations':[]}
            if 'sleep_change' in packet['measurement_facts']:
                answer['reply']+=' In this example, {{sleep_change}}.'
            for name, keys in packet.get('required_context_facts', {}).items():
                if not any('{{' + key + '}}' in answer['reply'] for key in keys):
                    answer['reply'] += ' Recorded ' + name + ': {{' + keys[0] + '}}.'
        result={'paragraphs':[{'text':answer['reply'], 'citations':answer['citations']}]}
        if packet.get('mentor_context',{}).get('voice_session',False):
            result={'acknowledgement':'This is an explicitly mocked mentor conversation.',
                    'paragraphs':result['paragraphs'], 'follow_up':'What would you like to talk about?'}
        return AIMessage(content=json.dumps(result))
