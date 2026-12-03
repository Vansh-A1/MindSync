"""Conservative automatic memory: explicit user statements, never model guesses."""
import re

PRIVATE = re.compile(r"\b(?:password|api[ _-]?key|secret|token|bank|credit card|passport|aadhaar|ssn|address|phone number|diagnos\w*|medicat\w*|meds|pills|prescription\w*|dosage)\b|gsk_|AIza|\b[A-Za-z0-9_-]{32,}\b",re.I)
DECLINED = re.compile(r"\b(?:do not|don't|dont|never)\s+(?:save|store|remember)|\b(?:forget|private|off the record)\b",re.I)
HEALTH = re.compile(r"\b(?:health|sleep\w*|stress\w*|anxi\w*|worr\w*|mood|depress\w*|pain|pulse|heart|breath\w*|therap\w*|medic\w*|coping|grounding|mindful\w*)\b",re.I)
RULES = [
    ('preference',r"\b(?:I prefer|I like|I work best|please (?:keep|use|call me))\b"),
    ('goal',r"\b(?:my goal is|I (?:want|aim|plan) to (?!know\b|ask\b|understand\b|find out\b)|I'm working (?:on|towards)|I am working (?:on|towards))\b"),
    ('event',r"\b(?:my (?:exam|test|interview|meeting|presentation|appointment|deadline)|I have (?:an? |my )?(?:exam|test|interview|meeting|presentation|appointment))\b"),
    ('coping',r"\b(?:what helps me|I find .{1,80} helpful|.{1,60} helps me)\b"),
]


def extract_user_memories(message, *, allow_health=False):
    if DECLINED.search(message) or PRIVATE.search(message):
        return []
    result=[]
    for sentence in re.split(r'(?<=[.!?])\s+|\n+',message.strip()):
        if not 8 <= len(sentence) <= 450 or sentence.endswith('?'):
            continue
        health=bool(HEALTH.search(sentence))
        if health and not allow_health:
            continue
        for kind,pattern in RULES:
            if re.search(pattern,sentence,re.I):
                result.append({'text':sentence,'kind':kind,'health_related':health,
                    'automatic':True,'provenance':'explicit_user_statement'})
                break
        if len(result)==2:
            break
    return result
