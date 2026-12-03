"""Conservative, inspectable routing before any physiological data is accessed.

This is an English prototype policy, not a medical classifier. General knowledge
and creative tasks do not need sensor data, even when they mention health words.
"""
import re

HEALTH = re.compile(r"\b(?:stress(?:ed|ful)?|anxious|anxiety|worr(?:y|ied|ies)|sleep\w*|insomnia|tired|fatigue|exhaust\w*|dizz\w*|faint\w*|pulse|heart\s*(?:is\s+)?(?:rate|beat\w*|racing)|palpitation\w*|vitals?|readings?|oxygen|spo2|breath\w*|respiratory|chest|headache\w*|unwell|sick|nause\w*|pain|restless|panic\w*|overwhelm\w*|depress\w*|sad|upset|health|symptoms?|energy|mood)\b", re.I)
PERSONAL = re.compile(r"\b(?:I|I'm|I've|my|me|mine|feeling|feel|having|can't|cannot|lately|recently)\b", re.I)
WELLBEING = re.compile(r"\b(?:stress(?:ed|ful)?|anxious|anxiety|worr(?:y|ied|ies)|sleep\w*|insomnia|grounding|mindful\w*|coping|relax\w*|mental health|wellbeing|well-being)\b", re.I)
NO_CONTEXT = re.compile(r"\b(?:do not|don't|without|ignore|skip)\b.{0,35}\b(?:vitals?|readings?|health data|sensor|history)\b", re.I)
GENERAL_TASK = re.compile(r"^(?:please\s+)?(?:what (?:is|are|does)|define|explain|write (?:a|an|some)|translate|summari[sz]e|tell me (?:what|about)|how does|who is)\b", re.I)
FOLLOWUP = re.compile(r"^(?:and |so |then )?(?:what (?:should|can|could) I do|what about (?:that|this)|why (?:is that|so)|what does (?:that|this) mean|can you (?:explain|help)|tell me more|how can I (?:help|improve|change) (?:it|that)|yes|please continue)[?.! ]*$", re.I)
CONTEXT_TARGET = r"(?:vitals?|readings?|health\s+(?:data|history|records?)|physiological\s+data|(?:sleep|pulse|heart rate|oxygen|breathing)(?:\s+history)?|my\s+history)"
CONTEXT_ACTION = re.compile(r"\b(?:check|review|use|look at|compare|show|interpret|inspect|analy[sz]e|assess)\b[^.!?\n]{0,80}\b" + CONTEXT_TARGET + r"\b", re.I)
PERSONAL_RECORD = re.compile(r"\bmy\s+(?:(?:current|recent|past|historical|recorded|health)\s+)*(?:vitals?|readings?|health data|health history|sleep\w*|heart rate|pulse|oxygen|breathing)\b", re.I)
SLEEP_REVIEW = re.compile(r"\bhow(?:\s+(?:well|long|much))?\s+(?:have|am|was|did)\s+I\s+(?:been\s+)?(?:sleep\w*|slept)\b|\b(?:am|have|did)\s+I\s+(?:been\s+)?(?:sleep\w*|slept)\b", re.I)
SLEEP = re.compile(r"\b(?:sleep\w*|slept)\b", re.I)
OTHER_RECORD = re.compile(r"\b(?:vitals?|readings?|health\s+(?:data|history|records?)|physiological\s+data|pulse|heart\s*rate|oxygen|spo2|breath\w*|respiratory|activity)\b", re.I)


def route_query(message, recent_messages=()):
    text = message.strip().replace('’', "'")
    subject = text
    followup = bool(FOLLOWUP.search(text))
    if followup and recent_messages:
        previous = recent_messages[-1]
        if HEALTH.search(previous) and PERSONAL.search(previous):
            subject = previous + '\n' + text
    personal = bool(HEALTH.search(subject) and PERSONAL.search(subject))
    explicit = bool(CONTEXT_ACTION.search(text) or PERSONAL_RECORD.search(text) or SLEEP_REVIEW.search(text))
    # A definition containing "my" still needs context if it asks about a personal
    # symptom ("why is my heart racing?"). Plain definitions and creative tasks don't.
    creative = bool(re.match(r"^(?:please\s+)?(?:write|translate|summari[sz]e)\b", text, re.I))
    personal_state = bool(re.search(
        r"\bmy\s+(?:(?:current|recent|recorded|resting|high|low)\s+)?(?:pulse|heart|vitals|readings|sleep|health|symptoms|oxygen|breathing)\b|"
        r"\bI(?:'m|'ve|\s+(?:am|feel|have|keep|cannot|can't|woke|slept|sleep|get|experience))\b", text, re.I))
    general_task = creative or bool(GENERAL_TASK.search(text) and not personal_state and not explicit)
    personal = (personal or explicit) and not general_task
    kind = 'personal_health' if personal else 'wellbeing' if WELLBEING.search(text) and not general_task else 'general'
    use_context = personal and not NO_CONTEXT.search(text)
    # A direct request for recorded information should be answered with the
    # available records, rather than merely saying the tools were called.
    historical = bool(re.search(r'\b(?:history|historical|past|earlier|previous|trend\w*|lately|recently|this week|last week|last night)\b', text, re.I))
    current = bool(re.search(r'\b(?:current|now|today|latest)\b', text, re.I))
    scope = 'history' if historical and not current and not re.search(r'\b(?:vitals?|readings?|data)\s+and\b', text, re.I) else 'current' if current and not historical else 'both'
    sleep_only = bool(SLEEP.search(text) and not OTHER_RECORD.search(text))
    if explicit and sleep_only:
        # Sleep durations live in the history service, not the pulse/SpO2 snapshot.
        scope = 'history'
    return {
        'kind': kind,
        'use_context': bool(use_context),
        'explicit_context_request': bool(explicit and not general_task and use_context),
        'context_scope': scope,
        'context_subjects': ['sleep'] if sleep_only else [],
        'retrieve_guidance': kind != 'general' and (not personal or bool(WELLBEING.search(subject)) or bool(re.search(r'\b(?:tired|fatigue|exhaust\w*|sad|upset|depress\w*|overwhelm\w*)\b', subject, re.I))),
        'query': subject,
        'reason': 'personal_health_question' if use_context else 'user_declined_context' if personal else 'wellbeing_guidance' if kind == 'wellbeing' else 'general_question',
    }
