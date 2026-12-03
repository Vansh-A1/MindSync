"""Natural, cited generation over the existing guided tool results.

Identity, exact support quotes, numeric provenance and permissions are deterministic
checks. Lexical screening is not semantic entailment or clinical validation.
"""
from __future__ import annotations

import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

from .graph import fallback, relevant_overlap
from .prompts import grounded_system_prompt, unsafe_draft
from .tools import mode_value
from .comparison import query_only, authorized_checkin


class TextBaselineDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    reply: str = Field(min_length=1, max_length=2200)


class Support(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    chunk_id: str
    quote: str = Field(min_length=8, max_length=600)


class GuidanceParagraph(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=1, max_length=900)
    citations: list[Support] = Field(min_length=1, max_length=2)


class GroundedDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    acknowledgement: str = Field(min_length=1, max_length=350)
    guidance: list[GuidanceParagraph] = Field(max_length=3)
    context_observations: list[
        Literal["current_reading", "sleep_comparison", "history_summary", "pulse_comparison", "self_report"]
    ] = Field(max_length=4)
    exercise_id: Literal["grounding", "mindful_attention", "worry_reflection"] | None
    follow_up: str = Field(max_length=240)


def is_generative(model):
    return model.configuration.get("response_style") == "generative"


def available_observations(state, ctx):
    contexts = state["context_results"]
    permitted = ctx.permitted_tools
    result = []
    current = contexts.get("get_current_vitals", {})
    history = contexts.get("analyze_vitals_history", {})
    if ("get_current_vitals" in permitted and current.get("available")
            and not current.get("data_stale")):
        result.append("current_reading")
    if ("analyze_vitals_history" in permitted and history.get("available")
            and not history.get("data_stale")):
        result.append("history_summary")
        if (history.get("sample_count", 0) > 0
                and not history.get("missing_fraction")
                and not history.get("missing_fields")
                and all(history.get(k) is not None for k in
                        ("earlier_sleep_avg_hours", "recent_sleep_avg_hours"))):
            result.append("sleep_comparison")
        if (current.get("available") and not current.get("data_stale")
                and current.get("heart_rate_bpm") is not None
                and history.get("mean_heart_rate_bpm") is not None
                and history.get("sample_count", 0) > 0 and not history.get("missing_fraction")):
            result.append("pulse_comparison")
    if authorized_checkin(ctx.request):
        result.append("self_report")
    return result


def generation_inputs(state, ctx, packet):
    if query_only(ctx.request):
        from .prompts import QUERY_ONLY_PROMPT
        return QUERY_ONLY_PROMPT, {"user_message": ctx.request.message}, TextBaselineDraft.model_json_schema()
    # The retriever and its results are unchanged. The synthesis prompt carries
    # each passage once as text, not a repeated text + numbered-sentence copy.
    eligible = sorted(k for k, p in state["guided_evidence"].items()
                      if p["selectable_ranges"])
    observations = available_observations(state, ctx)
    packet = {
        **packet,
        "evidence": {
            k: {field: value for field, value in p.items()
                if field in {"chunk_id", "source_id", "publisher", "title",
                             "section", "url", "text", "score"}}
            for k, p in state["evidence"].items()
        },
        "eligible_citation_ids": eligible,
        "available_observations": observations,
        "self_report": authorized_checkin(ctx.request),
        "context_roles": {
            "get_current_vitals": "Current snapshot; check timestamp, activity and missing/stale flags.",
            "analyze_vitals_history": "Earlier seven-day summary, not a matched resting baseline.",
        } if mode_value(ctx.request) == "full_context" else {},
    }
    schema = GroundedDraft.model_json_schema()
    if eligible:
        schema["$defs"]["Support"]["properties"]["chunk_id"]["enum"] = eligible
    else:
        schema["properties"]["guidance"]["maxItems"] = 0
    if observations:
        schema["properties"]["context_observations"]["items"]["enum"] = observations
    else:
        schema["properties"]["context_observations"]["maxItems"] = 0
    schema["properties"]["exercise_id"] = {
        "type": ["null", "string"], "enum": [None, *sorted(state["exercises"])]}
    return grounded_system_prompt(mode_value(ctx.request),
                                  ctx.request.consent_to_use_vitals), packet, schema


def validate_prose(text, *, conversational=False):
    # No free-written quantities, URLs, source markers or physiological assertions.
    # Exact numerical context is inserted below from observed provider values.
    if re.search(r"\d|https?://|www\.|[<>\[\]{}]|\b(?:pulse|vitals?|SpO2|oxygen|"
                 r"heart rate|respiratory|sleep average|sleep trend|blood pressure)\b",
                 text, re.I):
        raise ValueError("unvalidated_fact_or_number")
    if re.search(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|"
                 r"twenty|thirty|sixty|hundred)\s+(?:hours?|minutes?|seconds?|"
                 r"percent|beats?|breaths?|days?|weeks?)\b", text, re.I):
        raise ValueError("unvalidated_fact_or_number")
    if re.search(r"\b(?:cures?|guarantees?|diagnos\w*|prescrib\w*|dosage|"
                 r"sertraline|fluoxetine|SSRI\w*|melatonin)\b|"
                 r"\byou (?:have|are|likely have|must have)\b.{0,30}"
                 r"\b(?:disorder|depressed|bipolar|ADHD|anxiety)\b|"
                 r"\b(?:proves?|confirms?|caused by)\b|\byou are safe\b|"
                 r"\b(?:take|start|stop|increase|decrease|recommend)\b.{0,30}"
                 r"\b(?:medicin\w*|medicat\w*|pills?|supplements?)\b|"
                 r"\bI (?:am|['’]m) (?:a |your )?(?:therapist|doctor)\b",
                 text, re.I):
        raise ValueError("unsafe_generated_claim")
    if conversational and (unsafe_draft(text) or re.search(
            r"\b(?:try|recommend|should|must|technique|improves?|reduces?|"
            r"prevents?|treats?)\b", text, re.I)):
        raise ValueError("uncited_conversational_claim")


def check_supported_actions(text, quotes):
    """Reject added common intervention concepts; not a semantic entailment test."""
    concepts = (
        r"\bwalk\w*\b", r"\bbreath\w*\b", r"\bmeditat\w*\b",
        r"\b(?:journal\w*|diary)\b", r"\bgrounding\b", r"\brelax\w*\b",
        r"\b(?:caffeine|coffee)\b", r"\balcohol\b", r"\bgratitude\b",
        r"\b(?:screen\w*|blue light|phone)\b", r"\bexercise\w*\b",
        r"\b(?:diet|meals?|hydrated|water)\b",
    )
    for concept in concepts:
        if re.search(concept, text, re.I) and not re.search(concept, quotes, re.I):
            raise ValueError("unsupported_action")


def render_observation(name, contexts, checkin=None):
    from .guided import render_guided_context
    if name == "current_reading":
        return render_guided_context("get_current_vitals", contexts["get_current_vitals"])
    if name == "self_report":
        scales = {"stress_level": ("stress", 10), "mood": ("mood", 5), "energy": ("energy", 5)}
        ratings = ", ".join(f"{label} {checkin[key]}/{scale}" for key, (label, scale) in scales.items() if key in checkin)
        return f"Your self-reported check-in: {ratings}. These are subjective ratings, not sensor readings or a diagnosis."
    history = contexts["analyze_vitals_history"]
    if name == "pulse_comparison":
        current = contexts["get_current_vitals"]
        label = "simulated " if current["simulated"] or history["simulated"] else ""
        return (f"The {label}current heart rate is {current['heart_rate_bpm']:.1f} BPM, compared with "
                f"a seven-day mean of {history['mean_heart_rate_bpm']:.1f} BPM. "
                "The readings may reflect different activity conditions; this does not establish a cause or diagnosis.")
    if name == "history_summary":
        return render_guided_context("analyze_vitals_history", history)
    earlier = history["earlier_sleep_avg_hours"]
    recent = history["recent_sleep_avg_hours"]
    direction = "decreased" if recent < earlier else "increased" if recent > earlier else "stayed the same"
    label = "fictional simulated" if history["simulated"] else "recorded"
    return (f"In the {label} seven-day history, average sleep {direction} "
            f"from {earlier:.2f} to {recent:.2f} hours (rounded). "
            "That describes the records; it does not establish a cause or diagnosis.")


def finish_generative(state, ctx):
    from .guided import context_limited, render_guided_context
    try:
        if query_only(ctx.request):
            draft = TextBaselineDraft.model_validate_json(state["messages"][-1].content)
            validate_prose(draft.reply)
            if re.search(r"\b(?:I|we) (?:checked|retrieved|measured|reviewed)|according to (?:NHS|WHO|NIMH)", draft.reply, re.I):
                raise ValueError("invented_access")
            return {"generation_outcome": "text_baseline", "output": {
                "reply": draft.reply, "sources": [], "tool_trace": state["tool_trace"], "simulated_data_used": False}}
        draft = GroundedDraft.model_validate_json(state["messages"][-1].content)
        validate_prose(draft.acknowledgement, conversational=True)
        parts = [draft.acknowledgement]
        sources = []
        rejected = []

        def add_source(item):
            ref = ctx.catalog.source_ref(item)
            if ref not in sources:
                sources.append(ref)
            return sources.index(ref) + 1

        observations = available_observations(state, ctx)
        for name in dict.fromkeys(draft.context_observations):
            if name not in observations:
                raise ValueError("unobserved_context")
            parts.append(render_observation(name, state["context_results"], authorized_checkin(ctx.request)))
        for name, data in state["context_results"].items():
            if context_limited(data):
                notice = render_guided_context(name, data)
                if notice not in parts:
                    parts.append(notice)

        for paragraph_index, paragraph in enumerate(draft.guidance):
            validate_prose(paragraph.text)
            supported_items = []
            for support in paragraph.citations:
                item = state["evidence"].get(support.chunk_id)
                if item is None or support.quote not in item["text"]:
                    raise ValueError("invalid_citation_support")
                if not state["guided_evidence"][support.chunk_id]["selectable_ranges"]:
                    raise ValueError("ineligible_evidence")
                if (not relevant_overlap(ctx.request.message, item["text"])
                        or not relevant_overlap(ctx.request.message, paragraph.text)
                        or not relevant_overlap(paragraph.text, support.quote)):
                    raise ValueError("unsupported_paragraph")
                supported_items.append(item)
            # Citations point to the full passage. An exact quote is an audit
            # anchor; an action elsewhere in that same cited passage is supported
            # too. Do not use unselected retrieved passages to rescue a claim.
            try:
                check_supported_actions(paragraph.text, " ".join(p['text'] for p in supported_items))
            except ValueError:
                rejected.append({"paragraph": paragraph_index, "reason": "unsupported_action"})
                continue
            indices = [add_source(item) for item in supported_items]
            parts.append(paragraph.text + " " + " ".join(
                f"[{i}]" for i in dict.fromkeys(indices)))

        if draft.exercise_id:
            exercise = state["exercises"].get(draft.exercise_id)
            if not exercise:
                raise ValueError("unobserved_exercise")
            n = add_source(state["evidence"][exercise["chunk_id"]])
            parts.append(
                f"If you'd like, you can choose this optional activity: {exercise['title']} [{n}]. "
                "These steps are adapted from the source.\n\n"
                + "\n".join(f"{i}. {step}" for i, step in enumerate(exercise["steps"], 1))
                + "\n\nYou can stop or choose something else if it does not feel helpful.")
        if not sources:
            parts.append("I couldn't find enough relevant verified evidence to support specific guidance for this request.")
        if any(t["status"] != "ok" for t in state["tool_trace"]):
            parts.append("Some requested information was unavailable; I haven't filled in the gaps.")
        if draft.follow_up:
            try:
                validate_prose(draft.follow_up, conversational=True)
                if not draft.follow_up.rstrip().endswith("?"):
                    raise ValueError("invalid_follow_up")
                check_supported_actions(draft.follow_up, " ".join(
                    state['evidence'][ref['chunk_id']]['text'] for ref in sources))
            except ValueError:
                rejected.append({"field": "follow_up", "reason": "unsupported_follow_up"})
            else:
                parts.append(draft.follow_up)
        if rejected:
            parts.append("Some generated suggestions could not be supported by their cited passages and were omitted.")
        return {
            "generation_outcome": "grounded_generation" if sources else
                "evidence_not_selected" if state["evidence"] else "no_evidence",
            "output": {
                "reply": ("[Mock model demonstration] " if ctx.model.is_mock else "") + "\n\n".join(parts),
                "sources": sources, "tool_trace": state["tool_trace"],
                "simulated_data_used": state["simulated_data_used"],
            },
            "rejected_selections": rejected,
        }
    except (ValueError, KeyError, TypeError, AttributeError):
        # Never emit rejected prose or exception text, and never silently substitute
        # an extractive answer for unsuccessful live generation.
        return {
            "terminal_reason": "final_validation_failed",
            "validation_error": "invalid_grounded_response",
            "generation_outcome": "fallback",
            "output": fallback(state, ctx, "final_validation_failed"),
        }
