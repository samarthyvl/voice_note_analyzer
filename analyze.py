import json
import re
from transformers import pipeline

_pipe = None


def get_llm():
    global _pipe
    if _pipe is None:
        _pipe = pipeline(
            "text-generation",
            model="Qwen/Qwen2.5-0.5B-Instruct",
            device=-1,
        )
    return _pipe


def _parse_json_response(raw: str) -> dict | None:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def analyze_transcript(transcript: str) -> tuple[dict | None, list[str]]:
    warnings = []
    prompt = (
        "Analyze this field sales visit transcript and return ONLY valid JSON with keys: "
        '"summary" (2-3 English sentences), '
        '"sentiment" (object with "label" as positive/neutral/negative and "reason"), '
        '"action_items" (list of objects with "task", "owner" or null, "due" or null).\n\n'
        f"Transcript: {transcript}"
    )

    try:
        llm = get_llm()
        messages = [{"role": "user", "content": prompt}]
        out = llm(messages, max_new_tokens=300, do_sample=False)
        raw_output = out[0]["generated_text"][-1]["content"]
    except Exception as exc:
        warnings.append(f"Local LLM failed: {exc}")
        return None, warnings

    parsed = _parse_json_response(raw_output)
    if not isinstance(parsed, dict):
        warnings.append("Local LLM returned invalid JSON.")
        return None, warnings

    sentiment = parsed.get("sentiment") or {}
    items = parsed.get("action_items") or []
    cleaned_items = []
    for item in items:
        if isinstance(item, dict) and item.get("task"):
            cleaned_items.append({
                "task": item["task"],
                "owner": item.get("owner") or None,
                "due": item.get("due") or None,
            })

    result = {
        "summary": parsed.get("summary", ""),
        "sentiment": {
            "label": sentiment.get("label", "neutral"),
            "reason": sentiment.get("reason", ""),
        },
        "action_items": cleaned_items,
    }
    return result, warnings
