"""Executive-summary reasoning layer with an offline fallback.

Set LLM_API_URL, LLM_API_KEY and LLM_MODEL to use an OpenAI-compatible endpoint.
No inspection is blocked when the service is unavailable.
"""
from __future__ import annotations

import json
import os
from typing import Any


def _offline_summary(payload: dict[str, Any]) -> str:
    status = payload.get("status", "UNKNOWN")
    defects = payload.get("detections", []) or []
    if status == "PASS":
        return "The inspected package passed the automated check. Continue production while retaining the inspection in the audit trail."
    if status == "REVIEW":
        return "The model found an uncertain visual pattern. Hold the item and send it to the human-review queue before accepting or rejecting it."
    types = ", ".join(sorted({str(d.get("defect_type", "defect")) for d in defects})) or "packaging defect"
    severities = [str(d.get("severity", "major")) for d in defects]
    highest = "critical" if "critical" in severities else ("major" if "major" in severities else "minor")
    return f"The package failed because {types} was detected. Highest severity is {highest}. Isolate the item, verify the affected station and review recent batches for recurrence."


def generate_executive_summary(payload: dict[str, Any]) -> dict[str, Any]:
    url = os.getenv("LLM_API_URL", "").strip()
    key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "").strip()
    if not url or not key or not model:
        return {"summary": _offline_summary(payload), "engine": "offline-rule-based", "available": True}
    try:
        import requests
        prompt = (
            "You are a manufacturing quality engineer. Give a concise executive summary, likely root causes, "
            "and immediate prevention action using only this structured inspection JSON. Do not invent facts.\n"
            + json.dumps(payload, default=str)
        )
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2},
            timeout=25,
        )
        response.raise_for_status()
        data = response.json()
        text = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        if text:
            return {"summary": text, "engine": model, "available": True}
    except Exception as exc:
        return {"summary": _offline_summary(payload), "engine": "offline-fallback", "available": True, "warning": str(exc)}
    return {"summary": _offline_summary(payload), "engine": "offline-fallback", "available": True}
