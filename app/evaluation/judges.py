from __future__ import annotations

import json
import os
import re
from typing import Any

JUDGE_RUBRIC = """
Danh gia ket qua tim sach cho truy van nguoi dung (tieng Viet).
Cho diem tung tieu chi tu 1 (rat kem) den 5 (rat tot):
- relevance: sach tra ve co dung chu de / y nguoi tim khong
- coverage: top-k co du da dang (khong lap lai cung tac gia/the loai mot cach vo nghia)
- quality: metadata (tieu de, mo ta) co ve chat luong, phu hop truyen/noi dung

Tra ve DUY NHAT mot JSON hop le:
{"relevance": int, "coverage": int, "quality": int, "verdict": "good"|"mixed"|"poor", "reason": "..."}
"""


def _parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError(f"No JSON in judge response: {text[:200]}")
    return json.loads(match.group(0))


def _format_results_for_judge(query: str, results: list[dict[str, Any]], method: str) -> str:
    lines = [f"Truy van: {query}", f"Phuong phap: {method}", "Ket qua:"]
    for i, item in enumerate(results[:5], start=1):
        meta = item.get("metadata") or {}
        title = meta.get("title", "")
        author = meta.get("author", "")
        category = meta.get("category_norm") or meta.get("category", "")
        desc = str(meta.get("description") or "")[:280]
        lines.append(f"{i}. {title} | {author} | {category}\n   {desc}")
    return "\n".join(lines)


def judge_with_gemini(
    query: str,
    results: list[dict[str, Any]],
    method: str,
    *,
    model: str = "gemini-2.5-flash",
    api_key: str | None = None,
) -> dict[str, Any]:
    api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY in environment")

    from google import genai

    client = genai.Client(api_key=api_key)
    prompt = JUDGE_RUBRIC + "\n\n" + _format_results_for_judge(query, results, method)
    response = client.models.generate_content(model=model, contents=prompt)
    text = response.text or ""
    parsed = _parse_json_response(text)
    parsed["judge_model"] = model
    return parsed


def judge_with_gemini_lite(
    query: str,
    results: list[dict[str, Any]],
    method: str,
    *,
    api_key: str | None = None,
) -> dict[str, Any]:
    return judge_with_gemini(
        query, results, method, model="gemini-2.0-flash-lite", api_key=api_key
    )
