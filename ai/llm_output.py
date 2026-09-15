from __future__ import annotations

import json
import re
from typing import Any, Dict

# 파이썬 객체 -> LLM 프롬프트에 넣을 JSON 문자열로 변환
def json_text(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


# LLM 응답에서 JSON 객체만 추출해 파싱한다.
def extract_json(text: str) -> Dict[str, Any]:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        try:
            parsed = json.loads(fenced.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"LLM 응답에서 JSON 객체를 찾을 수 없습니다: {text[:200]}")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError(f"LLM 응답 JSON이 객체가 아닙니다: {type(parsed).__name__}")
    return parsed