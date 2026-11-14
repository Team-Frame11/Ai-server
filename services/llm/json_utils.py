from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional


# 파이썬 객체 -> LLM 프롬프트에 넣을 JSON 문자열로 변환
# 들여쓰기/공백은 모델에게 의미가 없고 토큰만 쓰므로 compact 형태로 직렬화한다.
def json_text(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# LLM 응답 객체 -> 본문 문자열 (문자열/블록 응답 모두 처리)
def response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content or "")


# 응답이 왜 비었는지 로그에 남길 때 쓰는 종료 사유
# (reasoning 모델은 "length"면 사고 토큰만 쓰고 본문이 비어 있을 수 있다)
def response_finish_reason(response: Any) -> str:
    metadata = getattr(response, "response_metadata", None) or {}
    return str(metadata.get("finish_reason") or "")


# 문자열 리터럴을 건너뛰며 첫 번째로 균형이 맞는 {...} 블록을 찾음
def _extract_balanced_object(text: str) -> Optional[str]:
    start = text.find("{")
    if start == -1:
        return None

    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


# LLM 응답에서 JSON 객체만 추출해 파싱
def extract_json(text: str) -> Dict[str, Any]:
    raw = text or ""

    candidates = []
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1))
    candidates.append(raw)

    for candidate in candidates:
        # 전체가 JSON인 경우
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        # 균형 잡힌 첫 객체만 떼어내 파싱
        block = _extract_balanced_object(candidate)
        if block:
            try:
                parsed = json.loads(block)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    raise ValueError(
        f"LLM 응답에서 JSON 객체를 찾을 수 없습니다(응답 {len(raw)}자): {raw[:200]}"
    )