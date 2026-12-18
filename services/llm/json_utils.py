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

# 문자열 필드 "key":"value" 패턴.
# 값 안에 이스케이프 안 된 따옴표가 있어도 끊기지 않도록, 다음 키나 } 바로 앞의 따옴표를 값의 끝으로 본다.
_STRING_FIELD = re.compile(
    r'"(\w+)"\s*:\s*"(.*?)"(?=\s*(?:,\s*"\w+"\s*:|\}|$))',
    re.DOTALL,
)
_KEY_VALUE_LINE = re.compile(r'^\s*"?([A-Za-z_]\w*)"?\s*:\s*(.*?)\s*,?\s*$', re.MULTILINE)


# JSON 파싱이 실패했을 때(응답 잘림, 이스케이프 누락 등) 읽을 수 있는 문자열 필드만 건진다.
def loose_json_fields(text: str) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    for match in _STRING_FIELD.finditer(text or ""):
        key, value = match.group(1), match.group(2)
        try:
            value = json.loads(f'"{value}"')
        except json.JSONDecodeError:
            pass
        fields.setdefault(key, value.strip())
    for match in _KEY_VALUE_LINE.finditer(text or ""):
        key, value = match.group(1), match.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        fields.setdefault(key, value.strip())
    return fields


# 사용자에게 그대로 보여주면 안 되는 JSON 조각처럼 보이는지
def looks_like_json(text: str) -> bool:
    return bool(
        re.search(r'[{}\[\]]|"\s*:', text or "")
        or re.search(r'^\s*[A-Za-z_]\w*\s*:', text or "", re.MULTILINE)
    )


# 파싱된 dict에서 사용자에게 보여줄 문장 필드를 꺼낸다.
# 문자열이 아닌 값(객체/배열)은 str()로 바꾸면 "{'text': ...}"처럼 깨져 보이므로 버린다.
def text_field(data: Dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str):
        return ""
    value = value.strip()
    return "" if looks_like_json(value) else value
