from __future__ import annotations

import json
import re
from typing import Any, Dict, Mapping, Type, TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

# camelCase <-> snake_case 변환
_CAMEL_BOUNDARY = re.compile(r"(?<!^)(?=[A-Z])")


def to_snake_case(name: str) -> str:
    return _CAMEL_BOUNDARY.sub("_", name).lower()


def to_camel_case(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(part.title() for part in rest)

# 프론트엔드가 보내는 JSON을 파싱하는 요청 DTO 기반 클래스
class FrontendRequestModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    @model_validator(mode="before")
    @classmethod
    def _accept_frontend_keys(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data

        fields = cls.model_fields
        normalized: Dict[str, Any] = {}
        for key, value in data.items():
            if not isinstance(key, str) or key in fields:
                normalized[key] = value
                continue

            # camelCase -> snake_case, snake_case -> camelCase 순으로 필드명과 맞춰봄
            for candidate in (to_snake_case(key), to_camel_case(key)):
                if candidate in fields:
                    normalized[candidate] = value
                    break
            else:
                # 모델에 없는 키는 그대로 두고 extra 정책(ignore)에 맡김
                normalized[key] = value
        return normalized


# 임시로 가정한 프론트엔드 요청 JSON을 snake_case 키로 바꿈
def normalize_frontend_payload(data: Mapping[str, Any]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    for key, value in data.items():
        normalized[to_snake_case(key) if isinstance(key, str) else key] = value
    return normalized


# 프론트엔드가 보낸 JSON 문자열을 dict로 파싱
def parse_frontend_json(text: str) -> Dict[str, Any]:
    loaded = json.loads(text)
    if not isinstance(loaded, dict):
        raise ValueError("프론트엔드 요청 본문은 JSON 객체여야 합니다.")
    return loaded


ModelT = TypeVar("ModelT", bound=FrontendRequestModel)


# 프론트엔드 JSON(dict)을 요청 DTO로 파싱
def parse_frontend_model(model: Type[ModelT], data: Mapping[str, Any]) -> ModelT:
    return model.model_validate(dict(data))
