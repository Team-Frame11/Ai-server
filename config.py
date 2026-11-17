"""프로젝트 공통 .env 로더.

설정을 os.getenv로 읽는 모듈보다 .env가 먼저 로드되어야 한다.
`main.py`를 비롯해 설정을 읽는 모듈이 이 파일을 가장 먼저 import한다.

우선순위:
1. 이미 프로세스에 설정된 환경변수 (EC2 compose의 environment/env_file 포함)
2. 프로젝트 루트의 .env

즉, 배포 환경에서 주입한 값이 .env보다 우선한다.
"""

from __future__ import annotations

import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# 테스트/스크립트에서 다른 파일을 쓰고 싶을 때만 ENV_FILE_PATH로 덮어쓴다.
ENV_FILE_PATH = os.getenv("ENV_FILE_PATH", os.path.join(PROJECT_ROOT, ".env"))


def load_env_file(path: str = ENV_FILE_PATH) -> None:
    """KEY=VALUE 형식의 .env를 읽어 os.environ에 넣는다.

    이미 존재하는 키는 덮어쓰지 않는다. 주석/빈 줄은 건너뛰고,
    `export KEY=VALUE`와 따옴표로 감싼 값도 허용한다.
    """
    if not path or not os.path.isfile(path):
        return

    with open(path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, _, value = line.partition("=")
            key = key.strip()
            if key.startswith("export "):
                key = key[len("export "):].strip()

            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]

            if key and key not in os.environ:
                os.environ[key] = value


# import만 해도 .env가 적용되게 한다.
load_env_file()
