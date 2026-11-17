# services.llm.image_classifier: 견종 이미지 분류 AI 모델(SigLIP) 추론 인프라.
# recommendation 도메인(breed_analysis)이 이 모듈을 호출해 품종을 판별한다.

import json
import logging
import os
import threading
from io import BytesIO
from typing import Any, Dict, Iterable, List, Union

import config  # noqa: F401  # transformers import 전에 .env 적용

# 모델은 항상 로컬 파일에서만 읽는다. Hugging Face Hub 메타데이터 조회는
# 외부 네트워크가 막힌 EC2 컨테이너에서 import/로딩을 수 분간 멈추게 만들 수 있다.
# transformers를 import하기 전에 설정해야 효과가 있다.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# torch.compile/dynamo는 이 추론 경로에서 쓰지 않는다. 일부 torch 빌드에서
# torchvision import 시 dynamo 초기화가 멈추는 문제를 피한다.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import httpx
import torch
from PIL import Image as PILImage
from transformers import AutoImageProcessor, SiglipForImageClassification

# 모델 가중치는 355MB라 git에 올리지 않고(EC2/Docker에서 별도 배포) 컨테이너에 마운트한다.
# 저장소 기본 경로(services/llm/assets/model)와 EC2의 ai-models 디렉터리를 모두 찾는다.
_MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_MODULE_DIR))

# 가중치 파일명 (존재 여부를 먼저 확인해 원인을 분명히 알려준다)
MODEL_WEIGHTS_FILE = "model.safetensors"
# 로딩에 반드시 필요한 파일 3개. 하나라도 없으면 로딩이 실패하므로 상태에 함께 노출한다.
REQUIRED_MODEL_FILES = (MODEL_WEIGHTS_FILE, "config.json", "preprocessor_config.json")


def _model_dir_candidates() -> List[str]:
    """가중치를 찾을 후보 디렉터리를 우선순위대로 돌려준다.

    EC2 compose가 호스트의 ~/api-server/ai-models 를 여러 경로로 마운트할 수 있어
    BREED_MODEL_DIR(및 그 하위)와 컨테이너/저장소의 관례적인 경로를 모두 확인한다.
    """
    env_dir = os.getenv("BREED_MODEL_DIR", "").strip()
    candidates: List[str] = []

    if env_dir:
        candidates.append(env_dir)
        # BREED_MODEL_DIR이 상위 디렉터리(예: /app)를 가리키는 경우도 허용한다.
        candidates.extend(
            os.path.join(env_dir, name) for name in ("ai-models", "breed", "model")
        )

    candidates.extend(
        [
            os.path.join(_MODULE_DIR, "assets", "model"),
            os.path.join(_PROJECT_ROOT, "ai-models"),
            os.path.join(_PROJECT_ROOT, "models", "breed"),
            "/app/ai-models",
            "/app/models/breed",
            "/models/breed",
            "/models",
            "/ai-models",
        ]
    )

    # 중복 경로를 제거한다.
    seen = set()
    unique: List[str] = []
    for path in candidates:
        normalized = os.path.normpath(path)
        if normalized in seen:
            continue
        seen.add(normalized)
        unique.append(normalized)
    return unique


def _resolve_model_dir() -> str:
    """가중치 파일이 실제로 있는 디렉터리를 찾는다. 못 찾으면 기본 후보를 돌려준다."""
    candidates = _model_dir_candidates()
    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, MODEL_WEIGHTS_FILE)):
            return candidate
    # 진단 로그/에러 메시지가 의도한 경로를 보여주도록 첫 후보를 유지한다.
    return candidates[0]


MODEL_DIR = _resolve_model_dir()

_model = None
_processor = None
_device = None
# 동시 첫 요청에서 모델을 두 번 로드하지 않도록 락을 건다.
_load_lock = threading.Lock()

logger = logging.getLogger(__name__)


# 모델 가중치/프로세서 로딩 실패. 개별 이미지 문제가 아니라 서버 설정 문제이므로
# 모든 이미지를 "unknown"으로 바꾸지 않고 분석 전체를 실패시킨다.
class BreedModelUnavailableError(RuntimeError):
    pass

# 이미지 URL 다운로드 기본 타임아웃(초)
IMAGE_DOWNLOAD_TIMEOUT_SECONDS = float(os.getenv("IMAGE_DOWNLOAD_TIMEOUT_SECONDS", "15"))

# 견종 확정 임계값. 모델이 뽑은 최고 확률이 이 값 이상이면 그 견종, 미만이면 믹스견으로 본다.
# 모델 라벨은 120종 견종 + placeholder("test") 1개 = 121개를 구분한다.
BREED_CONFIDENCE_THRESHOLD = float(os.getenv("BREED_CONFIDENCE_THRESHOLD", "0.51"))

# 임계값 미만일 때 반환하는 견종 라벨
MIXED_BREED_LABEL = os.getenv("MIXED_BREED_LABEL", "믹스견")


# top 예측이 임계값 이상이면 그 견종으로, 미만이면 믹스견으로 판정한다.
def decide_breed(predictions: List[dict]) -> tuple[str, bool]:
    if not predictions:
        return MIXED_BREED_LABEL, True

    top = predictions[0]
    if float(top.get("score", 0.0)) >= BREED_CONFIDENCE_THRESHOLD:
        return str(top.get("label", MIXED_BREED_LABEL)), False
    return MIXED_BREED_LABEL, True


# safetensors 파일의 텐서 키 목록만 읽는다(가중치 본문은 읽지 않아 빠르다).
def _checkpoint_keys(weights_path: str) -> List[str]:
    with open(weights_path, "rb") as f:
        header_size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(header_size))
    return [k for k in header if k != "__metadata__"]


# 체크포인트와 현재 모델의 가중치 키 구조가 다르면 로딩은 "성공"하지만 백본이 랜덤
# 초기화되어 엉뚱한 품종을 조용히 돌려준다. 예: 체크포인트는 transformers 4.x로
# 저장되어 vision_model.* 접두사를 쓰는데, 5.x에서 이 래퍼가 사라진 경우.
# 실패시키지는 않고(추론은 계속) 원인을 로그로 확실히 남긴다.
def _warn_if_checkpoint_mismatch(model, weights_path: str) -> None:
    try:
        checkpoint_keys = set(_checkpoint_keys(weights_path))
        model_keys = set(model.state_dict().keys())
    except Exception as exc:
        logger.debug("견종 모델 키 검사 생략: %s: %s", type(exc).__name__, exc)
        return

    not_in_model = sorted(checkpoint_keys - model_keys)
    if not not_in_model:
        return

    logger.error(
        "견종 모델 가중치 키 불일치: 체크포인트 키 %d개가 현재 transformers 모델에 없습니다. "
        "이대로면 로딩은 되지만 일부 레이어가 랜덤 초기화되어 품종이 부정확합니다. "
        "체크포인트를 저장한 transformers 버전과 requirements.txt 버전을 맞추세요 "
        "(config.json: transformers_version=%s). 예: %s",
        len(not_in_model),
        _checkpoint_transformers_version(weights_path),
        not_in_model[:3],
    )


# config.json에 기록된 저장 당시 transformers 버전(로그 안내용).
def _checkpoint_transformers_version(weights_path: str) -> str:
    try:
        with open(os.path.join(os.path.dirname(weights_path), "config.json"), encoding="utf-8") as f:
            return str(json.load(f).get("transformers_version") or "알 수 없음")
    except Exception:
        return "알 수 없음"


# 모델 준비 상태. 배포 환경에서 Swagger/헬스체크로 확인할 때 쓴다.
def model_status() -> Dict[str, Any]:
    global MODEL_DIR
    # 마운트가 늦게 붙는 경우에도 실제 위치를 다시 찾아 보여준다.
    if not os.path.isfile(os.path.join(MODEL_DIR, MODEL_WEIGHTS_FILE)):
        MODEL_DIR = _resolve_model_dir()

    weights_path = os.path.join(MODEL_DIR, MODEL_WEIGHTS_FILE)
    return {
        "model_dir": MODEL_DIR,
        "weights_path": weights_path,
        "weights_found": os.path.isfile(weights_path),
        "missing_files": [
            name for name in REQUIRED_MODEL_FILES if not os.path.isfile(os.path.join(MODEL_DIR, name))
        ],
        "candidates": _model_dir_candidates(),
        "loaded": _model is not None and _processor is not None,
        "device": str(_device) if _device is not None else None,
    }


# 모델/프로세서를 최초 1회만 로딩(지연 로딩)
def _ensure_loaded():
    global _model, _processor, _device, MODEL_DIR
    if _model is not None and _processor is not None:
        return
    with _load_lock:
        # 락을 기다리는 동안 다른 스레드가 이미 로드했을 수 있다.
        if _model is not None and _processor is not None:
            return

        # 기동 후 마운트가 바뀌었을 수 있으므로 로딩 직전에 실제 경로를 다시 찾는다.
        MODEL_DIR = _resolve_model_dir()
        weights_path = os.path.join(MODEL_DIR, MODEL_WEIGHTS_FILE)
        missing = [
            name
            for name in REQUIRED_MODEL_FILES
            if not os.path.isfile(os.path.join(MODEL_DIR, name))
        ]
        if missing:
            raise BreedModelUnavailableError(
                f"견종 분류 모델 파일을 찾을 수 없습니다: {missing} (dir={MODEL_DIR}). "
                "EC2의 ai-models 디렉터리(model.safetensors, config.json, "
                "preprocessor_config.json)를 컨테이너에 마운트하거나 "
                f"BREED_MODEL_DIR 환경변수로 실제 경로를 지정하세요. "
                f"탐색한 경로={_model_dir_candidates()}"
            )

        try:
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # EC2에 외부 네트워크가 없어도 로컬 파일만으로 로딩한다(허브 다운로드 시도 금지).
            _model = SiglipForImageClassification.from_pretrained(
                MODEL_DIR,
                local_files_only=True,
                use_safetensors=True,
            )
            _model.to(_device)
            _model.eval()

            _processor = AutoImageProcessor.from_pretrained(
                MODEL_DIR,
                local_files_only=True,
            )
        except Exception as exc:
            _model = None
            _processor = None
            raise BreedModelUnavailableError(
                f"견종 분류 모델 로딩 실패(dir={MODEL_DIR}): {type(exc).__name__}: {exc}"
            ) from exc

        logger.info("견종 분류 모델 로딩 완료 (device=%s, dir=%s)", _device, MODEL_DIR)
        # 버전 차이로 가중치가 일부만 적용되는 경우를 조용히 넘기지 않는다.
        _warn_if_checkpoint_mismatch(_model, weights_path)


# 이미지 입력(경로/bytes/PIL)을 RGB PIL 이미지로 변환
def _to_pil(image: Union[str, bytes, PILImage.Image]) -> PILImage.Image:
    if isinstance(image, PILImage.Image):
        return image.convert("RGB")
    if isinstance(image, bytes):
        return PILImage.open(BytesIO(image)).convert("RGB")
    return PILImage.open(image).convert("RGB")


# 강아지 이미지 -> 상위 top_k개 견종 예측 (label + 확률)
@torch.no_grad()
def classify_dog_breed(
    image: Union[str, bytes, PILImage.Image],
    top_k: int = 5,
) -> dict:

    _ensure_loaded()

    pil = _to_pil(image)

    inputs = _processor(images=pil, return_tensors="pt").to(_device)

    outputs = _model(**inputs)
    logits = outputs.logits

    probs = torch.nn.functional.softmax(logits, dim=-1).squeeze(0).detach().cpu()

    top_indices = probs.topk(min(top_k, probs.size(0))).indices.tolist()

    id2label = _model.config.id2label or {}
    id2label = {f"{k}": v for k, v in id2label.items()}

    predictions = [
        {
            "label": id2label.get(str(idx), "unknown"),
            "score": round(probs[idx].item(), 4),
        }
        for idx in top_indices
    ]

    # 51% 미만이면 믹스견으로 확정한다.
    breed, is_mixed_breed = decide_breed(predictions)

    return {
        "top_prediction": {
            "label": predictions[0]["label"],
            "score": predictions[0]["score"],
        },
        # API가 실제로 반환하는 최종 견종 (임계값 미만이면 "믹스견")
        "breed": breed,
        "is_mixed_breed": is_mixed_breed,
        "predictions": predictions,
    }


# bytes 이미지를 받아 견종을 예측한다
def predict_breed_from_bytes(image_bytes: bytes) -> dict:
    return classify_dog_breed(image_bytes, top_k=5)


# 이미지 URL에서 이미지를 내려받아 bytes로 반환한다
def fetch_image_from_url(url: str, timeout_seconds: float = IMAGE_DOWNLOAD_TIMEOUT_SECONDS) -> bytes:
    with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
        response = client.get(url)
        response.raise_for_status()
        return response.content


# 이미지 URL을 받아 견종 1개(라벨)를 예측한다. 실패 시 예외가 그대로 올라간다.
# 최고 확률이 BREED_CONFIDENCE_THRESHOLD(51%) 미만이면 "믹스견"을 돌려준다.
def predict_breed_from_url(url: str) -> str:
    image_bytes = fetch_image_from_url(url)
    result = classify_dog_breed(image_bytes, top_k=1)
    return str(result["breed"])


# (id, url) 목록을 받아 각 URL의 이미지를 분석하고 고유값과 품종을 매핑해 반환한다.
# 개별 항목 실패(다운로드 실패, 손상된 이미지 등)는 전체를 실패시키지 않고 "unknown"으로 표시한다.
def analyze_breeds_from_urls(items: Iterable[Any]) -> List[dict]:
    results: List[dict] = []
    for item in items:
        if isinstance(item, dict):
            item_id = item.get("id")
            url = str(item.get("url", ""))
        else:
            item_id = getattr(item, "id", None)
            url = str(getattr(item, "url", ""))

        try:
            breed = predict_breed_from_url(url)
        except BreedModelUnavailableError:
            # 서버 설정 문제는 이미지별 실패로 감추지 않는다.
            raise
        except Exception as exc:
            logger.warning("견종 분석 실패(id=%s, url=%s): %s", item_id, url, exc)
            breed = "unknown"

        results.append({"id": item_id, "breed": breed})

    return results


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else None
    if target is None:
        print("사용법: python -m services.llm.image_classifier <이미지 경로>")
        sys.exit(1)

    result = classify_dog_breed(target)
    print("Breed:", result["breed"], f"(mix={result['is_mixed_breed']})")
    print("Top Prediction:", result["top_prediction"])
    print("All predictions:")
    for p in result["predictions"]:
        print(f"  {p['label']}: {p['score']}")