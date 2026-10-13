# services.llm.image_classifier: 견종 이미지 분류 AI 모델(SigLIP) 추론 인프라.
# recommendation 도메인(breed_analysis)이 이 모듈을 호출해 품종을 판별한다.

import logging
import os
import threading
from io import BytesIO
from typing import Any, Iterable, List, Union

import httpx
import torch
from PIL import Image as PILImage
from transformers import AutoImageProcessor, SiglipForImageClassification

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "model")

_model = None
_processor = None
_device = None
# 동시 첫 요청에서 모델을 두 번 로드하지 않도록 락을 건다.
_load_lock = threading.Lock()

logger = logging.getLogger(__name__)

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


# 모델/프로세서를 최초 1회만 로딩(지연 로딩)
def _ensure_loaded():
    global _model, _processor, _device
    if _model is not None and _processor is not None:
        return
    with _load_lock:
        # 락을 기다리는 동안 다른 스레드가 이미 로드했을 수 있다.
        if _model is not None and _processor is not None:
            return
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model = SiglipForImageClassification.from_pretrained(MODEL_DIR)
        _model.to(_device)
        _model.eval()

        _processor = AutoImageProcessor.from_pretrained(MODEL_DIR)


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