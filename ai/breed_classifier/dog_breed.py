import os
import threading
from io import BytesIO
from typing import Optional, Union

import torch
from PIL import Image as PILImage
from transformers import AutoImageProcessor, SiglipForImageClassification

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

_model = None
_processor = None
_device = None
# 동시 첫 요청에서 모델을 두 번 로드하지 않도록 락을 건다.
_load_lock = threading.Lock()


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

    return {
        "top_prediction": {
            "label": predictions[0]["label"],
            "score": predictions[0]["score"],
        },
        "predictions": predictions,
    }


# bytes 이미지를 받아 견종을 예측한다
def predict_breed_from_bytes(image_bytes: bytes) -> dict:
    return classify_dog_breed(image_bytes, top_k=5)


if __name__ == "__main__":
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else None
    if target is None:
        print("사용법: python -m ai.breed_classifier.dog_breed <이미지 경로>")
        sys.exit(1)

    result = classify_dog_breed(target)
    print("Top Prediction:", result["top_prediction"])
    print("All predictions:")
    for p in result["predictions"]:
        print(f"  {p['label']}: {p['score']}")