from typing import Any, Dict, List

from pydantic import BaseModel


class BreedAnalysisRequest(BaseModel):
    image_base64: str


class BreedAnalysisResponse(BaseModel):
    top_prediction: Dict[str, Any]
    predictions: List[Dict[str, Any]]