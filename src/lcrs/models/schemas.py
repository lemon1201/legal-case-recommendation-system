from typing import List, Optional
from pydantic import BaseModel, Field


class QuestionnaireRequest(BaseModel):
    query_id: str
    claim: str
    facts: str = ""
    topic: Optional[str] = None
    top_k: int = 5


class RecommendedCase(BaseModel):
    case_id: str
    title: str
    label: str
    similarity: float


class RecommendationResponse(BaseModel):
    query_id: str
    topic: Optional[str]
    recommendations: List[RecommendedCase]
