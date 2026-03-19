from pathlib import Path

from fastapi import FastAPI, HTTPException

from lcrs.models.schemas import QuestionnaireRequest, RecommendationResponse
from lcrs.retrieval.semantic_retriever import SemanticRetriever

app = FastAPI(title="legal-case-recommendation-system", version="1.0.0")
_retriever = SemanticRetriever()


@app.on_event("startup")
def startup_build_index():
    corpus = Path("data/processed/case_corpus.csv")
    if corpus.exists():
        _retriever.build_index_from_csv(str(corpus))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendationResponse)
def recommend(req: QuestionnaireRequest):
    if _retriever.embeddings is None:
        raise HTTPException(status_code=400, detail="index not ready, build corpus first")
    recs = _retriever.recommend(req.claim, req.facts, req.top_k)
    return RecommendationResponse(query_id=req.query_id, topic=req.topic, recommendations=recs)
