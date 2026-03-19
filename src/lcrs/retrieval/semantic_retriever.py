from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer
import torch


@dataclass
class CaseDoc:
    case_id: str
    title: str
    label: str
    text: str


class SemanticRetriever:
    def __init__(self, model_name: str = "bert-base-chinese"):
        self.model_name = model_name
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.cases: List[CaseDoc] = []
        self.embeddings: np.ndarray | None = None

    def _encode(self, texts: List[str]) -> np.ndarray:
        vecs = []
        with torch.no_grad():
            for t in texts:
                enc = self.tok(t, truncation=True, padding=True, max_length=256, return_tensors="pt")
                hidden = self.model(**enc).last_hidden_state
                vecs.append(hidden.mean(dim=1).cpu().numpy()[0])
        return np.vstack(vecs) if vecs else np.zeros((0, 768), dtype=float)

    def build_index_from_csv(self, corpus_csv: str) -> None:
        df = pd.read_csv(corpus_csv)
        self.cases = [
            CaseDoc(
                case_id=str(r.case_id),
                title=str(r.title),
                label=str(r.label),
                text=f"{r.title} {r.content}",
            )
            for r in df.itertuples()
        ]
        self.embeddings = self._encode([c.text for c in self.cases])

    def recommend(self, claim: str, facts: str, top_k: int = 5):
        if self.embeddings is None or len(self.cases) == 0:
            return []
        q = self._encode([f"{claim} {facts}"])
        sims = cosine_similarity(q, self.embeddings)[0]
        idx = np.argsort(-sims)[:top_k]
        out = []
        for i in idx:
            c = self.cases[int(i)]
            out.append({"case_id": c.case_id, "title": c.title, "label": c.label, "similarity": float(round(float(sims[int(i)]), 4))})
        return out
