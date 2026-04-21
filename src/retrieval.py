from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class SimilarCaseRetriever:
    """Lightweight retrieval module for similar incident evidence."""

    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.case_frame: pd.DataFrame | None = None
        self.matrix = None

    def fit(self, historical_cases: pd.DataFrame) -> None:
        self.case_frame = historical_cases.copy()
        corpus = self.case_frame["case_text"].fillna("").astype(str)
        self.matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query_text: str) -> pd.DataFrame:
        if self.case_frame is None or self.matrix is None:
            return pd.DataFrame(columns=["case_id", "similarity", "root_cause_component", "root_cause_reason"])
        query_vector = self.vectorizer.transform([query_text])
        similarities = cosine_similarity(query_vector, self.matrix).ravel()
        top_indices = similarities.argsort()[::-1][: self.top_k]
        results = self.case_frame.iloc[top_indices].copy()
        results["similarity"] = similarities[top_indices]
        return results.reset_index(drop=True)
