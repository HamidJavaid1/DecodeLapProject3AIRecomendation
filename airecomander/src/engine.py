"""Reusable recommendation engine helpers.

This module centralizes dataset loading, preprocessing, TF-IDF fitting, and
ranking so the CLI and web application can share the exact same logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .utils import (
    clean_dataset,
    get_fallback_recommendations,
    get_matching_skills,
    load_dataset,
    preprocess_dataset_skills,
    preprocess_user_skills,
)


@dataclass(frozen=True)
class RecommendationEngine:
    """Hold the fitted TF-IDF model and cleaned dataset."""

    data_frame: pd.DataFrame
    processed_frame: pd.DataFrame
    vectorizer: TfidfVectorizer
    tfidf_matrix: object


def build_engine(dataset_path: str | Path) -> RecommendationEngine:
    """Load the dataset, clean it, and fit the TF-IDF model once."""

    raw_data = load_dataset(str(dataset_path))
    cleaned_data = clean_dataset(raw_data)
    processed_data = preprocess_dataset_skills(cleaned_data)

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )
    tfidf_matrix = vectorizer.fit_transform(processed_data["Processed_Skills"])

    return RecommendationEngine(
        data_frame=cleaned_data,
        processed_frame=processed_data,
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
    )


def recommend_careers(
    engine: RecommendationEngine,
    user_skills: list[str],
    top_n: int = 3,
) -> dict[str, object]:
    """Return ranked career recommendations for a user skill profile."""

    user_sentence = preprocess_user_skills(user_skills)
    user_vector = engine.vectorizer.transform([user_sentence])
    similarity_scores = cosine_similarity(user_vector, engine.tfidf_matrix).flatten()

    ranking_frame = pd.DataFrame(
        {
            "Career": engine.data_frame["Career"],
            "Similarity Score": similarity_scores,
            "Career Skills": engine.data_frame["Skills"],
        }
    ).sort_values("Similarity Score", ascending=False).reset_index(drop=True)

    top_frame = ranking_frame.head(top_n).copy()
    cold_start = bool(ranking_frame["Similarity Score"].max() == 0)
    fallback_careers: list[str] = []

    if cold_start:
        fallback_careers = get_fallback_recommendations(ranking_frame, top_n=top_n)
        top_frame = ranking_frame[ranking_frame["Career"].isin(fallback_careers)].copy()
        top_frame = top_frame.set_index("Career").loc[fallback_careers].reset_index()

    top_frame["Matching Skills"] = top_frame["Career Skills"].apply(
        lambda career_skills: get_matching_skills(user_skills, career_skills)
    )
    top_frame["Explanation"] = top_frame.apply(
        lambda row: (
            f"Because your profile contains {', '.join(row['Matching Skills'])}, "
            f"which strongly overlaps with the {row['Career']} skill profile."
            if row["Matching Skills"]
            else f"This role is still a good fallback because your profile mentions {', '.join(user_skills)}, which are commonly useful for {row['Career']}."
        ),
        axis=1,
    )

    return {
        "user_sentence": user_sentence,
        "ranking_frame": ranking_frame,
        "top_frame": top_frame,
        "cold_start": cold_start,
        "fallback_careers": fallback_careers,
    }
