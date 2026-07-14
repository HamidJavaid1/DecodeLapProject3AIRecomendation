"""Utility helpers for the career recommendation engine."""

from __future__ import annotations

import os
import re
from typing import Iterable, Sequence

import pandas as pd

from .preprocessing import preprocess_skill_phrase, preprocess_text

TRENDING_CAREERS = [
    "AI Engineer",
    "Cloud Engineer",
    "Cybersecurity Engineer",
    "Machine Learning Engineer",
    "DevOps Engineer",
]


def ensure_directory(directory_path: str) -> None:
    """Create a directory if it does not already exist."""

    os.makedirs(directory_path, exist_ok=True)


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the raw skills dataset and perform basic validation."""

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    data_frame = pd.read_csv(csv_path)
    required_columns = {"Career", "Skills"}
    missing_columns = required_columns.difference(data_frame.columns)
    if missing_columns:
        raise ValueError(
            "The dataset must contain the columns: Career and Skills. "
            f"Missing: {sorted(missing_columns)}"
        )

    return data_frame


def clean_dataset(data_frame: pd.DataFrame) -> pd.DataFrame:
    """Remove missing values and duplicates from the dataset."""

    cleaned_frame = data_frame.copy()
    cleaned_frame["Career"] = cleaned_frame["Career"].astype(str).str.strip()
    cleaned_frame["Skills"] = cleaned_frame["Skills"].astype(str).str.strip()
    cleaned_frame = cleaned_frame.replace({"Career": {"nan": ""}, "Skills": {"nan": ""}})
    cleaned_frame = cleaned_frame.dropna(subset=["Career", "Skills"])
    cleaned_frame = cleaned_frame[(cleaned_frame["Career"] != "") & (cleaned_frame["Skills"] != "")]
    cleaned_frame = cleaned_frame.drop_duplicates(subset=["Career", "Skills"]).reset_index(drop=True)
    return cleaned_frame


def display_dataset_overview(data_frame: pd.DataFrame) -> None:
    """Print the required exploratory data analysis summary."""

    print("\n========================")
    print("DATASET OVERVIEW")
    print("========================")
    print(f"Number of careers: {data_frame['Career'].nunique()}")
    print(f"Dataset shape: {data_frame.shape}")
    print("\nFirst few rows:")
    print(data_frame.head().to_string(index=False))
    print("\nMissing values:")
    print(data_frame.isna().sum().to_string())
    print(f"\nDuplicate rows: {data_frame.duplicated().sum()}")


def preprocess_dataset_skills(data_frame: pd.DataFrame) -> pd.DataFrame:
    """Create a cleaned text column for TF-IDF training."""

    processed_frame = data_frame.copy()
    processed_frame["Processed_Skills"] = processed_frame["Skills"].apply(preprocess_text)
    return processed_frame


def split_skill_phrases(skill_text: str) -> list[str]:
    """Split a skill string into individual phrases.

    The CSV uses comma-separated skill phrases, so we split on commas, semicolons,
    slashes, pipes, and newlines. Each phrase is normalized for comparison.
    """

    if not isinstance(skill_text, str):
        skill_text = "" if skill_text is None else str(skill_text)

    raw_parts = re.split(r"[,;/|\n]+", skill_text)
    cleaned_parts = [preprocess_skill_phrase(part) for part in raw_parts if preprocess_skill_phrase(part)]
    return cleaned_parts


def preprocess_user_skills(user_skills: Iterable[str]) -> str:
    """Turn three user-entered skills into one normalized sentence."""

    return preprocess_text(" ".join(skill for skill in user_skills if skill))


def get_matching_skills(user_skills: Iterable[str], career_skills: str) -> list[str]:
    """Return the normalized overlapping skills between a user and a career."""

    user_skill_set = set(split_skill_phrases(", ".join(user_skills)))
    career_skill_set = set(split_skill_phrases(career_skills))
    matched_skills = sorted(user_skill_set.intersection(career_skill_set))

    if matched_skills:
        return matched_skills

    user_tokens = set(preprocess_skill_phrase(" ".join(user_skills)).split())
    career_tokens = set(preprocess_skill_phrase(career_skills).split())
    return sorted(user_tokens.intersection(career_tokens))


def confidence_label(similarity_score: float) -> str:
    """Convert a similarity score into a beginner-friendly confidence label."""

    if similarity_score > 0.75:
        return "High"
    if similarity_score >= 0.45:
        return "Medium"
    return "Low"


def explain_recommendation(career: str, user_skills: Sequence[str], matching_skills: Sequence[str]) -> str:
    """Create a plain-English explanation for a recommendation."""

    if matching_skills:
        joined_matches = ", ".join(matching_skills)
        return (
            f"Because your profile contains {joined_matches}, which strongly overlaps with the "
            f"{career} skill profile."
        )

    joined_user_skills = ", ".join(user_skills)
    return (
        f"This role is still a good fallback because your profile mentions {joined_user_skills}, "
        f"which are commonly useful for {career}."
    )


def get_fallback_recommendations(data_frame: pd.DataFrame, top_n: int = 3) -> list[str]:
    """Return curated trending careers for cold-start scenarios."""

    career_lookup = {career.lower(): career for career in data_frame["Career"].tolist()}
    fallback_results: list[str] = []

    for career_name in TRENDING_CAREERS:
        matched_career = career_lookup.get(career_name.lower())
        if matched_career and matched_career not in fallback_results:
            fallback_results.append(matched_career)
        if len(fallback_results) == top_n:
            return fallback_results

    if len(fallback_results) < top_n:
        remaining_careers = [
            career for career in data_frame["Career"].tolist() if career not in fallback_results
        ]
        fallback_results.extend(remaining_careers[: top_n - len(fallback_results)])

    return fallback_results[:top_n]


def save_similarity_chart(top_recommendations: pd.DataFrame, output_path: str) -> None:
    """Save a horizontal bar chart for the recommendation scores."""

    if top_recommendations.empty:
        return

    import matplotlib.pyplot as plt

    chart_frame = top_recommendations.sort_values("Similarity Score", ascending=True)
    plt.figure(figsize=(10, 6))
    plt.barh(chart_frame["Career"], chart_frame["Similarity Score"], color="#2c7be5")
    plt.xlabel("Similarity Score")
    plt.ylabel("Career")
    plt.title("Top Recommendation Similarity Scores")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def print_recommendation_block(
    career: str,
    similarity_score: float,
    matching_skills: Sequence[str],
    user_skills: Sequence[str],
) -> None:
    """Print a single recommendation in the required output format."""

    print("---")
    print(career)
    print(f"Similarity Score: {similarity_score:.4f}")
    print(f"Confidence: {confidence_label(similarity_score)}")
    print(f"Matching Skills: {', '.join(matching_skills) if matching_skills else 'None'}")
    print(f"Why: {explain_recommendation(career, user_skills, matching_skills)}")
