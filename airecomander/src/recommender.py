"""Content-based career recommendation engine.

This script trains a TF-IDF model over career skill profiles and then
recommends the best matching technology career paths for a user-entered
skill profile.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .utils import (
    clean_dataset,
    display_dataset_overview,
    ensure_directory,
    get_fallback_recommendations,
    get_matching_skills,
    load_dataset,
    preprocess_dataset_skills,
    preprocess_user_skills,
    print_recommendation_block,
    save_similarity_chart,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "data" / "raw_skills.csv"
OUTPUT_DIR = PROJECT_DIR / "output"
CHART_PATH = OUTPUT_DIR / "similarity_scores.png"
TOP_N_RECOMMENDATIONS = 3
TOP_CHART_RECOMMENDATIONS = 10


def ask_for_user_skills() -> list[str]:
    """Collect exactly three technical skills from the user."""

    print("\nEnter exactly 3 technical skills.")
    user_skills: list[str] = []
    for index in range(1, 4):
        skill = input(f"Skill {index}: ").strip()
        while not skill:
            print("Skill cannot be empty. Please enter a valid technical skill.")
            skill = input(f"Skill {index}: ").strip()
        user_skills.append(skill)
    return user_skills


def build_tfidf_model(processed_frame: pd.DataFrame) -> tuple[TfidfVectorizer, object]:
    """Fit TF-IDF on the career skill corpus."""

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
    )
    tfidf_matrix = vectorizer.fit_transform(processed_frame["Processed_Skills"])
    return vectorizer, tfidf_matrix


def explain_tfidf(vectorizer: TfidfVectorizer, tfidf_matrix: object) -> None:
    """Print a beginner-friendly explanation of the TF-IDF representation."""

    print("\n========================")
    print("TF-IDF FEATURE ENGINEERING")
    print("========================")
    print("TF-IDF is better than binary encoding because it preserves both term frequency and rarity.")
    print("Term Frequency measures how often a word appears in one career description.")
    print("Inverse Document Frequency lowers the importance of words that appear in many careers.")
    print("The final weight is the product of TF and IDF, so important but distinctive skills get higher values.")
    print("TF-IDF also creates a sparse matrix, which is efficient for large text data because most cells are zero.")
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Matrix dimensions: {tfidf_matrix.shape}")
    print("Binary encoding only says whether a term exists. TF-IDF says how important that term is.")


def explain_cosine_similarity() -> None:
    """Explain the similarity metric used by the recommender."""

    print("\n========================")
    print("SIMILARITY CALCULATION")
    print("========================")
    print("Cosine similarity measures the angle between two vectors, not the raw distance.")
    print("Formula: dot(A, B) / (||A|| x ||B||)")
    print("A score of 0 means no overlap, 0.5 means partial overlap, and 1 means identical direction.")
    print("Euclidean distance performs poorly for text vectors because TF-IDF vectors are sparse and high-dimensional.")
    print("A long vector can look far away even when the important terms overlap strongly.")


def build_similarity_report(
    data_frame: pd.DataFrame,
    user_skills: list[str],
    vectorizer: TfidfVectorizer,
    tfidf_matrix: object,
) -> pd.DataFrame:
    """Create the full similarity ranking against all careers."""

    user_sentence = preprocess_user_skills(user_skills)
    print("\n========================")
    print("USER PROFILE")
    print("========================")
    print(f"Raw user skills: {', '.join(user_skills)}")
    print(f"Preprocessed user sentence: {user_sentence}")
    print("The vectorizer is not fit again for the user because the model vocabulary must stay consistent.")

    user_vector = vectorizer.transform([user_sentence])
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()

    recommendation_frame = pd.DataFrame(
        {
            "Career": data_frame["Career"],
            "Similarity Score": similarity_scores,
            "Career Skills": data_frame["Skills"],
        }
    ).sort_values("Similarity Score", ascending=False).reset_index(drop=True)

    print("\n========================")
    print("ALL SIMILARITY SCORES")
    print("========================")
    print(recommendation_frame[["Career", "Similarity Score"]].to_string(index=False))

    return recommendation_frame


def display_top_recommendations(
    recommendation_frame: pd.DataFrame,
    user_skills: list[str],
) -> None:
    """Show either the top-N matches or a cold-start fallback."""

    print("\n========================")
    print("TOP RECOMMENDATIONS")
    print("========================")

    if recommendation_frame["Similarity Score"].max() == 0:
        print("No direct match found.")
        fallback_careers = get_fallback_recommendations(recommendation_frame, top_n=TOP_N_RECOMMENDATIONS)
        for career_name in fallback_careers:
            career_row = recommendation_frame[recommendation_frame["Career"] == career_name].iloc[0]
            matched_skills = get_matching_skills(user_skills, career_row["Career Skills"])
            print_recommendation_block(
                career=career_row["Career"],
                similarity_score=float(career_row["Similarity Score"]),
                matching_skills=matched_skills,
                user_skills=user_skills,
            )
        print("Cold start fallback works because it still provides useful career options when no direct text match exists.")
        return

    for _, row in recommendation_frame.head(TOP_N_RECOMMENDATIONS).iterrows():
        matched_skills = get_matching_skills(user_skills, row["Career Skills"])
        print_recommendation_block(
            career=row["Career"],
            similarity_score=float(row["Similarity Score"]),
            matching_skills=matched_skills,
            user_skills=user_skills,
        )


def save_visualization(recommendation_frame: pd.DataFrame) -> None:
    """Save a horizontal bar chart for the top 10 recommendations."""

    top_frame = recommendation_frame.head(TOP_CHART_RECOMMENDATIONS)[["Career", "Similarity Score"]]
    save_similarity_chart(top_frame, str(CHART_PATH))
    if not top_frame.empty:
        print(f"\nSimilarity chart saved to: {CHART_PATH}")


def run_recommendation_loop() -> None:
    """Run the interactive recommendation loop until the user exits."""

    ensure_directory(str(OUTPUT_DIR))
    raw_data = load_dataset(str(DATASET_PATH))
    cleaned_data = clean_dataset(raw_data)
    display_dataset_overview(cleaned_data)

    processed_data = preprocess_dataset_skills(cleaned_data)
    vectorizer, tfidf_matrix = build_tfidf_model(processed_data)
    explain_tfidf(vectorizer, tfidf_matrix)
    explain_cosine_similarity()

    while True:
        user_skills = ask_for_user_skills()
        recommendation_frame = build_similarity_report(
            data_frame=processed_data,
            user_skills=user_skills,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
        )
        display_top_recommendations(recommendation_frame, user_skills)
        save_visualization(recommendation_frame)

        another_search = input("\nWould you like another recommendation? (Y/N): ").strip().lower()
        if another_search != "y":
            print("Exiting recommendation engine. Goodbye.")
            break


def main() -> None:
    """Program entry point."""

    run_recommendation_loop()


if __name__ == "__main__":
    main()
