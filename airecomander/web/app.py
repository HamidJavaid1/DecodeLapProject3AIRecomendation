"""Flask web application for the career recommendation engine."""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from jinja2 import FileSystemLoader

from src.engine import build_engine, recommend_careers
from src.utils import TRENDING_CAREERS

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "data" / "raw_skills.csv"

app = Flask(
    __name__,
    static_folder=str(PROJECT_DIR / "static"),
    static_url_path="/static",
)
app.jinja_loader = FileSystemLoader(str(PROJECT_DIR / "templates"))
engine = build_engine(DATASET_PATH)


@app.get("/")
def index() -> str:
    """Render the single-page recommendation interface."""

    return render_template(
        "index.html",
        trending_careers=TRENDING_CAREERS,
        career_count=int(engine.data_frame["Career"].nunique()),
        vocabulary_size=len(engine.vectorizer.vocabulary_),
    )


@app.post("/api/recommend")
def recommend() -> tuple[object, int]:
    """Return recommendations as JSON for the browser UI."""

    payload = request.get_json(silent=True) or {}
    skills = payload.get("skills", [])

    if not isinstance(skills, list):
        return jsonify({"error": "skills must be a list of exactly 3 items"}), 400

    normalized_skills = [str(skill).strip() for skill in skills if str(skill).strip()]
    if len(normalized_skills) != 3:
        return jsonify({"error": "Please enter exactly 3 technical skills."}), 400

    result = recommend_careers(engine, normalized_skills, top_n=3)
    top_frame = result["top_frame"]

    recommendations = []
    for _, row in top_frame.iterrows():
        recommendations.append(
            {
                "career": row["Career"],
                "similarity_score": round(float(row["Similarity Score"]), 4),
                "confidence": (
                    "High" if float(row["Similarity Score"]) > 0.75 else
                    "Medium" if float(row["Similarity Score"]) >= 0.45 else
                    "Low"
                ),
                "matching_skills": row["Matching Skills"],
                "career_skills": [skill.strip() for skill in str(row["Career Skills"]).split(",")],
                "explanation": row["Explanation"],
            }
        )

    return jsonify(
        {
            "cold_start": bool(result["cold_start"]),
            "user_sentence": result["user_sentence"],
            "recommendations": recommendations,
            "top_careers": [item["career"] for item in recommendations],
            "trending_careers": TRENDING_CAREERS,
        }
    ), 200


if __name__ == "__main__":
    app.run(debug=True)
