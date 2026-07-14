# AI Recommendation Engine - Tech Stack Career Recommender

A beginner-friendly, production-style content-based recommendation system that suggests technology career paths from a user's technical skills.

## Project Overview

This project builds a **content-based filtering** recommendation engine. Each career is treated as a text document made up of its required skills. The user's skills are turned into the same vector space, and the system finds the careers whose skill profiles are most similar.

The project now includes a web-based interface built with Flask, custom CSS animations, and a modern glassmorphism-inspired UI.

The system recommends careers such as Data Scientist, AI Engineer, Backend Developer, DevOps Engineer, Cloud Engineer, Cybersecurity Engineer, and more.

## Features

- Loads and cleans a CSV dataset with pandas
- Preprocesses text with reusable functions
- Builds TF-IDF features with scikit-learn
- Computes cosine similarity between user skills and career profiles
- Ranks all careers and returns the Top 3
- Handles cold start cases with a curated fallback list
- Highlights matching skills
- Shows confidence levels: High, Medium, Low
- Saves a horizontal bar chart with matplotlib
- Supports repeated searches without restarting
- Provides a web-based interface with animated cards and live scoring
- Includes a sample dataset with 30 career profiles

## Project Structure

```text
airecomender/
├── data/
│   └── raw_skills.csv
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── recommender.py
│   └── utils.py
├── recommender.py
├── web/
│   └── app.py
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── app.js
├── requirements.txt
├── README.md
└── output/
```

## Installation

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the terminal engine:

```bash
python recommender.py
```

3. Run the web app:

```bash
python web_app.py
```

Then open the local URL shown in the terminal.

## Dataset Format

The dataset must contain two columns:

- `Career`
- `Skills`

Example:

```csv
Career,Skills
Data Scientist,"Python, SQL, Pandas, NumPy, Statistics, Machine Learning, TensorFlow"
Backend Developer,"Node.js, Express, MongoDB, REST APIs, SQL, Docker, Authentication"
```

## Input -> Process -> Output Architecture

### Input
The user enters exactly 3 technical skills, for example:

- Python
- SQL
- Machine Learning

### Process
1. The dataset is loaded and cleaned.
2. Skills text is normalized with preprocessing.
3. TF-IDF converts every career profile into a sparse numerical vector.
4. The user's skill sentence is transformed with the same vectorizer.
5. Cosine similarity measures how close the user vector is to each career vector.
6. All careers are ranked from highest to lowest similarity.
7. The top recommendations are displayed with explanations and matched skills.

### Output
The script prints:

- Dataset summary
- TF-IDF vocabulary size
- Matrix dimensions
- All similarity scores
- Top 3 recommendations
- Confidence labels
- Matching skills
- Explanation text
- A saved matplotlib bar chart

## How TF-IDF Works

TF-IDF stands for **Term Frequency - Inverse Document Frequency**.

### Term Frequency
Term Frequency measures how often a term appears inside one career document.

### Inverse Document Frequency
Inverse Document Frequency reduces the weight of terms that appear in many careers and increases the weight of terms that are more distinctive.

### Weighting
The final TF-IDF value is:

$$
TF-IDF(t, d) = TF(t, d) \times IDF(t)
$$

This gives high weight to important skills that are common in one career but uncommon across the full dataset.

### Vocabulary Creation
TF-IDF builds a vocabulary from all unique terms and n-grams in the dataset.

### Sparse Matrix
The result is a sparse matrix because most careers do not contain most words. Sparse matrices are efficient and memory-friendly for text data.

### Why TF-IDF Is Better Than Binary Encoding
Binary encoding only says whether a skill exists or not. TF-IDF adds importance, rarity, and relative strength, which makes it much better for ranking careers based on text similarity.

## How Cosine Similarity Works

Cosine similarity compares the angle between two vectors.

$$
\text{cosine similarity} = \frac{A \cdot B}{||A|| \times ||B||}
$$

Where:

- `A` is the user skill vector
- `B` is a career vector
- `A · B` is the dot product
- `||A||` and `||B||` are vector magnitudes

### Score Meaning

- `0` means no overlap
- `0.5` means partial overlap
- `1` means identical direction

### Why Not Euclidean Distance
Euclidean distance performs poorly on text vectors because TF-IDF vectors are high-dimensional and sparse. Two documents can have a large geometric distance even if they share the same important keywords. Cosine similarity focuses on direction instead of raw distance, which is usually better for text.

## Cold Start Handling

If all similarity scores are zero, the engine prints:

> No direct match found.

Then it recommends a curated set of trending careers such as:

- AI Engineer
- Cloud Engineer
- Cybersecurity Engineer

This solves the cold start problem because the system still returns useful suggestions even when there is no direct textual overlap.

## Example Output

```text
========================
DATASET OVERVIEW
========================
Number of careers: 30
Dataset shape: (30, 2)

========================
TOP RECOMMENDATIONS
========================
---
Data Scientist
Similarity Score: 0.4821
Confidence: Medium
Matching Skills: python, sql
Why: Because your profile contains python, sql, which strongly overlaps with the Data Scientist skill profile.
```

## Similarity Visualization

The script saves a horizontal bar chart of the top 10 similarity scores to:

```text
project/output/similarity_scores.png
```

## Flowchart

```text
+------------------+
|   User Skills    |
|  Skill 1..3      |
+--------+---------+
         |
         v
+------------------+
| Preprocess Text  |
| lowercase, clean |
+--------+---------+
         |
         v
+------------------+
|   TF-IDF Model   |
| dataset vectors  |
+--------+---------+
         |
         v
+------------------+
| Cosine Similarity|
| user vs careers  |
+--------+---------+
         |
         v
+------------------+
| Rank Careers     |
| Top-N output     |
+--------+---------+
         |
         v
+------------------+
| Cold Start Fallback|
| if scores are 0  |
+------------------+
```

## Screenshots Placeholder

Add screenshots here after running the project locally.

- `output/similarity_scores.png`
- Terminal output screenshot

## Web UI Highlights

- Animated gradient background
- Glassmorphism panels
- Hover and focus transitions
- Animated score bars
- Live recommendation cards
- Responsive layout for desktop and mobile
- Cold-start fallback messaging in the browser

## Future Improvements

- Allow weighted skill inputs
- Expand the dataset with more careers and synonyms
- Add semantic embeddings for richer matching
- Save trained models to disk with joblib
- Add unit tests for preprocessing and ranking logic

## Professional Folder Layout

This version keeps the user-facing entry point at the project root, but the real implementation lives under `src/`. That makes the code easier to maintain, easier to extend, and more aligned with production Python projects.

## Notes for Beginners

The most important design choice is that the user and the dataset must be converted using the **same TF-IDF vectorizer**. If you fit a new vectorizer on the user input, the vocabulary changes and the vectors no longer live in the same feature space.

