
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


TEXT_COLUMN_CANDIDATES = (
    "narrative",
    "complaint",
    "complaint_text",
    "text",
    "description",
)


# --------------------------------------------------
# 1. Detect complaint text column
# --------------------------------------------------

def detect_text_column(df: pd.DataFrame) -> str | None:
    """
    Detect a column containing meaningful complaint text.
    Avoid selecting numeric or empty columns.
    """

    if df.empty or len(df.columns) == 0:
        return None

    # Check commonly used complaint text column names first.
    for col in TEXT_COLUMN_CANDIDATES:
        if col in df.columns:
            values = df[col].dropna().astype(str).str.strip()

            if not values.empty and values.str.len().gt(0).any():
                return col

    # Check other text columns.
    object_cols = df.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    for col in object_cols:
        values = df[col].dropna().astype(str).str.strip()
        meaningful = values[values.str.len() >= 10]

        if len(meaningful) >= 2:
            return col

    return None


# --------------------------------------------------
# 2. Load and clean dataset
# --------------------------------------------------

def load_and_clean_dataframe(
    df: pd.DataFrame,
    text_column: str
) -> pd.DataFrame:
    """
    Keep usable complaint text and preserve other columns.
    Remove empty and duplicate complaint texts.
    """

    if text_column not in df.columns:
        raise ValueError(
            f"Column '{text_column}' was not found in the CSV."
        )

    out = df.copy()

    out[text_column] = (
        out[text_column]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    out = out[out[text_column].str.len() > 0].copy()

    out["_original_row"] = out.index

    out = out.drop_duplicates(
        subset=[text_column]
    ).reset_index(drop=True)

    return out


# --------------------------------------------------
# 3. Improved text normalization
# --------------------------------------------------

def normalize_text(text: str) -> str:
    """
    Normalize complaint text and remove selected
    repeated legal and generic complaint phrases.
    """

    text = str(text).lower()

    # Remove URLs.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Remove common repeated boilerplate phrases.
    boilerplate_phrases = [
        r"fair credit reporting act",
        r"fair debt collection practice act",
        r"consumer financial protection bureau",
        r"credit reporting agency",
        r"credit bureau",
        r"within five business days",
        r"requested investigation",
        r"filed complaint",
        r"formal complaint",
    ]

    for phrase in boilerplate_phrases:
        text = re.sub(
            phrase,
            " ",
            text
        )

    # Remove unnecessary special characters.
    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    # Remove extra spaces.
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# --------------------------------------------------
# 4. TF-IDF and K-Means clustering
# --------------------------------------------------

def fit_clusters(
    df: pd.DataFrame,
    text_column: str,
    n_clusters: int = 6,
    max_features: int = 15000,
    min_df: int = 3,
    max_df: float = 0.95,
    random_state: int = 42,
):
    """
    Convert complaint text into TF-IDF features
    and group complaints using K-Means.
    """

    if text_column not in df.columns:
        raise ValueError(
            "Selected complaint text column was not found."
        )

    if df.empty:
        raise ValueError(
            "No complaint records are available for clustering."
        )

    texts = df[text_column].map(normalize_text)

    # Remove text that becomes empty after normalization.
    valid_mask = texts.str.len() > 0
    texts = texts[valid_mask]

    if len(texts) < 2:
        raise ValueError(
            "At least two non-empty complaint texts are required."
        )

    if n_clusters < 2 or n_clusters >= len(texts):
        raise ValueError(
            "Number of clusters must be at least 2 "
            "and smaller than the number of valid complaints."
        )

    # Adjust min_df for smaller datasets.
    safe_min_df = min(
        min_df,
        max(1, len(texts) // 2)
    )

    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=safe_min_df,
            max_df=max_df,
            sublinear_tf=True,
        )

        matrix = vectorizer.fit_transform(texts)

    except ValueError as exc:
        error_message = str(exc).lower()

        if (
            "after pruning" in error_message
            or "empty vocabulary" in error_message
        ):
            raise ValueError(
                "Not enough meaningful words were found in the "
                "uploaded complaints. Please upload a CSV containing "
                "more descriptive complaint text."
            ) from exc

        raise

    if matrix.shape[1] == 0:
        raise ValueError(
            "No usable words were found. Please check the "
            "selected complaint text column."
        )

    # Run K-Means clustering.
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
        max_iter=150,
    )

    labels = model.fit_predict(matrix)

    # Preserve alignment if any rows became empty.
    cleaned_df = df.loc[texts.index].reset_index(drop=True)

    return vectorizer, matrix, model, labels


# --------------------------------------------------
# 5. Extract cluster keywords
# --------------------------------------------------

def get_cluster_keywords(
    vectorizer: TfidfVectorizer,
    model: KMeans,
    top_n: int = 10
) -> dict[int, list[str]]:
    """
    Extract the most important terms from each cluster.
    """

    terms = np.asarray(
        vectorizer.get_feature_names_out()
    )

    result = {}

    for cluster_id, center in enumerate(
        model.cluster_centers_
    ):
        top_indices = center.argsort()[::-1][:top_n]

        result[cluster_id] = terms[
            top_indices
        ].tolist()

    return result


# --------------------------------------------------
# 6. Evaluate different K values
# --------------------------------------------------

def evaluate_k(
    matrix,
    k_values: Iterable[int],
    sample_size: int = 5000,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Calculate inertia and sampled silhouette scores
    for different K values.
    """

    rows = []

    rng = np.random.RandomState(random_state)

    if matrix.shape[0] > sample_size:
        sample_indices = rng.choice(
            matrix.shape[0],
            size=sample_size,
            replace=False
        )

        sample = matrix[sample_indices]

    else:
        sample = matrix

    if sample.shape[0] < 3:
        return pd.DataFrame(
            columns=["k", "inertia", "silhouette"]
        )

    for k in k_values:

        if k < 2 or k >= sample.shape[0]:
            continue

        model = KMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=3,
            max_iter=100
        )

        labels = model.fit_predict(sample)

        unique_labels = len(set(labels))

        if unique_labels < 2 or unique_labels >= len(labels):
            score = np.nan
        else:
            score = silhouette_score(
                sample,
                labels,
                metric="cosine",
                sample_size=min(2000, sample.shape[0]),
                random_state=random_state
            )

        rows.append({
            "k": k,
            "inertia": float(model.inertia_),
            "silhouette": float(score)
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# 7. Find representative complaints
# --------------------------------------------------

def representative_examples(
    df: pd.DataFrame,
    matrix,
    labels,
    per_cluster: int = 3
) -> dict[int, list[str]]:
    """
    Select complaints closest to each cluster centroid.
    """

    examples: dict[int, list[str]] = {}

    for cluster_id in sorted(set(labels)):

        positions = np.flatnonzero(
            np.asarray(labels) == cluster_id
        )

        if len(positions) == 0:
            examples[int(cluster_id)] = []
            continue

        # Calculate cluster centroid.
        centroid = matrix[positions].mean(axis=0)

        # Calculate similarity to the centroid.
        similarities = cosine_similarity(
            matrix[positions],
            np.asarray(centroid)
        ).ravel()

        chosen = positions[
            np.argsort(similarities)[::-1][:per_cluster]
        ]

        examples[int(cluster_id)] = (
            df.iloc[chosen]["_display_text"].tolist()
        )

    return examples
