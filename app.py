
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.analysis import (  # noqa: E402
    detect_text_column,
    evaluate_k,
    fit_clusters,
    get_cluster_keywords,
    load_and_clean_dataframe,
    normalize_text,
    representative_examples,
)

st.set_page_config(
    page_title="Customer Complaint Theme Finder",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 Customer Complaint Theme Finder")
st.caption(
    "Discover recurring themes in customer complaints "
    "using TF-IDF and K-Means clustering."
)


@st.cache_data(show_spinner=False)
def read_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(
        io.BytesIO(file_bytes),
        low_memory=False,
    )


@st.cache_data(show_spinner=False)
def read_default_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(
        path,
        low_memory=False,
    )


# ---------------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------------

upload = st.sidebar.file_uploader(
    "Upload another complaints CSV (optional)",
    type=["csv"],
)

try:
    if upload is not None:
        raw_df = read_csv_bytes(upload.getvalue())
        source_label = upload.name

    else:
        bundled = ROOT / "data" / "complaints_processed.csv"

        if not bundled.exists():
            st.error(
                "Bundled dataset not found. Put "
                "complaints_processed.csv inside the data folder "
                "or upload a CSV."
            )
            st.stop()

        raw_df = read_default_csv(str(bundled))
        source_label = (
            "Bundled Kaggle dataset: complaints_processed.csv"
        )

except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()


# ---------------------------------------------------------
# VALIDATE DATASET
# ---------------------------------------------------------

if raw_df.empty:
    st.error("The CSV contains no records.")
    st.stop()

if len(raw_df.columns) == 0:
    st.error("The CSV has no columns.")
    st.stop()


# ---------------------------------------------------------
# ANALYSIS SETTINGS
# ---------------------------------------------------------

st.sidebar.header("Analysis settings")

text_guess = detect_text_column(raw_df)

# NEW: Stop if no suitable text column is detected.
if text_guess is None:
    st.error(
        "No valid complaint text column was found in the CSV."
    )

    st.warning(
        "Please upload a CSV containing descriptive complaint "
        "text, such as narrative, complaint, complaint_text, "
        "text, or description."
    )
    st.stop()

text_default = list(raw_df.columns).index(text_guess)

text_column = st.sidebar.selectbox(
    "Complaint text column",
    raw_df.columns.tolist(),
    index=text_default,
)

# NEW: Validate the selected column before cleaning.
selected_text = (
    raw_df[text_column]
    .fillna("")
    .astype(str)
    .str.strip()
)

meaningful_text = selected_text[
    selected_text.str.len() >= 10
]

if len(meaningful_text) < 2:
    st.error(
        "The selected column does not contain enough meaningful "
        "complaint text. Please choose another column or upload "
        "a CSV with descriptive complaints."
    )
    st.stop()


# ---------------------------------------------------------
# CLEAN DATA
# ---------------------------------------------------------

try:
    clean_df = load_and_clean_dataframe(
        raw_df,
        text_column,
    )

except Exception as exc:
    st.error(f"Could not clean the complaint data: {exc}")
    st.stop()

if clean_df.empty:
    st.error(
        "No non-empty complaint text remains after cleaning."
    )
    st.stop()


# NEW: Remove text that becomes empty after normalization.
clean_df = clean_df[
    clean_df[text_column].map(normalize_text).str.len() > 0
].copy()

clean_df = clean_df.reset_index(drop=True)

if len(clean_df) < 3:
    st.error(
        "At least three meaningful complaint records are required "
        "for clustering. Please upload more complaint data."
    )
    st.stop()

clean_df["_display_text"] = clean_df[text_column].astype(str)

clean_df["_text_length"] = (
    clean_df[text_column]
    .astype(str)
    .str.len()
)


# ---------------------------------------------------------
# SAMPLING AND CLUSTER SETTINGS
# ---------------------------------------------------------

max_rows = len(clean_df)

default_sample = min(20000, max_rows)

sample_size = (
    st.sidebar.slider(
        "Complaints to cluster",
        min_value=min(500, max_rows),
        max_value=max_rows,
        value=max(
            min(500, max_rows),
            default_sample,
        ),
        step=max(
            1,
            min(5000, max_rows // 20 or 1),
        ),
    )
    if max_rows > 500
    else max_rows
)

n_clusters = st.sidebar.slider(
    "Number of clusters (K)",
    min_value=2,
    max_value=min(15, sample_size - 1),
    value=min(6, min(15, sample_size - 1)),
)

max_features = st.sidebar.select_slider(
    "Maximum TF-IDF features",
    options=[3000, 5000, 10000, 15000, 20000],
    value=15000,
)

run = st.sidebar.button(
    "🚀 Find complaint themes",
    type="primary",
    use_container_width=True,
)

evaluate_button = st.sidebar.button(
    "📊 Compare K values (2–8)",
    use_container_width=True,
)


# ---------------------------------------------------------
# DATA SOURCE INFORMATION
# ---------------------------------------------------------

st.info(
    f"**Data source:** {source_label} · "
    f"**Rows in CSV:** {len(raw_df):,} · "
    f"**Usable unique complaints:** {len(clean_df):,}"
)


# ---------------------------------------------------------
# DATASET OVERVIEW
# ---------------------------------------------------------

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Rows in source",
    f"{len(raw_df):,}",
)

c2.metric(
    "Usable unique complaints",
    f"{len(clean_df):,}",
)

c3.metric(
    "Missing text rows",
    f"{raw_df[text_column].isna().sum():,}",
)

c4.metric(
    "Duplicate complaint texts",
    f"{raw_df[text_column].dropna().astype(str).duplicated().sum():,}",
)


# ---------------------------------------------------------
# PREVIEW DATASET
# ---------------------------------------------------------

with st.expander("Preview dataset", expanded=False):
    st.dataframe(
        raw_df.head(10),
        use_container_width=True,
    )


# ---------------------------------------------------------
# COMPLAINT TEXT LENGTH DISTRIBUTION
# ---------------------------------------------------------

with st.expander(
    "Complaint text length distribution",
    expanded=False,
):

    fig, ax = plt.subplots(figsize=(9, 3.5))

    sns.histplot(
        clean_df["_text_length"].clip(upper=5000),
        bins=40,
        ax=ax,
    )

    ax.set_title(
        "Complaint narrative length "
        "(values capped at 5,000 characters for readability)"
    )

    ax.set_xlabel("Characters")
    ax.set_ylabel("Number of complaints")

    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------
# PRODUCT CATEGORY EXPLORATION
# ---------------------------------------------------------

with st.expander(
    "Explore existing product categories "
    "(not used to train clusters)",
    expanded=False,
):

    if "product" in clean_df.columns:

        counts = (
            clean_df["product"]
            .value_counts()
            .rename_axis("product")
            .reset_index(name="complaints")
        )

        st.dataframe(
            counts,
            use_container_width=True,
            hide_index=True,
        )

        fig, ax = plt.subplots(figsize=(9, 4))

        sns.barplot(
            data=counts,
            x="complaints",
            y="product",
            ax=ax,
        )

        ax.set_title(
            "Existing product category distribution"
        )

        ax.set_xlabel("Number of complaints")
        ax.set_ylabel("Product")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.write(
            "No product column found. Clustering will use "
            "only the selected complaint text."
        )


# ---------------------------------------------------------
# COMPARE K VALUES
# ---------------------------------------------------------

if evaluate_button:

    eval_df = clean_df.sample(
        n=min(sample_size, len(clean_df), 5000),
        random_state=42,
    ).reset_index(drop=True)

    with st.spinner(
        "Comparing K values on a sample of up to "
        "5,000 complaints..."
    ):

        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            eval_vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=max_features,
                min_df=min(
                    3,
                    max(1, len(eval_df) // 2),
                ),
                max_df=0.95,
                sublinear_tf=True,
            )

            eval_matrix = eval_vectorizer.fit_transform(
                eval_df[text_column].map(normalize_text)
            )

            eval_result = evaluate_k(
                eval_matrix,
                range(
                    2,
                    min(9, eval_matrix.shape[0]),
                ),
            )

            st.session_state["k_evaluation"] = eval_result

        except Exception as exc:
            st.error(
                f"Could not compare K values: {exc}"
            )


# ---------------------------------------------------------
# DISPLAY K EVALUATION
# ---------------------------------------------------------

if "k_evaluation" in st.session_state:

    st.subheader(
        "Choosing the number of clusters (K)"
    )

    st.caption(
        "These diagnostics are calculated on a reproducible "
        "sample of up to 5,000 complaints. Use them as guidance, "
        "then inspect cluster keywords and examples."
    )

    eval_result = st.session_state["k_evaluation"]

    st.dataframe(
        eval_result.round(4),
        use_container_width=True,
        hide_index=True,
    )

    e1, e2 = st.columns(2)

    with e1:

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ax.plot(
            eval_result["k"],
            eval_result["inertia"],
            marker="o",
        )

        ax.set_title("Elbow method")
        ax.set_xlabel("Number of clusters (K)")
        ax.set_ylabel("Inertia")

        st.pyplot(fig)
        plt.close(fig)

    with e2:

        fig, ax = plt.subplots(figsize=(6, 3.5))

        ax.plot(
            eval_result["k"],
            eval_result["silhouette"],
            marker="o",
        )

        ax.set_title("Silhouette score (cosine distance)")
        ax.set_xlabel("Number of clusters (K)")
        ax.set_ylabel("Silhouette score")

        st.pyplot(fig)
        plt.close(fig)


# ---------------------------------------------------------
# RUN CLUSTERING
# ---------------------------------------------------------

if run:

    work_df = clean_df.sample(
        n=min(sample_size, len(clean_df)),
        random_state=42,
    ).reset_index(drop=True)

    with st.spinner(
        f"Vectorizing and clustering {len(work_df):,} "
        "complaints. This may take a few minutes..."
    ):

        try:

            vectorizer, matrix, model, labels = fit_clusters(
                work_df,
                text_column,
                n_clusters=n_clusters,
                max_features=max_features,
            )

            # NEW: Ensure labels match the complaint records.
            if len(labels) != len(work_df):
                st.error(
                    "Cluster labels do not match the number "
                    "of complaint records. Please check the text data."
                )
                st.stop()

        except Exception as exc:
            st.error(f"Clustering failed: {exc}")
            st.stop()

    work_df["cluster"] = labels

    st.session_state["result_df"] = work_df

    st.session_state["keywords"] = get_cluster_keywords(
        vectorizer,
        model,
        top_n=10,
    )

    st.session_state["examples"] = representative_examples(
        work_df,
        matrix,
        labels,
        per_cluster=3,
    )

    st.session_state["cluster_counts"] = (
        work_df["cluster"]
        .value_counts()
        .sort_index()
    )

    st.session_state["inertia"] = float(model.inertia_)

    st.session_state["matrix_shape"] = matrix.shape

    st.session_state["k"] = n_clusters

    st.session_state["text_column"] = text_column

    st.session_state["source_label"] = source_label


# ---------------------------------------------------------
# INITIAL SCREEN
# ---------------------------------------------------------

if "result_df" not in st.session_state:

    st.subheader("How it works")

    st.markdown(
        """
        1. **Text cleaning:** remove empty and duplicate complaint narratives.
        2. **TF-IDF:** represent each complaint using important words and phrases.
        3. **K-Means:** group complaints with similar TF-IDF patterns.
           No predefined labels are used to create the groups.
        4. **Interpretation:** inspect top terms and representative
           complaints to understand each theme.
        """
    )

    st.warning(
        "Choose your settings in the sidebar and click "
        "**Find complaint themes** to run the analysis."
    )

    st.stop()


# ---------------------------------------------------------
# CLUSTERING RESULTS
# ---------------------------------------------------------

result_df = st.session_state["result_df"]

keywords = st.session_state["keywords"]

examples = st.session_state["examples"]

counts = st.session_state["cluster_counts"]


st.divider()

st.header("Clustering results")

a, b, c = st.columns(3)

a.metric(
    "Clusters discovered",
    st.session_state["k"],
)

b.metric(
    "Complaints clustered",
    f"{len(result_df):,}",
)

c.metric(
    "TF-IDF features",
    f"{st.session_state['matrix_shape'][1]:,}",
)


# ---------------------------------------------------------
# CLUSTER DISTRIBUTION
# ---------------------------------------------------------

left, right = st.columns([1.2, 1])

with left:

    st.subheader("Complaints per cluster")

    count_df = (
        counts.rename("complaints")
        .rename_axis("cluster")
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(8, 4))

    sns.barplot(
        data=count_df,
        x="cluster",
        y="complaints",
        color="#4C78A8",
        ax=ax,
    )

    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of complaints")
    ax.set_title("Cluster size distribution")

    st.pyplot(fig)
    plt.close(fig)


with right:

    st.subheader("Cluster size summary")

    st.dataframe(
        count_df,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"K-Means inertia: "
        f"{st.session_state['inertia']:,.2f} "
        "(lower is not automatically better across different K values)."
    )


# ---------------------------------------------------------
# UNDERSTAND EACH DISCOVERED THEME
# ---------------------------------------------------------

st.subheader("Understand each discovered theme")

for cluster_id in sorted(keywords):

    with st.expander(
        f"Cluster {cluster_id} · "
        f"{int(counts.get(cluster_id, 0)):,} complaints",
        expanded=(cluster_id == 0),
    ):

        st.markdown("**Top terms**")

        st.write(
            " · ".join(keywords[cluster_id])
        )

        st.markdown("**Representative complaints**")

        for i, example in enumerate(
            examples.get(cluster_id, []),
            start=1,
        ):

            st.write(
                f"{i}. {example[:900]}"
                f"{'…' if len(example) > 900 else ''}"
            )


# ---------------------------------------------------------
# PRODUCT AND CLUSTER COMPARISON
# ---------------------------------------------------------

if "product" in result_df.columns:

    st.subheader(
        "Compare discovered clusters with existing product labels"
    )

    st.caption(
        "The product column was not supplied to TF-IDF or "
        "K-Means. This cross-tab is only a post-clustering comparison."
    )

    crosstab = pd.crosstab(
        result_df["cluster"],
        result_df["product"],
    )

    st.dataframe(
        crosstab,
        use_container_width=True,
    )


# ---------------------------------------------------------
# INSPECT AND DOWNLOAD
# ---------------------------------------------------------

st.subheader("Inspect and download clustered complaints")

filter_cluster = st.selectbox(
    "Filter by cluster",
    ["All clusters"]
    + [
        int(x)
        for x in sorted(result_df["cluster"].unique())
    ],
)

view_df = (
    result_df
    if filter_cluster == "All clusters"
    else result_df[
        result_df["cluster"] == filter_cluster
    ]
)

st.dataframe(
    view_df.drop(
        columns=["_display_text", "_original_row"],
        errors="ignore",
    ).head(500),
    use_container_width=True,
    height=320,
)

csv_bytes = (
    result_df.drop(
        columns=["_display_text"],
        errors="ignore",
    )
    .to_csv(index=False)
    .encode("utf-8")
)

st.download_button(
    "⬇️ Download clustered complaints CSV",
    data=csv_bytes,
    file_name="complaints_with_clusters.csv",
    mime="text/csv",
)


# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------

st.caption(
    "Note: clusters are discovered from text similarity, "
    "not verified ground-truth topics. Read representative "
    "examples before assigning a business meaning to a cluster."
)
