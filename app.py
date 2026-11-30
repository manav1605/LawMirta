from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "court_cases_summary.csv"

st.set_page_config(page_title="LawMitra — Case Explorer", page_icon="⚖️", layout="wide")

st.title("⚖️ LawMitra — Legal Case Explorer")
st.caption(
    "A research prototype that finds similar case summaries in the supplied dataset. "
    "It does not provide legal advice or verified legal-section predictions."
)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    required = {"Summary", "Case Type", "Sections"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    data = data.dropna(subset=["Summary"]).copy()
    data["Summary"] = data["Summary"].astype(str).str.strip()
    data = data[data["Summary"] != ""].reset_index(drop=True)
    return data

@st.cache_resource
def build_search_index(summaries):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    matrix = vectorizer.fit_transform(summaries)
    index = NearestNeighbors(metric="cosine", algorithm="brute")
    index.fit(matrix)
    return vectorizer, matrix, index

try:
    df = load_data()
    vectorizer, matrix, index = build_search_index(tuple(df["Summary"].tolist()))
except Exception as exc:
    st.error(f"Could not load the project dataset: {exc}")
    st.stop()

with st.sidebar:
    st.header("Dataset")
    st.metric("Available case summaries", len(df))
    st.write("Case-type counts")
    st.dataframe(
        df["Case Type"].fillna("Not specified").value_counts().rename_axis("Case type").reset_index(name="Cases"),
        hide_index=True,
        use_container_width=True
    )
    st.divider()
    st.caption("Dataset source: the project CSV supplied with this repository.")

st.subheader("Find similar cases")
query = st.text_area(
    "Enter a case summary",
    height=190,
    placeholder="Paste a case summary here..."
)
number = st.slider("Number of similar cases", min_value=1, max_value=min(5, len(df)), value=min(3, len(df)))

if st.button("Search cases", type="primary", use_container_width=True):
    cleaned_query = query.strip()
    if len(cleaned_query) < 20:
        st.warning("Please enter a longer case summary (at least 20 characters).")
    else:
        query_vector = vectorizer.transform([cleaned_query])
        distances, indices = index.kneighbors(query_vector, n_neighbors=number)
        st.subheader("Closest matches in the dataset")
        for rank, (distance, row_index) in enumerate(zip(distances[0], indices[0]), start=1):
            row = df.iloc[int(row_index)]
            similarity = max(0.0, 1.0 - float(distance))
            with st.expander(f"Match {rank} · {similarity:.1%} text similarity", expanded=(rank == 1)):
                st.markdown(f"**Case type recorded in CSV:** {row.get('Case Type', 'Not specified')}")
                st.markdown("**Summary**")
                st.write(row["Summary"])
                st.markdown("**Sections recorded in the original CSV (unverified)**")
                st.write(row.get("Sections", "Not provided"))
        st.info(
            "Similarity is a TF-IDF text similarity score, not a probability, legal conclusion, "
            "or measure of whether the cases have the same outcome. Section strings are displayed "
            "as stored in the source CSV and have not been legally validated."
        )

st.divider()
with st.expander("About this prototype"):
    st.write(
        "This version uses TF-IDF and nearest-neighbor retrieval over the 109 supplied case summaries. "
        "It is intentionally presented as a case-search demonstration, not as a trained LegalBERT "
        "classifier. The original research notebook contains LegalBERT training code, but this "
        "repository does not include a saved fine-tuned LegalBERT checkpoint. The source CSV also "
        "contains inconsistent section labels, so those labels are shown verbatim and must not be "
        "treated as verified predictions."
    )
