"""Score every row of an uploaded CSV file."""

import pandas as pd
import streamlit as st

from healthpredict.predict import ROOT, disease_scores, state_for

MOST_ROWS = 5000
WORDS = {"signs": "Signs", "none": "No signs", "unclear": "Not clear"}


@st.cache_data(show_spinner=False)
def example_file():
    data = pd.read_csv(ROOT / "data/parkinsons_disease/parkinsons.data")
    return data.iloc[[0, 6, 30, 36, 42]].drop(columns="status").to_csv(index=False)


def show_batch(check):
    columns = [f.column for f in check.fields]
    with st.container(key="sheet-batch"):
        st.write(f"Upload a CSV with one recording per row and the {len(columns)} measurement columns named as in the example.")
        st.download_button("Download an example file", example_file(), "voice_example.csv", "text/csv")
        upload = st.file_uploader("CSV file", type="csv")
        if upload is not None:
            results(check, columns, upload)


def results(check, columns, upload):
    try:
        data = pd.read_csv(upload)
    except (ValueError, UnicodeDecodeError):
        st.error("This file could not be read as a CSV. Save it as a CSV with commas and try again.")
        return
    data.columns = [str(c).strip() for c in data.columns]
    missing = [c for c in columns if c not in data.columns]
    if missing:
        st.error(f"{len(missing)} columns are missing: {', '.join(missing)}. Compare your file with the example.")
        return
    if len(data) > MOST_ROWS:
        st.error(f"This file has {len(data):,} rows. The limit is {MOST_ROWS:,}, so split it into smaller files.")
        return

    numbers = data[columns].apply(pd.to_numeric, errors="coerce")
    good = numbers.notna().all(axis=1) & (numbers.abs() < 1e6).all(axis=1)
    if not good.any():
        st.error("No row has a number in every column, so there is nothing to score.")
        return
    if not good.all():
        rows = [str(i + 2) for i in range(len(data)) if not good.iloc[i]]
        more = f" and {len(rows) - 10} more" if len(rows) > 10 else ""
        st.warning(f"Skipped {len(rows)} rows with a missing or wrong value. Lines in the file: {', '.join(rows[:10])}{more}.")

    scores = disease_scores(check.key, numbers[good])
    names = data.loc[good, "name"].astype(str) if "name" in data.columns else [f"Line {i + 2}" for i in range(len(data)) if good.iloc[i]]
    table = pd.DataFrame({"Recording": list(names), "Result": [WORDS[state_for(s)] for s in scores], "Model score": scores * 100})
    counts = table["Result"].value_counts()
    st.markdown("**" + ", ".join(f"{w}: {counts.get(w, 0)}" for w in WORDS.values()) + "**")
    st.dataframe(table, hide_index=True, column_config={
        "Model score": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})
    st.caption("This is a learning project, not a diagnosis.")
