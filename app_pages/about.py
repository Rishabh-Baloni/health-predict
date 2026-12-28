import pandas as pd
import streamlit as st

st.title("About the models", anchor=False)
st.write("Each model was tested on patients or recordings it had not seen in training. These are the results.")

with st.container(key="sheet-table"):
    st.table(pd.DataFrame(
        [
            ["Kidney", "Extra Trees", "400 patients", "80 of 80", "30 of 30", "50 of 50"],
            ["Liver", "Random Forest", "583 patients", "82 of 117", "6 of 34", "76 of 83"],
            ["Parkinson's", "XGBoost", "195 recordings", "37 of 39", "9 of 10", "28 of 29"],
        ],
        columns=["Check", "Model type", "Data", "Right in testing", "Healthy recognised", "Disease recognised"],
    ).set_index("Check"))

left, right = st.columns(2, gap="medium")
with left, st.container(key="sheet-limits", height="stretch"):
    st.header("What to keep in mind", anchor=False)
    st.markdown(
        "- **Kidney:** 80 of 80 is on a small, clean dataset. Expect lower accuracy on real patients.\n"
        "- **Liver:** always answering \"disease\" would score 83 of 117, so this model adds little. "
        "It mostly fails on healthy people.\n"
        "- **Parkinson's:** the 195 recordings come from only about 30 people. The same voice can be in both "
        "training and testing, which makes the result look better than it is.\n"
        "- A result is **Not clear** when the model is less than 70% sure."
    )
with right, st.container(key="sheet-ranges", height="stretch"):
    st.header("Where the ranges come from", anchor=False)
    st.markdown(
        "- **Blood values:** adult ranges from the [American Board of Internal Medicine]"
        "(https://www.abim.org/Media/bfijryql/laboratory-reference-ranges.pdf) (January 2025), "
        "with men's and women's ranges joined.\n"
        "- **Blood urea:** converted from that list's urea nitrogen range.\n"
        "- **Random blood sugar, blood pressure and the albumin to globulin ratio:** common clinic ranges.\n"
        "- **Voice values:** the middle 90% of the healthy recordings in the dataset. These are not medical ranges.\n"
        "- Every lab has its own ranges, so go by the one printed on the report."
    )

with st.container(key="sheet-built"):
    st.header("How it's built", anchor=False)
    st.write("Python, scikit-learn, XGBoost, pandas and Streamlit. The datasets are the public kidney disease, "
             "Indian liver patient and Parkinson's voice datasets.")
    st.link_button("See the code on GitHub", "https://github.com/Rishabh-Baloni/health-predict")
