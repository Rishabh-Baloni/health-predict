import streamlit as st

from healthpredict import ui

st.set_page_config(page_title="HealthPredict", page_icon="assets/icon.svg", layout="wide")
st.logo("assets/logo.svg", size="large")
ui.add_styles()

pages = [
    st.Page("app_pages/home.py", title="Home", default=True),
    st.Page("app_pages/kidney.py", title="Kidney"),
    st.Page("app_pages/liver.py", title="Liver"),
    st.Page("app_pages/parkinsons.py", title="Parkinson's"),
    st.Page("app_pages/about.py", title="About the models"),
]
page = st.navigation(pages, position="top")

# Phones get this row of links instead. Streamlit's own phone menu stays open
# after a tap and covers the page. The styles show one menu or the other.
with st.container(key="phone-menu", horizontal=True, wrap=False, gap=None, horizontal_alignment="distribute"):
    for target in pages:
        st.page_link(target, label=target.title.split(" ")[0])

page.run()
