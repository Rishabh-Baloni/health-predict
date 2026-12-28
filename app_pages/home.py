import streamlit as st

from healthpredict import ui
from healthpredict.fields import KIDNEY
from healthpredict.predict import judge

words, demo = st.columns([1.25, 1], gap="large", vertical_alignment="center")
with words:
    st.html(
        '<div class="hp-hero"><h1>Check kidney, liver and Parkinson\'s test values</h1>'
        "<p>Type in the numbers from a lab report or voice test. A trained model gives a score, "
        "and every value is shown against its usual range.</p></div>"
    )
with demo, st.container(key="sheet-demo"):
    sample = KIDNEY.samples["Kidney disease patient"]
    bars = ""
    for key in ("sc", "hemo", "pot"):
        f = next(f for f in KIDNEY.fields if f.key == key)
        value = sample[key]
        name = ui.name_line(f, judge(KIDNEY, f, value)).replace(f.label, f"{f.label} {ui.show_number(f, value)}")
        bars += f"<div>{name}{ui.range_bar(KIDNEY, f, value)}</div>"
    st.html(f'<div class="hp-demo">{bars}</div><p class="hp-small" style="margin-top:.75rem">'
            "Green is the usual range. The line shows this patient.</p>")

st.space("small")
CHECKS = [
    ("kidney", "Kidney disease", "24 values from blood, urine and medical history.", "Right for 80 of 80 in testing."),
    ("liver", "Liver disease", "10 values: age, sex and a liver function test.", "Right for 82 of 117 in testing. Weak on healthy people."),
    ("parkinsons", "Parkinson's disease", "22 measurements from a voice recording.", "Right for 37 of 39 in testing."),
]
for column, (page, title, needs, record) in zip(st.columns(3, gap="medium"), CHECKS):
    with column, st.container(key=f"sheet-go-{page}", height="stretch"):
        st.header(title, anchor=False)
        st.write(needs)
        st.html(f'<p class="hp-small">{record}</p>')
        st.page_link(f"app_pages/{page}.py", label=f"Start the {title.split()[0].lower() if page != 'parkinsons' else title.split()[0]} check")

st.space("small")
with st.container(key="sheet-reading"):
    st.header("How to read a result", anchor=False)
    MEANINGS = [
        ("signs", "Signs", "The model is at least 70% sure the values look like the disease. See a doctor for proper tests."),
        ("unclear", "Not clear", "The model is less than 70% sure either way, so it doesn't guess."),
        ("none", "No signs", "The model is at least 70% sure the values look healthy. It can still be wrong."),
    ]
    for column, (state, title, text) in zip(st.columns(3, gap="medium"), MEANINGS):
        column.html(f'<div class="hp-verdict {state}"><strong>{title}</strong><p>{text}</p></div>')

st.html('<p class="hp-small">This is a learning project. It is not a medical device and can\'t replace a doctor, '
        "a diagnosis or treatment. Made by Rishabh Baloni.</p>")
