"""One page layout shared by the kidney, liver and Parkinson's checks."""

from html import escape

import streamlit as st

from healthpredict import ui
from healthpredict.fields import Number
from healthpredict.predict import SURE, judge, predict


def fill(check, sample):
    for f in check.fields:
        value = sample[f.key]
        if isinstance(f, Number):
            value = type(f.step)(value)
        st.session_state[ui.state_key(check, f)] = value


def clear(check):
    for f in check.fields:
        st.session_state[ui.state_key(check, f)] = None


def show(check, many=None):
    """`many` is an optional second way to use the page: (name, function that draws it)."""
    how_key = f"{check.key}-how"
    use_many = many is not None and st.session_state.get(how_key) == many[0]
    heading(check, with_samples=not use_many)
    if many:
        st.segmented_control("How many?", ["One person", many[0]], default="One person", required=True,
                             key=how_key, label_visibility="collapsed")
    if use_many:
        many[1](check)
        return
    left, right = st.columns([2.3, 1], gap="medium")
    with left:
        values = form(check)
    with right, st.container(key="sheet-result"):
        result_panel(check, values)


def heading(check, with_samples):
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="bottom"):
        with st.container(width="content", gap=None):
            st.title(check.title, anchor=False)
            st.html(f'<p class="hp-small" style="font-size:.95rem">{escape(check.intro)}</p>')
        if not with_samples:
            return
        with st.container(horizontal=True, width="content"):
            for name, sample in check.samples.items():
                st.button(f"Try: {name}", key=f"{check.key}-{name}", on_click=fill, args=(check, sample))
            st.button("Clear all", key=f"{check.key}-clear", type="tertiary", on_click=clear, args=(check,))


def form(check):
    values = {}
    for number, section in enumerate(check.sections):
        with st.container(key=f"sheet-{check.key}-{number}"):
            st.header(section.title, anchor=False)
            with st.grid(3, min_column_width=230, gap="medium"):
                for f in section.fields:
                    with st.container(gap="xsmall"):
                        values[f.key] = ask(check, f)
    return values


def ask(check, f):
    key = ui.state_key(check, f)
    top = st.empty()
    if isinstance(f, Number):
        whole = isinstance(f.step, int)
        value = st.number_input(
            f"{f.label} {f.unit}".strip(), value=None, min_value=f.low, max_value=f.high, step=f.step, key=key,
            format="%d" if whole else f"%.{f.decimals}f", placeholder="Type a value", label_visibility="collapsed",
            persist_state="session",
        )
        bar = ui.range_bar(check, f, value)
    else:
        value = st.segmented_control(f.label, list(f.options), key=key, label_visibility="collapsed", width="stretch",
                                     wrap=False, persist_state="session")
        bar = ""
    top.html(ui.name_line(f, judge(check, f, value)))
    st.html(f'{bar}<div class="hp-about">{escape(f.about)}</div>')
    return value


def result_panel(check, values):
    st.header("Result", anchor=False)
    missing = sum(v is None for v in values.values())
    if missing:
        still_to_fill(check, values, missing)
        return

    result = predict(check, values)
    st.html(verdict(check, result) + score_bar(result.score))

    rows = ui.judged(check, values)
    outside = [row for row in rows if row[2] in ui.OUTSIDE]
    word = check.range_word
    st.markdown(f"**{len(outside)} outside the {word} range, {len(rows) - len(outside)} {word}**")
    which = st.segmented_control(
        "Show", ["Outside range", "All values"], default="Outside range", required=True,
        key=f"{check.key}-which", label_visibility="collapsed", width="stretch",
    )
    shown = outside if which == "Outside range" else rows
    if shown:
        st.html(ui.value_list(shown))
    else:
        st.html(f'<p class="hp-small">Every value is inside the {word} range.</p>')
    note = "Healthy people often have a few values outside the range. "
    st.html(f'<p class="hp-small">{note}{escape(check.model_note)} This is a learning project, not a diagnosis.</p>')


def still_to_fill(check, values, missing):
    total = len(values)
    st.markdown(f"Fill in {missing} more value{'s' if missing > 1 else ''} to see a result." if missing < total
                else f"Fill in the {total} values, or try a sample.")
    steps = ""
    for section in check.sections:
        done = sum(values[f.key] is not None for f in section.fields)
        size = len(section.fields)
        steps += (f'<li><span>{escape(section.title)}</span><span>{done} of {size}</span>'
                  f'<i style="--done:{100 * done / size:.0f}%"></i></li>')
    st.html(f'<ul class="hp-steps">{steps}</ul>')


def verdict(check, result):
    sure = f"{SURE:.0%}"
    if result.state == "signs":
        title, text = f"Signs of {check.disease}", f"Please see {check.doctor} for proper tests."
    elif result.state == "none":
        title, text = f"No signs of {check.disease}", "If you feel unwell, see a doctor anyway."
    elif result.reasons:
        *first, last = result.reasons
        listed = f"{', '.join(first)} and {last} need" if first else f"{last} needs"
        title, text = "Not clear", f"The model leans healthy, but {listed} a doctor's check."
    else:
        title, text = "Not clear", f"The model is less than {sure} sure either way. Only proper tests can tell."
    return f'<div class="hp-verdict {result.state}" role="status"><strong>{escape(title)}</strong><p>{escape(text)}</p></div>'


def score_bar(score):
    low, high = 100 * (1 - SURE), 100 * SURE
    spot = min(99, max(1, 100 * score))
    percent = "over 99%" if score > 0.99 else "under 1%" if score < 0.01 else f"{score:.0%}"
    return (
        f'<div style="margin-top:1rem;font-weight:500">Model score: {percent}</div>'
        f'<div class="hp-score" role="img" aria-label="Score {percent} on a scale from 0, healthy, to 100, disease">'
        f'<i style="left:0;width:{low}%;background:var(--good-bg);border-radius:.3rem 0 0 .3rem"></i>'
        f'<i style="left:{low}%;width:{high - low}%;background:var(--watch-bg)"></i>'
        f'<i style="left:{high}%;width:{100 - high}%;background:var(--alert-bg);border-radius:0 .3rem .3rem 0"></i>'
        f'<b style="left:{spot:.1f}%"></b>'
        f'<span style="left:0;width:{low}%">No signs</span><span style="left:{low}%;width:{high - low}%">Not clear</span>'
        f'<span style="left:{high}%;width:{100 - high}%">Signs</span></div>'
    )
